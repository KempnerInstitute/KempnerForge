"""Unit tests for the checkpoint that ``scripts/eval.py`` loads and the eval set it builds."""

from __future__ import annotations

import importlib.util
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp

from tests.gloo_ranks import gloo_group, mark, run_to_outcomes, write_outcome

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval.py"
EVAL_SET = "no-such-org/no-such-eval-set"
UNREACHABLE = f"ConnectionError: Couldn't reach '{EVAL_SET}' on the Hub (OfflineModeIsEnabled)"
DEADLINE_S = 30
PG_TIMEOUT_S = 60


def _eval_script():
    """``scripts/eval.py`` as a module, so ``main`` can run with its heavy steps replaced."""
    spec = importlib.util.spec_from_file_location("kempnerforge_eval_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _saved(step_dir: Path, *, train_state: bool) -> None:
    """A ``step_N`` with model and optimizer shards, with or without ``train_state.pt``."""
    state = {"model": {"w": torch.zeros(2)}, "optimizer": {"state": {"w": {"m": torch.zeros(2)}}}}
    dcp.save(state, checkpoint_id=str(step_dir))
    if train_state:
        torch.save({"step": 0, "tokens_seen": 0}, step_dir / "train_state.pt")


class _Picked(Exception):
    """Stops ``main`` once it has chosen the checkpoint to load."""


class _LoadedManager:
    """A ``CheckpointManager`` whose load returns step 10 and reads nothing."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def load(self, **kwargs):
        return 10, 0, {}


def _unreachable_eval_set(self, *, dataset_name: str, **kwargs) -> None:
    """``HuggingFaceDataset.__init__`` for an eval set the Hub cannot serve offline."""
    raise ConnectionError(f"Couldn't reach '{dataset_name}' on the Hub (OfflineModeIsEnabled)")


def _evaluate_on_gloo_ranks(rank: int, world: int, port: int, run_dir: str, out_dir: str) -> None:
    """Run ``main`` on each gloo rank on an eval set rank 0 cannot build; record what it raised.

    A rank that raises stays in the group: a rank's exit ends a gloo collective its peers wait in
    at once, while NCCL leaves them waiting, so a rank left waiting here fails the test's deadline
    as under NCCL.
    """
    from kempnerforge.data.dataset import HuggingFaceDataset

    script = _eval_script()
    argv = [
        str(Path(run_dir) / "eval.toml"),
        f"--checkpoint.load_path={run_dir}/step_10",
        f"--eval.hf_dataset_name={EVAL_SET}",
    ]
    with gloo_group(rank, world, port, timeout=timedelta(seconds=PG_TIMEOUT_S)):
        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(HuggingFaceDataset, "__init__", _unreachable_eval_set)
                patch.setattr(script, "get_world_info", lambda: (rank, rank, world))
                patch.setattr(script, "init_distributed", lambda *args, **kwargs: None)
                patch.setattr(
                    script, "build_parallel_model", lambda *args, **kwargs: torch.nn.Linear(2, 2)
                )
                patch.setattr(script, "CheckpointManager", _LoadedManager)
                patch.setattr(sys, "argv", ["eval.py", *argv])
                mark(out_dir, rank)
                script.main()
            outcome = "evaluated"
        except Exception as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


class TestEvalScriptCheckpoint:
    @pytest.mark.parametrize("rank", [0, 1])
    def test_only_rank_zero_looks_for_the_checkpoint(self, monkeypatch, rank):
        """Every rank evaluates the checkpoint rank 0 finds, so no two ranks load different ones."""
        script = _eval_script()
        looked: list[str] = []

        def resolve(checkpoint_dir, **kwargs):
            looked.append(checkpoint_dir)
            return Path("/runs/a/step_7")

        def broadcast(objects, src):
            assert src == 0
            if rank != 0:
                objects[0] = {"path": "/runs/a/step_7", "error": None}

        monkeypatch.setattr(script, "resolve_resume_path", resolve)
        monkeypatch.setattr(script.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(script.dist, "get_rank", lambda: rank)
        monkeypatch.setattr(script.dist, "broadcast_object_list", broadcast)
        assert script._newest_save("/runs/a") == "/runs/a/step_7"
        assert looked == (["/runs/a"] if rank == 0 else [])

    def test_rank_zero_shares_an_error_it_hits_while_looking(self, monkeypatch):
        """Rank 0 broadcasts its error before raising it, and another rank raises one naming it."""
        script = _eval_script()

        def resolve(checkpoint_dir, **kwargs):
            raise PermissionError(13, "Permission denied", checkpoint_dir)

        sent: list = []
        rank = 0

        def broadcast(objects, src):
            if rank == 0:
                sent.append(dict(objects[0]))
            else:
                objects[0] = sent[0]

        monkeypatch.setattr(script, "resolve_resume_path", resolve)
        monkeypatch.setattr(script.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(script.dist, "get_rank", lambda: rank)
        monkeypatch.setattr(script.dist, "broadcast_object_list", broadcast)
        with pytest.raises(PermissionError, match="Permission denied"):
            script._newest_save("/runs/a")
        assert sent == [
            {"path": None, "error": "PermissionError: [Errno 13] Permission denied: '/runs/a'"}
        ]
        rank = 1
        with pytest.raises(RuntimeError, match="Rank 0 could not find the checkpoint to evaluate"):
            script._newest_save("/runs/a")

    def test_eval_loads_the_newest_save_even_without_its_train_state(self, tmp_path, monkeypatch):
        """Eval loads the weights alone, so a save that lacks only ``train_state.pt`` serves."""
        script = _eval_script()
        run = tmp_path / "run"
        _saved(run / "step_10", train_state=True)
        _saved(run / "step_20", train_state=False)
        config_path = tmp_path / "eval.toml"
        config_path.write_text("")
        loads: list[dict] = []

        class RecordingManager:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def load(self, **kwargs):
                loads.append(kwargs)
                raise _Picked

        monkeypatch.setattr(script, "get_world_info", lambda: (0, 0, 1))
        monkeypatch.setattr(script, "init_distributed", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            script, "build_parallel_model", lambda *args, **kwargs: torch.nn.Linear(2, 2)
        )
        monkeypatch.setattr(script, "CheckpointManager", RecordingManager)
        argv = [str(config_path), f"--checkpoint.dir={run}", f"--eval.dataset_path={tmp_path}"]
        monkeypatch.setattr(sys, "argv", ["eval.py", *argv])

        with pytest.raises(_Picked):
            script.main()

        assert loads == [{"path": str(run / "step_20"), "exclude_keys": ["optimizer"]}]

    @pytest.mark.parametrize("layer", ["toml", "command-line"])
    def test_eval_ignores_the_resume_path_of_a_training_config(self, tmp_path, monkeypatch, layer):
        """``checkpoint.resume_path`` names the checkpoint a training run starts from, and the
        config refuses it beside ``checkpoint.load_path``, which names the one to evaluate, so
        eval unsets it: the training config and command evaluate unchanged."""
        script = _eval_script()
        run = tmp_path / "run"
        _saved(run / "step_10", train_state=True)
        config_path = tmp_path / "train.toml"
        named = "/runs/a/step_150"
        config_path.write_text(
            f'[checkpoint]\nresume_path = "{named}"\n' if layer == "toml" else ""
        )
        seen: list = []

        class RecordingManager:
            def __init__(self, config, *args, **kwargs) -> None:
                seen.append(config.resume_path)

            def load(self, **kwargs):
                seen.append(kwargs["path"])
                raise _Picked

        monkeypatch.setattr(script, "get_world_info", lambda: (0, 0, 1))
        monkeypatch.setattr(script, "init_distributed", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            script, "build_parallel_model", lambda *args, **kwargs: torch.nn.Linear(2, 2)
        )
        monkeypatch.setattr(script, "CheckpointManager", RecordingManager)
        argv = [
            str(config_path),
            *([f"--checkpoint.resume_path={named}"] if layer == "command-line" else []),
            f"--checkpoint.load_path={run / 'step_10'}",
            f"--eval.dataset_path={tmp_path}",
        ]
        monkeypatch.setattr(sys, "argv", ["eval.py", *argv])

        with pytest.raises(_Picked):
            script.main()

        assert seen == [None, str(run / "step_10")]

    def test_eval_takes_a_bf16_gradient_reduce_on_one_gpu(self, tmp_path, monkeypatch):
        """A training config that reduces gradients in bf16 evaluates on one GPU: eval reduces
        no gradient, so it skips the training-only refusal."""
        script = _eval_script()
        run = tmp_path / "run"
        _saved(run / "step_10", train_state=True)
        config_path = tmp_path / "eval.toml"
        config_path.write_text("")

        class RecordingManager:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def load(self, **kwargs):
                raise _Picked

        monkeypatch.setattr(script, "get_world_info", lambda: (0, 0, 1))
        monkeypatch.setattr(script, "init_distributed", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            script, "build_parallel_model", lambda *args, **kwargs: torch.nn.Linear(2, 2)
        )
        monkeypatch.setattr(script, "CheckpointManager", RecordingManager)
        argv = [
            str(config_path),
            f"--checkpoint.dir={run}",
            f"--eval.dataset_path={tmp_path}",
            "--train.grad_reduce_dtype=bf16",
        ]
        monkeypatch.setattr(sys, "argv", ["eval.py", *argv])

        with pytest.raises(_Picked):
            script.main()

    def test_eval_averages_the_loss_over_the_data_parallel_groups(self, tmp_path, monkeypatch):
        """``run_eval`` gets the data-parallel groups of the job's mesh, so the loss the
        script prints covers every rank's share of the eval set, not rank 0's alone."""
        script = _eval_script()
        run = tmp_path / "run"
        _saved(run / "step_10", train_state=True)
        config_path = tmp_path / "eval.toml"
        config_path.write_text("")
        mesh, groups = object(), (object(),)
        calls: list[dict] = []

        class LoadingManager:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def load(self, **kwargs):
                return 10, 0, {}

        class FourSamples(torch.utils.data.Dataset):
            def __init__(self, *args, **kwargs) -> None:
                pass

            def __len__(self) -> int:
                return 4

            def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
                tokens = torch.zeros(4, dtype=torch.long)
                return {"input_ids": tokens, "labels": tokens}

        def run_eval(*args, **kwargs) -> dict[str, float]:
            calls.append(kwargs)
            return {"eval/loss": 1.0, "eval/perplexity": 2.0}

        monkeypatch.setattr(script, "get_world_info", lambda: (0, 0, 1))
        monkeypatch.setattr(script, "init_distributed", lambda *args, **kwargs: mesh)
        monkeypatch.setattr(script, "get_dp_info", lambda device_mesh: (0, 1))
        monkeypatch.setattr(
            script,
            "data_parallel_groups",
            lambda device_mesh: groups if device_mesh is mesh else (),
        )
        monkeypatch.setattr(
            script, "build_parallel_model", lambda *args, **kwargs: torch.nn.Linear(2, 2)
        )
        monkeypatch.setattr(script, "CheckpointManager", LoadingManager)
        monkeypatch.setattr(script, "MemoryMappedDataset", FourSamples)
        monkeypatch.setattr(script, "run_eval", run_eval)
        monkeypatch.setattr(script, "destroy_distributed", lambda: None)
        argv = [str(config_path), f"--checkpoint.dir={run}", f"--eval.dataset_path={tmp_path}"]
        monkeypatch.setattr(sys, "argv", ["eval.py", *argv])

        script.main()

        assert [call.get("dp_groups") for call in calls] == [groups]


class TestEvalScriptHuggingFaceEvalSet:
    @pytest.mark.timeout(360)
    def test_an_error_building_it_on_rank_zero_raises_on_every_rank(self, tmp_path, monkeypatch):
        """Rank 0 raises its own error, and the other rank one naming it, at once, instead of
        waiting for an eval set that rank 0 never sends.

        The ranks get 240 s to start, ``DEADLINE_S`` in ``main`` and 60 s to exit, so a rank left
        waiting fails the test within the deadline; the 360 s timeout covers all three.
        """
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        (tmp_path / "eval.toml").write_text("")
        outcomes = run_to_outcomes(
            _evaluate_on_gloo_ranks,
            2,
            (str(tmp_path),),
            tmp_path / "outcomes",
            part="main()",
            part_s=DEADLINE_S,
        )
        assert outcomes == {
            0: UNREACHABLE,
            1: f"RuntimeError: Rank 0 could not build the eval set from {EVAL_SET} "
            f"(validation): {UNREACHABLE}",
        }
