"""``checkpoint.resume_path``: a new run that continues a named checkpoint exactly.

The setting and the refusals the config makes when it is built; the refusals of the path at
startup, which come before any tensor is read, and an error rank 0 hits checking the path,
which reaches every rank; the refusal of a source whose per-rank state
cannot be restored, and the warm start it names; the lineage check of the manager, before a
VLM run's freeze check; the exact
resume on two gloo ranks, each rank restoring its own RNG streams and data position, beside a
``checkpoint.load_path`` warm start of the same checkpoint, which gives every rank rank 0's;
the topology and global batch checks an auto-resume makes, on four ranks; and, through
``run_training``, the lineage the new run's checkpoints record and carry on, its own tracking
runs, its later starts, which resume its own checkpoints and refuse another lineage, its
checkpoint, which compares equal with the uninterrupted run's, and the source, which nothing
of the new run changes, nor a start refused for a checkpoint.dir nested with it.
"""

from __future__ import annotations

import json
import os
import random
import re
import stat
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor

import kempnerforge.training.entry as entry
from kempnerforge.checkpoint.compare import compare_checkpoints
from kempnerforge.checkpoint.state import PER_RANK_KEY, PER_RANK_VERSION
from kempnerforge.config.checkpoint import CheckpointConfig, DynamicCheckpointWindow
from kempnerforge.config.data import DataConfig
from kempnerforge.config.distributed import DistributedConfig
from kempnerforge.config.job import JobConfig
from kempnerforge.config.loader import load_config
from kempnerforge.config.model import ModelConfig
from kempnerforge.config.optimizer import OptimizerConfig
from kempnerforge.config.training import TrainConfig
from kempnerforge.distributed.parallel import build_parallel_model
from kempnerforge.distributed.setup import _set_seed, reseed_for_resumed_step
from kempnerforge.training.data_pipeline import PhaseState, build_data_pipeline
from kempnerforge.training.entry import build_checkpoint_manager, restore_checkpoint
from kempnerforge.training.hooks import HookRunner, StepContext, TrainingHook
from kempnerforge.training.loop import checkpoint_extra
from kempnerforge.training.optimizer import build_optimizer
from kempnerforge.training.runtime import RuntimeContext, resolve_global_batch
from tests.gloo_ranks import gloo_group, spawn
from tests.unit.test_checkpoint import _make_mock_mgr, _manager_warnings
from tests.unit.test_global_batch import _one_cpu_process
from tests.unit.test_train_entry import FakeShutdownHandler

MODEL = ModelConfig(dim=16, n_layers=1, n_heads=2, vocab_size=32, max_seq_len=16)
FP32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
SEQ = 8
STEP = 4
TOKENS = 1000
NAMED = "/runs/a/step_150"


def _tokens(root: Path) -> Path:
    """Token shards of random tokens in ``root/data``, so no two samples are alike."""
    data = root / "data"
    if not data.exists():
        data.mkdir(parents=True)
        tokens = np.random.default_rng(0).integers(0, MODEL.vocab_size, 4000)
        np.save(data / "shard_0.npy", tokens.astype(np.uint16))
    return data


class TestTheSetting:
    def test_it_is_unset_by_default(self):
        assert CheckpointConfig().resume_path is None

    def test_the_loader_reads_it_from_the_toml_and_the_command_line(self, tmp_path):
        toml = tmp_path / "run.toml"
        toml.write_text(f'[checkpoint]\nresume_path = "{NAMED}"\n')
        assert load_config(toml, cli_args=[]).checkpoint.resume_path == NAMED
        override = ["--checkpoint.resume_path=/runs/b/step_20"]
        assert load_config(toml, cli_args=override).checkpoint.resume_path == "/runs/b/step_20"

    def test_load_path_beside_it_is_refused_when_built_and_after_an_assignment(self):
        """The two start a new run from a checkpoint in two ways; the error says how to clear
        either on the command line."""
        expected = (
            rf"checkpoint.resume_path = '{NAMED}' and checkpoint.load_path = '/runs/b/step_9' "
            r"are both set.*--checkpoint.load_path= or --checkpoint.resume_path="
        )
        with pytest.raises(ValueError, match=expected):
            CheckpointConfig(resume_path=NAMED, load_path="/runs/b/step_9")
        config = JobConfig(checkpoint=CheckpointConfig(resume_path=NAMED))
        config.checkpoint.load_path = "/runs/b/step_9"
        with pytest.raises(ValueError, match=expected):
            config.validate()

    @pytest.mark.parametrize(
        "excluded", [["optimizer"], ["optimizer", "train_state"]], ids=["optimizer", "weights"]
    )
    def test_a_key_excluded_from_loading_is_refused(self, excluded):
        """An exact resume loads all of the checkpoint; a warm start is the way to skip part."""
        expected = (
            rf"checkpoint.resume_path = '{NAMED}' continues that checkpoint exactly, so it "
            rf"loads all of it, but checkpoint.exclude_from_loading = {re.escape(repr(excluded))}"
            r".*set checkpoint.load_path in place of resume_path"
        )
        with pytest.raises(ValueError, match=expected):
            CheckpointConfig(resume_path=NAMED, exclude_from_loading=excluded)


def _small_run(run_dir: Path, resume_path: Path | None = None, seed: int = 0) -> tuple:
    """A run of one process with a small linear model in ``run_dir``, as training builds its
    checkpoint manager: its config, model, optimizer and manager."""
    config = JobConfig(
        checkpoint=CheckpointConfig(
            dir=str(run_dir), resume_path=None if resume_path is None else str(resume_path)
        )
    )
    torch.manual_seed(seed)
    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    runtime = RuntimeContext(
        rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), device_mesh=None
    )
    return (
        config,
        model,
        optimizer,
        build_checkpoint_manager(config, runtime, model, optimizer, None),
    )


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """A run in ``tmp_path/src`` that saved steps 1 and 2, each after an optimizer step."""
    _, model, optimizer, manager = _small_run(tmp_path / "src")
    for step in (1, 2):
        model(torch.ones(2, 4)).sum().backward()
        optimizer.step()
        manager.save(step, tokens_seen=10 * step)
    return tmp_path / "src"


def _imported(tmp_path: Path, _source: Path) -> tuple[Path, Path]:
    """A checkpoint of model weights alone, as ``hf-to-dcp`` writes one."""
    imported = tmp_path / "imported"
    dcp.save(
        {"model": torch.nn.Linear(4, 4).state_dict()}, checkpoint_id=str(imported), no_dist=True
    )
    return imported, tmp_path / "new"


def _unlinked(name: str):
    """A case whose source is step 2 after it lost ``name``, as a save cut short leaves it."""

    def make(tmp_path: Path, source: Path) -> tuple[Path, Path]:
        (source / "step_2" / name).unlink()
        return source / "step_2", tmp_path / "new"

    return make


REFUSALS: dict[str, tuple[Any, str, str]] = {
    "missing": (
        lambda tmp_path, source: (source / "step_7", tmp_path / "new"),
        "does not exist",
        "Set it to a complete checkpoint step directory",
    ),
    "run-directory": (
        lambda tmp_path, source: (source, tmp_path / "new"),
        "is a run's checkpoint directory, not a checkpoint",
        "such as checkpoint.resume_path = '{resolved}/step_2'",
    ),
    "latest-link": (
        lambda tmp_path, source: (source / "latest", tmp_path / "new"),
        "is a run's latest link, which moves to each checkpoint that run saves",
        "Name the step directory it points to: checkpoint.resume_path = '{resolved}/step_2'",
    ),
    "no-dcp-index": (
        _unlinked(".metadata"),
        "is not a complete checkpoint: it holds no DCP index (.metadata)",
        "Name a step directory whose save completed",
    ),
    "no-metadata-json": (
        _unlinked("metadata.json"),
        "is not a complete checkpoint: it has train_state.pt but no metadata.json",
        "Name a step directory whose save completed",
    ),
    "no-train-state": (
        _imported,
        "holds no train_state.pt, as an hf-to-dcp import does",
        "set checkpoint.load_path to it in place of resume_path",
    ),
    "inside-checkpoint-dir": (
        lambda tmp_path, source: (source / "step_1", source),
        "is inside this run's checkpoint.dir = '{source}'",
        "set checkpoint.dir to a new, empty directory outside it",
    ),
    "checkpoint-dir-inside-it": (
        lambda tmp_path, source: (source / "step_2", source / "step_2" / "new"),
        "is inside checkpoint.resume_path = '{source}/step_2'",
        "Set checkpoint.dir to a new, empty directory outside",
    ),
}


class TestThePathIsCheckedAtStartup:
    @pytest.mark.parametrize("case", sorted(REFUSALS))
    def test_a_path_that_cannot_start_the_run_is_refused_before_any_tensor_is_read(
        self, tmp_path, source, monkeypatch, case
    ):
        """Each message names the setting, the path and what to change."""
        make, reason, remedy = REFUSALS[case]
        named, run_dir = make(tmp_path, source)
        paths = {"source": source, "resolved": source.resolve()}
        config, model, optimizer, manager = _small_run(run_dir, named, seed=1)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        reads: list = []
        monkeypatch.setattr(entry.CheckpointManager, "load", lambda *a, **k: reads.append(a))
        with pytest.raises(ValueError) as refused:
            restore_checkpoint(config, model, None, manager)
        message = str(refused.value)
        assert "checkpoint.resume_path" in message and str(named) in message, message
        assert reason.format(**paths) in message, message
        assert remedy.format(**paths) in message, message
        assert reads == [], "the refused start loaded the checkpoint"
        assert all(torch.equal(model.state_dict()[k], v) for k, v in before.items())
        assert not optimizer.state

    def test_a_complete_step_directory_starts_the_run_at_its_step(self, tmp_path, source):
        """Its weights and optimizer state load as an auto-resume loads them. The step is
        another run's, so the manager records no step of this run's own as resumed."""
        config, model, optimizer, manager = _small_run(tmp_path / "new", source / "step_2", 1)
        assert restore_checkpoint(config, model, None, manager) == (2, 20)
        saved = torch.load(source / "step_2" / "train_state.pt", weights_only=False)
        assert saved["step"] == 2
        assert manager.resumed_step is None
        assert manager.resumed_from == {"path": str((source / "step_2").resolve()), "step": 2}
        assert optimizer.state, "the optimizer state did not load"

    @pytest.mark.parametrize("max_steps", [1, 2], ids=["past", "at"])
    def test_a_source_at_or_past_max_steps_is_refused_before_any_tensor_is_read(
        self, tmp_path, source, monkeypatch, max_steps
    ):
        """The new run would train no step and save no checkpoint."""
        config, model, optimizer, manager = _small_run(tmp_path / "new", source / "step_2", 1)
        config.train.max_steps = max_steps
        reads: list = []
        monkeypatch.setattr(entry.CheckpointManager, "load", lambda *a, **k: reads.append(a))
        with pytest.raises(ValueError) as refused:
            restore_checkpoint(config, model, None, manager)
        message = str(refused.value)
        assert (
            f"checkpoint.resume_path = '{source / 'step_2'}' holds step 2, and "
            f"train.max_steps = {max_steps}, so the new run would train no step" in message
        ), message
        assert "Raise train.max_steps above 2" in message
        assert reads == []
        assert not optimizer.state

    @pytest.mark.parametrize("case", sorted(REFUSALS))
    def test_check_resume_path_refuses_it_before_the_claim_and_creates_nothing(
        self, tmp_path, source, case
    ):
        """The check run_training makes before it claims checkpoint.dir refuses each path with
        the same message, and creates no checkpoint.dir."""
        make, reason, remedy = REFUSALS[case]
        named, run_dir = make(tmp_path, source)
        paths = {"source": source, "resolved": source.resolve()}
        existed = run_dir.exists()
        config = JobConfig(checkpoint=CheckpointConfig(dir=str(run_dir), resume_path=str(named)))
        with pytest.raises(ValueError) as refused:
            entry.check_resume_path(config)
        message = str(refused.value)
        assert reason.format(**paths) in message, message
        assert remedy.format(**paths) in message, message
        assert run_dir.exists() == existed

    def test_check_resume_path_leaves_a_run_with_a_checkpoint_to_the_restore(
        self, tmp_path, source
    ):
        """A source at max_steps is refused before the claim while checkpoint.dir holds no
        checkpoint, also once a refused start left the directory; once the run has saved, it
        resumes its own checkpoint, which only the lookup after the claim finds, so the check
        before the claim lets the start through."""
        config, model, _, manager = _small_run(tmp_path / "new", source / "step_2", 1)
        config.train.max_steps = 2
        (tmp_path / "new").mkdir()
        with pytest.raises(ValueError, match="holds step 2, and train.max_steps = 2"):
            entry.check_resume_path(config)
        config.train.max_steps = 3
        assert restore_checkpoint(config, model, None, manager) == (2, 20)
        manager.save(3, tokens_seen=30)
        config.train.max_steps = 2
        entry.check_resume_path(config)

    @pytest.mark.parametrize("pp", [1, 2])
    def test_a_stage_source_is_checked_with_this_runs_pipeline_degree_before_the_claim(
        self, tmp_path, pp
    ):
        """A source saved by pipeline stages before the degree was recorded, with pp0/ alone
        there, is complete for a run without pipeline parallelism, and for a run of 2 stages
        is refused before the claim, its pp1/ missing; either way nothing is created."""
        step = tmp_path / "src" / "step_3"
        (step / "pp0").mkdir(parents=True)
        (step / "pp0" / ".metadata").write_bytes(b"")
        (step / "train_state.pt").write_bytes(b"")
        (step / "metadata.json").write_text(json.dumps({"step": 3}))
        run_dir = tmp_path / "new"
        config = JobConfig(
            distributed=DistributedConfig(pp=pp),
            checkpoint=CheckpointConfig(dir=str(run_dir), resume_path=str(step)),
        )
        if pp == 1:
            entry.check_resume_path(config)
        else:
            with pytest.raises(ValueError, match="this run has 2 stages, and pp1/ is not there"):
                entry.check_resume_path(config)
        assert not run_dir.exists()

    def test_a_later_start_at_max_steps_resumes_the_runs_own_checkpoint(self, tmp_path, source):
        """The refusal is for the first start: once the new run has saved, it resumes its own
        checkpoint as any run does, whatever the source's step."""
        config, model, _, manager = _small_run(tmp_path / "new", source / "step_2", 1)
        assert restore_checkpoint(config, model, None, manager) == (2, 20)
        manager.save(3, tokens_seen=30)
        config, model, _, manager = _small_run(tmp_path / "new", source / "step_2", 2)
        config.train.max_steps = 2
        assert restore_checkpoint(config, model, None, manager) == (3, 30)

    def test_an_error_rank_zero_hits_checking_the_path_reaches_every_rank(
        self, tmp_path, monkeypatch
    ):
        """Rank 0 alone looks at the path. It broadcasts an error it hits there, as on a
        directory it cannot read, before it raises that error, and every other rank raises one
        naming it, so no rank waits in the broadcast for another."""

        def unreadable(*_args, **_kwargs):
            raise PermissionError(13, "Permission denied", NAMED)

        sent: list = []
        rank = 0

        def broadcast(objects, src=0):
            if rank == 0:
                sent.append(dict(objects[0]))
            else:
                objects[0] = sent[0]

        monkeypatch.setattr(entry, "_resume_source_refusal", unreadable)
        monkeypatch.setattr(entry.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(entry.dist, "get_rank", lambda: rank)
        monkeypatch.setattr(entry.dist, "broadcast_object_list", broadcast)
        config = JobConfig(
            checkpoint=CheckpointConfig(dir=str(tmp_path / "new"), resume_path=NAMED)
        )
        error = f"PermissionError: [Errno 13] Permission denied: '{NAMED}'"
        with pytest.raises(PermissionError, match="Permission denied"):
            entry.check_resume_path(config)
        assert sent == [{"source": None, "refusal": None, "error": error}]
        rank = 1
        with pytest.raises(RuntimeError) as raised:
            entry.check_resume_path(config)
        assert str(raised.value) == f"Rank 0 could not check checkpoint.resume_path: {error}"


class TestAnUnsoundSource:
    def test_its_refusal_names_a_warm_start_the_config_takes(self, tmp_path, source):
        """Per-rank state of a newer schema version cannot be restored on any topology. The
        refusal's way out is a load_path warm start, which the config refuses beside
        resume_path, so it says to unset resume_path; done so, the warm start loads."""
        saved = source / "step_2" / "train_state.pt"
        state = torch.load(saved, weights_only=False)
        state[PER_RANK_KEY]["version"] = PER_RANK_VERSION + 1
        torch.save(state, saved)
        config, model, _, manager = _small_run(tmp_path / "new", source / "step_2", seed=1)
        with pytest.raises(ValueError) as refused:
            restore_checkpoint(config, model, None, manager)
        named = str((source / "step_2").resolve())
        assert (
            f"checkpoint.load_path={named!r}, with checkpoint.resume_path unset, and a "
            "checkpoint.dir that holds no checkpoint" in str(refused.value)
        ), str(refused.value)

        config, model, optimizer, manager = _small_run(tmp_path / "warm", seed=1)
        config.checkpoint.load_path = named
        config.validate()
        assert restore_checkpoint(config, model, None, manager) == (2, 20)
        assert optimizer.state, "the warm start did not load the optimizer state"


class TestTheNewRunIsTagged:
    def test_its_mlflow_run_is_tagged_with_the_source_and_the_run_that_saved_it(
        self, tmp_path, monkeypatch
    ):
        """As a warm start's is, under tag names of its own; the source's tracking runs are
        not continued, and rank 0 names them."""
        _, model, optimizer, manager = _small_run(tmp_path / "src")
        model(torch.ones(2, 4)).sum().backward()
        optimizer.step()
        manager.save(2, tokens_seen=20, extra={"mlflow_run_id": "M1", "wandb_run_id": "W1"})
        source = tmp_path / "src" / "step_2"
        config, model, _, manager = _small_run(tmp_path / "new", source, seed=1)
        config.metrics.enable_mlflow = True
        config.metrics.enable_wandb = True
        seen: list[str] = []
        monkeypatch.setattr(entry.logger, "info", lambda msg, *a, **k: seen.append(str(msg)))
        assert restore_checkpoint(config, model, None, manager) == (2, 20)
        assert config.metrics.mlflow_tags == {
            "kempnerforge.resumed_from.checkpoint": str(source.resolve()),
            "kempnerforge.resumed_from.source_run_id": "M1",
        }
        assert (config.metrics.mlflow_run_id, config.metrics.wandb_run_id) == ("", "")
        (line,) = [m for m in seen if m.startswith("Exact resume from")]
        assert "mlflow_run_id=M1" in line and "wandb_run_id=W1" in line, line


def _saved_with(tmp_path, monkeypatch, record: Any) -> Path:
    """Step 3 of a run whose checkpoints record ``record`` as ``resumed_from``: in both files,
    as a save writes it, or ``"unreadable"`` for a ``metadata.json`` that cannot be read."""
    mgr = _make_mock_mgr(tmp_path, monkeypatch)
    extra = None if record in (None, "unreadable") else {"resumed_from": record}
    mgr.save(step=3, extra=extra)
    if record == "unreadable":
        (tmp_path / "step_3" / "metadata.json").write_text("{")
    return tmp_path / "step_3"


class TestTheManagerChecksTheLineage:
    """A load with ``resumed_from`` of another checkpoint than the one it names compares that
    checkpoint's record before any state is read; this manager runs on one process."""

    @pytest.mark.parametrize(
        ("record", "found", "remedy"),
        [
            (
                None,
                "records no source, so its run was not started from checkpoint.resume_path",
                "To resume that run, unset checkpoint.resume_path.",
            ),
            (
                {"path": "/runs/b/step_9", "step": 9},
                "continues a run started from '/runs/b/step_9'",
                "To resume that run, set checkpoint.resume_path = '/runs/b/step_9', or unset it.",
            ),
            (
                "/runs/b/step_9",
                "records resumed_from = '/runs/b/step_9', which names no source",
                "as it is, unset checkpoint.resume_path.",
            ),
            (
                {"path": "", "step": 9},
                "records resumed_from = {'path': '', 'step': 9}, which names no source",
                "as it is, unset checkpoint.resume_path.",
            ),
            (
                "unreadable",
                "Cannot check that",
                "Restore its metadata.json as the save wrote it",
            ),
        ],
        ids=["none", "another", "not-a-record", "an-empty-path", "unreadable"],
    )
    def test_a_checkpoint_of_another_lineage_is_refused_before_any_state_is_read(
        self, tmp_path, monkeypatch, record, found, remedy
    ):
        from kempnerforge.checkpoint import manager as mgr_mod

        path = _saved_with(tmp_path, monkeypatch, record)
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        with pytest.raises(ValueError) as refused:
            mgr.load(path=str(path), exact_resume=True, resumed_from=NAMED)
        message = str(refused.value)
        assert f"checkpoint.resume_path = '{NAMED}'" in message
        assert str(path.resolve()) in message
        assert found in message and remedy in message, message
        assert f"To start a new run from {NAMED}, set checkpoint.dir to a new, empty" in message
        mgr_mod.dcp.load.assert_not_called()

    def test_a_checkpoint_of_the_same_lineage_loads_and_carries_it_on(self, tmp_path, monkeypatch):
        """Its next save records the lineage too."""
        lineage = {"path": NAMED, "step": 150}
        path = _saved_with(tmp_path, monkeypatch, lineage)
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        step, _, _ = mgr.load(path=str(path), exact_resume=True, resumed_from=NAMED)
        assert step == 3
        assert mgr.resumed_from == lineage
        mgr.save(step=4)
        assert json.loads((tmp_path / "step_4" / "metadata.json").read_text())["resumed_from"] == (
            lineage
        )

    def test_an_exact_resume_carries_the_lineage_on_without_the_setting(
        self, tmp_path, monkeypatch
    ):
        """A run whose config drops checkpoint.resume_path keeps its record; a warm start
        from the checkpoint is a new run and takes none."""
        lineage = {"path": NAMED, "step": 150}
        path = _saved_with(tmp_path, monkeypatch, lineage)
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.load(path=str(path), exact_resume=True)
        assert mgr.resumed_from == lineage
        mgr.load(path=str(path))
        assert mgr.resumed_from is None

    def test_a_record_that_names_no_source_is_not_carried_on(self, tmp_path, monkeypatch):
        """With a warning on rank 0, so the run's own checkpoints can still be written."""
        path = _saved_with(tmp_path, monkeypatch, {"path": NAMED})
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        _, warnings = _manager_warnings(lambda: mgr.load(path=str(path), exact_resume=True))
        assert mgr.resumed_from is None
        assert any("which names no source checkpoint" in w for w in warnings), warnings

    def test_the_source_without_an_exact_resume_is_refused(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        with pytest.raises(ValueError, match="needs exact_resume=True"):
            mgr.load(path=str(tmp_path), resumed_from=NAMED)

    def test_a_vlm_runs_own_checkpoint_is_checked_for_its_lineage_then_its_freeze(
        self, tmp_path, monkeypatch
    ):
        """A later start of a VLM run begun from checkpoint.resume_path resumes its own
        checkpoint, and both checks read its metadata.json: one of another lineage is refused
        for that before its freeze is compared, and one of this lineage whose freeze differs
        from the run's is refused for the freeze. Neither reads any state."""
        from kempnerforge.checkpoint import manager as mgr_mod
        from tests.unit.test_checkpoint import _freeze_meta

        thawed = _freeze_meta(("vision_encoder", False))
        cases = (
            ("ours", {"path": NAMED, "step": 150}, "VLM freeze mismatch"),
            ("theirs", {"path": "/runs/b/step_9", "step": 9}, "continues a run started from"),
        )
        for name, lineage, refusal in cases:
            run_dir = tmp_path / name
            run_dir.mkdir()
            frozen = _freeze_meta(("vision_encoder", True))
            _make_mock_mgr(run_dir, monkeypatch).save(
                step=3, extra={"resumed_from": lineage, "vlm_freeze": frozen}
            )
            mgr = _make_mock_mgr(run_dir, monkeypatch)
            with pytest.raises(ValueError, match=refusal):
                mgr.load(
                    path=str(run_dir / "step_3"),
                    exact_resume=True,
                    resumed_from=NAMED,
                    vlm_freeze_expected=thawed,
                )
            mgr_mod.dcp.load.assert_not_called()


def _ranked_run(
    rank: int,
    dp: int,
    root: str,
    run: str,
    *,
    resume_path: str | None = None,
    load_path: str | None = None,
    global_batch_size: int = 8,
    ignore: bool = False,
    seed: int = 0,
) -> tuple:
    """A run on ``dp`` ranks of ``dp_shard`` in ``root/run``, reading the token shards of
    ``root/data``, with its accumulation resolved as the training setup resolves it."""
    mesh = init_device_mesh("cpu", (dp,), mesh_dim_names=("dp_shard",))
    config = JobConfig(
        model=MODEL,
        train=TrainConfig(
            batch_size=2,
            seq_len=SEQ,
            global_batch_size=global_batch_size,
            compile_model=False,
            compute_precision="fp32",
        ),
        optimizer=OptimizerConfig(lr=1e-2, fused=False),
        data=DataConfig(dataset_path=f"{root}/data", num_workers=0, pin_memory=False),
        checkpoint=CheckpointConfig(
            dir=f"{root}/{run}",
            resume_path=resume_path,
            load_path=load_path,
            ignore_rank_state_mismatch=ignore,
        ),
    )
    resolve_global_batch(config, mesh)
    runtime = RuntimeContext(
        rank=rank, local_rank=rank, world_size=dp, device=torch.device("cpu"), device_mesh=mesh
    )
    torch.manual_seed(seed)
    model = build_parallel_model(
        MODEL, torch.device("cpu"), mesh, mp_policy=FP32, param_dtype=torch.float32
    )
    optimizer = build_optimizer(model, config.optimizer)
    manager = build_checkpoint_manager(config, runtime, model, optimizer, None)
    return config, runtime, model, optimizer, manager


def _weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.full_tensor() if isinstance(param, DTensor) else param.detach().clone()
        for name, param in model.named_parameters()
    }


def _draws() -> list:
    """The next draw of each RNG stream a checkpoint restores: torch's CPU, NumPy's, Python's."""
    return [torch.rand(3), float(np.random.rand()), random.random()]


def _same_draws(left: list, right: list) -> bool:
    return torch.equal(left[0], right[0]) and left[1:] == right[1:]


def _restored(config: JobConfig, model: torch.nn.Module, manager: Any) -> dict[str, Any]:
    """What ``restore_checkpoint`` returned, or the ``ValueError`` it raised, as text."""
    try:
        return {"returned": restore_checkpoint(config, model, None, manager)}
    except ValueError as error:
        return {"refused": f"{type(error).__name__}: {error}"}


def _source_then_new_runs(rank: int, world: int, port: int, root: str) -> None:
    """Save a source on 2 ranks, then start new runs from it, each phase in a group of its own.

    The source saves step 2 before reading any batch, then rank ``r`` reads ``r + 1`` batches,
    so the ranks' data positions differ, trains one step, seeds each RNG stream with a value of
    its own rank and saves step ``STEP``. It records the batches it read, the next one, the
    next draw of each RNG stream and its weights. ``exact`` starts a new run from step
    ``STEP`` with ``checkpoint.resume_path`` and saves step ``STEP + 1``; ``warm`` warm-starts
    one from it with ``checkpoint.load_path``. Each records what it restored and the next batch
    and draws. ``restart``, ``other`` and ``missing`` start again: the new run with the same
    source and with another, and a run whose source does not exist.
    """
    source = f"{root}/src/step_{STEP}"
    with gloo_group(rank, world, port, name="save"):
        config, runtime, model, optimizer, manager = _ranked_run(rank, world, root, "src")
        data = build_data_pipeline(config, runtime)
        batches = iter(data.dataloader)
        manager.save(2, dataloader=data.dataloader, extra=checkpoint_extra(config, 2, PhaseState()))
        drawn = [next(batches)["input_ids"] for _ in range(rank + 1)]
        model(drawn[-1]).float().mean().backward()
        optimizer.step()
        torch.manual_seed(100 + rank)
        np.random.seed(100 + rank)
        random.seed(100 + rank)
        extra = checkpoint_extra(config, STEP, PhaseState())
        manager.save(STEP, tokens_seen=TOKENS, dataloader=data.dataloader, extra=extra)
        record = {"drawn": drawn, "next": next(batches)["input_ids"], "draws": _draws()}
        record["weights"] = _weights(model)
        torch.save(record, f"{root}/save.rank{rank}.pt")
    for phase, named, load_path in (("exact", source, None), ("warm", None, source)):
        with gloo_group(rank, world, port, name=phase):
            config, runtime, model, optimizer, manager = _ranked_run(
                rank, world, root, phase, resume_path=named, load_path=load_path, seed=1
            )
            record = {"restored": restore_checkpoint(config, model, None, manager)}
            record |= {"rng": torch.get_rng_state(), "draws": _draws()}
            record |= {"lineage": manager.resumed_from, "weights": _weights(model)}
            data = build_data_pipeline(config, runtime)
            manager.apply_dataloader_state(data.dataloader)
            record["next"] = next(iter(data.dataloader))["input_ids"]
            if phase == "exact":
                extra = checkpoint_extra(config, STEP + 1, PhaseState())
                manager.save(STEP + 1, tokens_seen=TOKENS, dataloader=data.dataloader, extra=extra)
            torch.save(record, f"{root}/{phase}.rank{rank}.pt")
    for phase, run, named in (
        ("restart", "exact", source),
        ("other", "exact", f"{root}/src/step_2"),
        ("missing", "fresh", f"{root}/src/step_9"),
    ):
        with gloo_group(rank, world, port, name=phase):
            config, _, model, _, manager = _ranked_run(rank, world, root, run, resume_path=named)
            before = _weights(model)
            record = _restored(config, model, manager)
            after = _weights(model)
            record["untouched"] = all(torch.equal(after[k], v) for k, v in before.items())
            record["lineage"] = manager.resumed_from
            torch.save(record, f"{root}/{phase}.rank{rank}.pt")


class TestAnExactResumeOnTwoRanks:
    @pytest.mark.timeout(300)
    def test_each_rank_continues_its_own_streams_where_a_warm_start_takes_rank_zeros(
        self, tmp_path
    ):
        """Every rank of the new run restores the RNG streams it saved, which differ by rank,
        and reads the batch the source would have read next; a ``load_path`` warm start of the
        same checkpoint gives every rank rank 0's streams and data position. A later start
        resumes the new run's own checkpoint, and refuses a source it does not record, as
        every rank refuses a source that does not exist, before any weight changes."""
        _tokens(tmp_path)
        spawn(_source_then_new_runs, 2, str(tmp_path))

        def outcomes(phase: str) -> list[dict]:
            return [
                torch.load(tmp_path / f"{phase}.rank{r}.pt", weights_only=False) for r in range(2)
            ]

        saved, exact, warm = outcomes("save"), outcomes("exact"), outcomes("warm")
        envelope = torch.load(
            tmp_path / "src" / f"step_{STEP}" / "train_state.pt", weights_only=False
        )["per_rank"]["ranks"]
        lineage = {"path": str((tmp_path / "src" / f"step_{STEP}").resolve()), "step": STEP}

        assert not _same_draws(saved[0]["draws"], saved[1]["draws"]), "fixture: same streams"
        assert not torch.equal(saved[0]["next"], saved[1]["next"]), "fixture: same batches"
        for rank in range(2):
            assert exact[rank]["restored"] == (STEP, TOKENS)
            assert torch.equal(exact[rank]["rng"], envelope[rank]["rng"]["torch_cpu"])
            assert _same_draws(exact[rank]["draws"], saved[rank]["draws"]), rank
            assert torch.equal(exact[rank]["next"], saved[rank]["next"]), rank
            assert exact[rank]["lineage"] == lineage
            for name, weight in saved[rank]["weights"].items():
                assert torch.equal(exact[rank]["weights"][name], weight), name

            assert warm[rank]["restored"] == (STEP, TOKENS)
            assert _same_draws(warm[rank]["draws"], saved[0]["draws"]), rank
            assert warm[rank]["lineage"] is None
        assert torch.equal(warm[0]["next"], saved[0]["next"])
        assert torch.equal(warm[1]["next"], saved[1]["drawn"][1]), "not rank 0's position"
        assert not torch.equal(warm[1]["next"], saved[1]["next"])

        metadata = json.loads(
            (tmp_path / "exact" / f"step_{STEP + 1}" / "metadata.json").read_text()
        )
        assert metadata["resumed_from"] == lineage
        for outcome in outcomes("restart"):
            assert outcome["returned"] == (STEP + 1, TOKENS)
            assert outcome["lineage"] == lineage
        other = outcomes("other")
        assert other[0]["refused"] == other[1]["refused"]
        assert all(o["untouched"] for o in other)
        message = other[0]["refused"]
        assert f"checkpoint.resume_path = '{(tmp_path / 'src' / 'step_2').resolve()}'" in message
        assert f"continues a run started from '{lineage['path']}'" in message
        missing = outcomes("missing")
        assert missing[0]["refused"] == missing[1]["refused"]
        assert all(o["untouched"] for o in missing)
        assert "does not exist" in missing[0]["refused"]


def _resize(rank: int, world: int, port: int, root: str) -> None:
    """Save a source of 8 sequences a step on 2 ranks, then start new runs from it on 4 ranks:
    without ``checkpoint.ignore_rank_state_mismatch``, with it, and with it and 16 sequences."""
    if rank < 2:
        with gloo_group(rank, 2, port, name="save"):
            config, _, model, optimizer, manager = _ranked_run(rank, 2, root, "src")
            model(torch.randint(0, MODEL.vocab_size, (2, SEQ))).float().mean().backward()
            optimizer.step()
            manager.save(3, tokens_seen=TOKENS, extra=checkpoint_extra(config, 3, PhaseState()))
            weights = _weights(model)
            if rank == 0:
                torch.save(weights, f"{root}/saved.pt")
    for phase, ignore, global_batch_size in (
        ("refused", False, 8),
        ("grown", True, 8),
        ("changed", True, 16),
    ):
        with gloo_group(rank, world, port, name=phase):
            config, _, model, _, manager = _ranked_run(
                rank,
                world,
                root,
                phase,
                resume_path=f"{root}/src/step_3",
                global_batch_size=global_batch_size,
                ignore=ignore,
                seed=1,
            )
            before = _weights(model)
            record = _restored(config, model, manager)
            record |= {"draws": _draws(), "seed": config.train.seed}
            after = _weights(model)
            record["untouched"] = all(torch.equal(after[k], v) for k, v in before.items())
            record |= {"weights": after, "lineage": manager.resumed_from}
            record["grad_accum_steps"] = config.train.grad_accum_steps
            torch.save(record, f"{root}/{phase}.rank{rank}.pt")


class TestAnExactResumeOnAnotherTopology:
    @pytest.mark.timeout(300)
    def test_four_ranks_need_the_flag_and_the_global_batch_the_source_saved(self, tmp_path):
        """A source saved on 2 ranks starts a run on 4 only with
        ``checkpoint.ignore_rank_state_mismatch``, as an auto-resume does, with its 8 sequences
        a step derived as 1 micro-step; 16 sequences are refused before any weight changes. No
        rank of 4 restores RNG streams the 2 saved, so every rank's are seeded anew from
        train.seed and step 3, not as the run started."""
        _tokens(tmp_path)
        spawn(_resize, 4, str(tmp_path))

        def outcomes(phase: str) -> list[dict]:
            return [
                torch.load(tmp_path / f"{phase}.rank{r}.pt", weights_only=False) for r in range(4)
            ]

        for outcome in outcomes("refused"):
            assert outcome["refused"].startswith("RankStateMismatchError: "), outcome["refused"]
            assert "saved with world_size=2 but this run has world_size=4" in outcome["refused"]
            assert "set checkpoint.ignore_rank_state_mismatch=true" in outcome["refused"]
        saved = torch.load(tmp_path / "saved.pt", weights_only=False)
        lineage = {"path": str((tmp_path / "src" / "step_3").resolve()), "step": 3}
        grown = outcomes("grown")
        reseed_for_resumed_step(grown[0]["seed"], 3)
        reseeded = _draws()
        _set_seed(grown[0]["seed"])
        started = _draws()
        for outcome in grown:
            assert outcome["returned"] == (3, TOKENS)
            assert outcome["grad_accum_steps"] == 1
            assert outcome["lineage"] == lineage
            for name, weight in saved.items():
                assert torch.equal(outcome["weights"][name], weight), name
            assert _same_draws(outcome["draws"], reseeded)
            assert not _same_draws(outcome["draws"], started)
        for outcome in outcomes("changed"):
            assert outcome["untouched"]
            assert "was saved with a global batch of 8 sequences" in outcome["refused"]
            assert "but this run's is 16 sequences" in outcome["refused"]

    def test_the_streams_are_seeded_anew_on_this_pipeline_stage_after_a_dropped_state(
        self, tmp_path, source, monkeypatch
    ):
        """restore_checkpoint seeds the streams for the resumed step after a load that dropped
        the saved RNG state, with the manager's pipeline stage, and after no other load."""
        seeded: list = []
        monkeypatch.setattr(
            "kempnerforge.checkpoint.manager.reseed_for_resumed_step",
            lambda *args: seeded.append(args),
        )
        config, model, _, manager = _small_run(tmp_path / "new", source / "step_2", 1)
        assert restore_checkpoint(config, model, None, manager) == (2, 20)
        assert seeded == []
        monkeypatch.setattr(type(manager), "rng_state_dropped", property(lambda _self: True))
        monkeypatch.setattr(type(manager), "pp_rank", property(lambda _self: 1))
        config, model, _, manager = _small_run(tmp_path / "other", source / "step_2", 1)
        assert restore_checkpoint(config, model, None, manager) == (2, 20)
        assert seeded == [(config.train.seed, 2, 1)]


class _Run(TrainingHook):
    """Records the steps a run trains, and stands in for a tracking backend: it names a new run
    when the config continues none, as WandB does when it starts."""

    def __init__(self, new_run_id: str) -> None:
        self.new_run_id = new_run_id
        self.started_with: str | None = None
        self.steps: list[int] = []

    def on_train_begin(self, config: JobConfig) -> None:
        self.started_with = config.metrics.wandb_run_id
        if not config.metrics.wandb_run_id:
            config.metrics.wandb_run_id = self.new_run_id

    def on_step_end(self, ctx: StepContext) -> None:
        self.steps.append(ctx.step)


def _train(
    tmp_path: Path,
    monkeypatch,
    run: str,
    max_steps: int,
    *,
    resume_path: Path | None = None,
    keep_last_n: int = 0,
    new_run_id: str = "RUN",
    window: DynamicCheckpointWindow | None = None,
    global_batch_size: int | None = None,
) -> _Run:
    """``run_training`` on one CPU process in ``tmp_path/run``, saving every step, and, inside
    ``window``, the steps it saves."""
    config = JobConfig(
        model=MODEL,
        train=TrainConfig(
            batch_size=2,
            seq_len=SEQ,
            max_steps=max_steps,
            compile_model=False,
            compute_precision="fp32",
            global_batch_size=global_batch_size,
        ),
        data=DataConfig(dataset_path=str(_tokens(tmp_path)), num_workers=0, pin_memory=False),
        checkpoint=CheckpointConfig(
            dir=str(tmp_path / run),
            interval=1,
            dyn_ckpt_window=window,
            keep_last_n=keep_last_n,
            resume_path=None if resume_path is None else str(resume_path),
        ),
    )
    _one_cpu_process(monkeypatch)
    monkeypatch.setattr(entry, "ShutdownHandler", lambda **_kw: FakeShutdownHandler())
    hook = _Run(new_run_id)
    entry.run_training(config, hooks=HookRunner([hook]))
    return hook


def _snapshot(root: Path) -> dict[str, tuple]:
    """Every entry under ``root``: a link's target, a file's bytes, mode and modification time.

    The ``.nfs*`` placeholders an NFS client keeps for a removed file that is still open are
    left out.
    """
    found: dict[str, tuple] = {}
    for directory, dirs, files in os.walk(root):
        for name in dirs + files:
            path = Path(directory, name)
            if name.startswith(".nfs"):
                continue
            key = str(path.relative_to(root))
            info = path.lstat()
            if path.is_symlink():
                found[key] = ("link", os.readlink(path))
            elif stat.S_ISDIR(info.st_mode):
                found[key] = ("dir",)
            else:
                found[key] = ("file", path.read_bytes(), info.st_mode, info.st_mtime_ns)
    return found


def _records(run_dir: Path, step: int) -> tuple[dict, dict]:
    """The ``metadata.json`` and ``train_state.pt`` of step ``step`` in ``run_dir``."""
    ckpt = run_dir / f"step_{step}"
    return (
        json.loads((ckpt / "metadata.json").read_text()),
        torch.load(ckpt / "train_state.pt", weights_only=False),
    )


class TestTheNewRunThroughRunTraining:
    """A source trains 3 steps and saves each; the new run starts from its step 2."""

    @staticmethod
    def _fork(tmp_path: Path, monkeypatch) -> tuple[Path, dict, dict]:
        """The source, a snapshot of it, and the lineage the new run records, after the source
        and a new run of steps 3 to 6 that keeps its 2 newest checkpoints."""
        _train(tmp_path, monkeypatch, "src", 3, new_run_id="SRC")
        source = tmp_path / "src" / "step_2"
        before = _snapshot(tmp_path / "src")
        hook = _train(
            tmp_path, monkeypatch, "new", 6, resume_path=source, keep_last_n=2, new_run_id="NEW"
        )
        assert hook.steps == [3, 4, 5, 6]
        assert hook.started_with == "", "the new run continued the source's tracking run"
        return source, before, {"path": str(source.resolve()), "step": 2}

    def test_the_new_run_records_its_lineage_and_leaves_the_source_unchanged(
        self, tmp_path, monkeypatch
    ):
        """Byte for byte, with the new run's retention removing two of its four checkpoints;
        its checkpoints record its own tracking run, not the source's."""
        source, before, lineage = self._fork(tmp_path, monkeypatch)
        assert _snapshot(tmp_path / "src") == before
        assert sorted(p.name for p in (tmp_path / "new").glob("step_*")) == ["step_5", "step_6"]
        assert os.readlink(tmp_path / "new" / "latest") == "step_6"
        for step in (5, 6):
            metadata, train_state = _records(tmp_path / "new", step)
            assert metadata["resumed_from"] == lineage
            assert train_state["resumed_from"] == lineage
            assert train_state["wandb_run_id"] == "NEW"
        assert _records(tmp_path / "src", 2)[1]["wandb_run_id"] == "SRC"

    def test_a_restart_resumes_its_own_checkpoints_and_carries_the_lineage_on(
        self, tmp_path, monkeypatch
    ):
        """Steps 7 and 8 follow the new run's step 6, not the source's step 2, in the new run's
        tracking run; a start without the setting carries the lineage on as well."""
        source, before, lineage = self._fork(tmp_path, monkeypatch)
        hook = _train(
            tmp_path, monkeypatch, "new", 8, resume_path=source, keep_last_n=2, new_run_id="X"
        )
        assert hook.steps == [7, 8]
        assert hook.started_with == "NEW"
        assert _records(tmp_path / "new", 8)[0]["resumed_from"] == lineage
        hook = _train(tmp_path, monkeypatch, "new", 9, keep_last_n=2, new_run_id="Y")
        assert hook.steps == [9]
        assert _records(tmp_path / "new", 9)[0]["resumed_from"] == lineage
        assert _snapshot(tmp_path / "src") == before

    @pytest.mark.parametrize("other", ["another-source", "no-source"])
    def test_a_later_start_from_another_lineage_is_refused_before_any_tensor_is_read(
        self, tmp_path, monkeypatch, other
    ):
        """The new run named with another source, and a run that started from none named with
        one, both stop naming the source each checkpoint records and the one named."""
        source, _, lineage = self._fork(tmp_path, monkeypatch)
        named = tmp_path / "src" / "step_3"
        run = "new"
        if other == "no-source":
            _train(tmp_path, monkeypatch, "plain", 1)
            named, run = source, "plain"
        reads: list = []
        monkeypatch.setattr(
            "kempnerforge.checkpoint.manager.dcp.load", lambda *a, **k: reads.append(a)
        )
        with pytest.raises(ValueError) as refused:
            _train(tmp_path, monkeypatch, run, 8, resume_path=named)
        message = str(refused.value)
        assert f"checkpoint.resume_path = '{named.resolve()}'" in message, message
        if other == "another-source":
            assert f"continues a run started from '{lineage['path']}'" in message, message
        else:
            assert "records no source" in message, message
        assert f"To start a new run from {named.resolve()}, set checkpoint.dir" in message
        assert reads == []

    @pytest.mark.parametrize("run", ["src/step_2/fork", "src"], ids=["dir-inside", "source-inside"])
    def test_a_refused_nesting_writes_nothing_into_the_source_run(self, tmp_path, monkeypatch, run):
        """A checkpoint.dir inside resume_path, and a resume_path inside checkpoint.dir, are
        refused before the run claims checkpoint.dir, so no directory, owner record or sweep of
        temp files reaches the source run."""
        _train(tmp_path, monkeypatch, "src", 3)
        before = _snapshot(tmp_path / "src")
        with pytest.raises(ValueError, match="inside"):
            _train(tmp_path, monkeypatch, run, 6, resume_path=tmp_path / "src" / "step_2")
        assert _snapshot(tmp_path / "src") == before

    @pytest.mark.parametrize("case", ["missing", "latest-link", "at-max-steps"])
    def test_a_first_start_refused_before_the_claim_creates_no_checkpoint_dir(
        self, tmp_path, monkeypatch, case
    ):
        """A path that cannot start the run is refused before the claim, so the refused start
        leaves no checkpoint.dir and no owner record behind."""
        _train(tmp_path, monkeypatch, "src", 3)
        named = {
            "missing": tmp_path / "src" / "step_9",
            "latest-link": tmp_path / "src" / "latest",
            "at-max-steps": tmp_path / "src" / "step_2",
        }[case]
        max_steps = 2 if case == "at-max-steps" else 6
        with pytest.raises(ValueError, match="checkpoint.resume_path"):
            _train(tmp_path, monkeypatch, "new", max_steps, resume_path=named)
        assert not (tmp_path / "new").exists()

    def test_a_start_the_load_refuses_releases_its_claim(self, tmp_path, monkeypatch):
        """Another global batch is refused in the load, after the claim. The start saved
        nothing, so it marks its owner record released, and a start with the source's global
        batch then trains in the same checkpoint.dir."""
        _train(tmp_path, monkeypatch, "src", 3, global_batch_size=2)
        source = tmp_path / "src" / "step_2"
        with pytest.raises(ValueError, match="was saved with a global batch of 2 sequences"):
            _train(tmp_path, monkeypatch, "new", 6, resume_path=source, global_batch_size=4)
        assert json.loads((tmp_path / "new" / ".owner").read_text())["released"] is True
        assert not list((tmp_path / "new").glob("step_*"))
        hook = _train(tmp_path, monkeypatch, "new", 6, resume_path=source, global_batch_size=2)
        assert hook.steps == [3, 4, 5, 6]

    def test_a_checkpoint_dir_of_incomplete_saves_defers_the_check_and_releases_the_claim(
        self, tmp_path, monkeypatch
    ):
        """checkpoint.dir holds only a step_N whose save never completed. Before the claim
        that may still be a checkpoint of the run's own, so the check defers; after it the
        lookup finds no complete one, the source is checked and refused, and the start
        releases its claim."""
        run_dir = tmp_path / "new"
        (run_dir / "step_1").mkdir(parents=True)
        missing = tmp_path / "src" / "step_9"
        entry.check_resume_path(
            JobConfig(checkpoint=CheckpointConfig(dir=str(run_dir), resume_path=str(missing)))
        )
        with pytest.raises(ValueError, match="does not exist"):
            _train(tmp_path, monkeypatch, "new", 6, resume_path=missing)
        assert json.loads((run_dir / ".owner").read_text())["released"] is True

    def test_a_dangling_latest_link_is_no_checkpoint_before_or_after_the_claim(
        self, tmp_path, monkeypatch
    ):
        """checkpoint.dir holds only a latest link to a step that is gone. The check before
        the claim takes it for a directory with no checkpoint, so a source that does not
        exist is refused before any owner record is written; a complete source then starts
        the run, which the lookup after the claim lets through, ignoring the link too."""
        _train(tmp_path, monkeypatch, "src", 3)
        run_dir = tmp_path / "new"
        run_dir.mkdir()
        (run_dir / "latest").symlink_to("step_5")
        with pytest.raises(ValueError, match="does not exist"):
            _train(tmp_path, monkeypatch, "new", 6, resume_path=tmp_path / "src" / "step_9")
        assert not (run_dir / ".owner").exists()
        hook = _train(tmp_path, monkeypatch, "new", 6, resume_path=tmp_path / "src" / "step_2")
        assert hook.steps == [3, 4, 5, 6]

    def test_its_checkpoint_compares_equal_to_the_uninterrupted_runs(self, tmp_path, monkeypatch):
        """A new run from step 2 saves at step 4 what a run that trained steps 1 to 4 saves. Its
        lineage describes the run that saved the checkpoint, not the state it holds, so the
        comparison lists it without counting it."""
        _train(tmp_path, monkeypatch, "src", 4)
        _train(tmp_path, monkeypatch, "new", 4, resume_path=tmp_path / "src" / "step_2")
        result = compare_checkpoints(tmp_path / "src" / "step_4", tmp_path / "new" / "step_4")
        assert result.match, result.report()
        differ = {entry["key"] for entry in result.not_compared if entry["differs"]}
        assert {"train_state.resumed_from", "metadata.resumed_from"} <= differ, differ

    def test_a_new_run_from_step_zero_saves_step_zero_in_its_own_directory(
        self, tmp_path, monkeypatch
    ):
        """Inside a dyn_ckpt_window from 0 a run saves step 0 before its first step, and so does
        a run started from another run's step_0, since that save rewrites none of the source's
        shards; it records the lineage there. A restart from the run's own step_0 saves step 0
        no more, since that save would rewrite the shards it loaded."""
        window = DynamicCheckpointWindow(start=0, stop=4)
        _train(tmp_path, monkeypatch, "src", 1, window=window)
        source = tmp_path / "src" / "step_0"
        before = _snapshot(tmp_path / "src")
        hook = _train(tmp_path, monkeypatch, "new", 1, resume_path=source, window=window)
        assert hook.steps == [1]
        lineage = {"path": str(source.resolve()), "step": 0}
        assert _records(tmp_path / "new", 0)[0]["resumed_from"] == lineage
        assert _snapshot(tmp_path / "src") == before

        own = _snapshot(tmp_path / "new" / "step_0")
        (tmp_path / "new" / "step_1").rename(tmp_path / "step_1_aside")
        (tmp_path / "new" / "latest").unlink()
        hook = _train(tmp_path, monkeypatch, "new", 1, resume_path=source, window=window)
        assert hook.steps == [1]
        assert _snapshot(tmp_path / "new" / "step_0") == own, "the restart saved step 0 again"
