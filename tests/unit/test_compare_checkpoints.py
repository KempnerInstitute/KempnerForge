"""``scripts/compare_checkpoints.py`` and ``kempnerforge.checkpoint.compare``.

Checkpoints written in this process: two saves of one state match; a changed element is
reported with its key and largest absolute difference; an optimizer entry, a tensor in one
checkpoint only, a shape and a dtype, a value where the other holds a tensor, an entry beside
the model and optimizer, and a missing ``metadata.json``; tolerances, and bool tensors; the
train state and ``metadata.json`` compared without the fields that describe the layout or the
saving run, a streamed dataset's position rank by rank, or rank 0's without each rank's, and
a position saved before ``global_position`` was recorded by its batch count, replica count
and saved batch size as saved, never normalized to samples, since a resume reads such a count
in batches of its own batch size, or by a mixture's count of samples; a train state without
a loader state, NaN, and a value JSON does not hold; the exit codes, a read error's included,
``--json`` and digests, and the refusals of a file that is no digest of this version, of a
``metadata.json`` that cannot be read and of a ``train_state.pt`` another user owns; and
checkpoints saved in pipeline stages, compared stage by stage, against another layout, and
with a stage whose save did not complete.
On gloo, the same state saved on 2 and on 4 ranks compares equal, and one changed element of
a model tensor or of an optimizer moment, or a changed step, is reported with exit 1.
"""

from __future__ import annotations

import copy
import dataclasses
import io
import json
import os
import re
import subprocess
import sys
import warnings
from collections.abc import Callable
from contextlib import redirect_stdout
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.utils.data import TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from compare_checkpoints import main

from kempnerforge.checkpoint.compare import (
    CheckpointCompareError,
    compare_checkpoints,
    tensor_difference,
)
from kempnerforge.checkpoint.state import PER_RANK_KEY, build_per_rank_envelope
from kempnerforge.config.checkpoint import CheckpointConfig
from kempnerforge.config.data import DataConfig
from kempnerforge.config.job import JobConfig
from kempnerforge.config.model import ModelConfig
from kempnerforge.config.optimizer import OptimizerConfig
from kempnerforge.config.training import TrainConfig
from kempnerforge.data.dataloader import StatefulDataLoader
from kempnerforge.data.sampler import DistributedSampler
from kempnerforge.distributed.parallel import build_parallel_model
from kempnerforge.training.data_pipeline import PhaseState
from kempnerforge.training.entry import build_checkpoint_manager
from kempnerforge.training.loop import checkpoint_extra
from kempnerforge.training.optimizer import build_optimizer
from kempnerforge.training.runtime import RuntimeContext, resolve_global_batch
from kempnerforge.training.scheduler import build_scheduler
from tests.gloo_ranks import gloo_group, spawn

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "compare_checkpoints.py"
Change = Callable[[dict, dict, dict, dict], None]
RECORD = {"global_batch_size": 8, "dp_size": 2, "batch_size": 2, "grad_accum_steps": 2}


def _state() -> tuple[dict, dict, dict, dict]:
    """The model, optimizer state, train state and metadata of one small checkpoint."""
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(4, 8, generator=generator)
    weight[1, 2] = 1.0
    model = {"w": weight, "b": torch.randn(8, generator=generator)}
    optimizer = {
        "state": {
            "w": {
                "exp_avg": torch.randn(4, 8, generator=generator),
                "exp_avg_sq": torch.rand(4, 8, generator=generator),
                "step": torch.tensor(3.0),
            }
        },
        "param_groups": [{"lr": 0.01, "betas": (0.9, 0.95), "params": ["w", "b"]}],
    }
    train_state = {
        "step": 3,
        "tokens_seen": 96,
        "phase_idx": 0,
        "scheduler": {"base_lrs": [0.01], "last_epoch": 3, "_last_lr": [0.005]},
        "dataloader": {
            "epoch": 0,
            "batch_size": 2,
            "dataset_length": 40,
            "sampler": {"epoch": 0, "seed": 0, "num_replicas": 2, "rank": 0},
            "global_position": 24,
            "batches_yielded": 6,
            "base_seed_rng_state": None,
        },
        "rng": {"torch_cpu": torch.random.get_rng_state()},
        "plugins": [],
        "global_batch": dict(RECORD),
    }
    metadata = {"step": 3, "tokens_seen": 96, "plugins": [], "global_batch": dict(RECORD)}
    return model, optimizer, train_state, metadata


def _checkpoint(
    path: Path,
    change: Change | None = None,
    *,
    train_state: bool = True,
    metadata_json: bool = True,
    others: dict | None = None,
) -> Path:
    """Write ``_state()``, changed by ``change``, as a checkpoint step directory in one process,
    with the DCP entries ``others`` beside the model and optimizer."""
    model, optimizer, state, metadata = copy.deepcopy(_state())
    if change is not None:
        change(model, optimizer, state, metadata)
    path.mkdir(parents=True)
    entries = {"model": model, "optimizer": optimizer, **(others or {})}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dcp.save(entries, checkpoint_id=str(path), no_dist=True)
    if train_state:
        torch.save(state, path / "train_state.pt")
    if metadata_json:
        (path / "metadata.json").write_text(json.dumps(metadata))
    return path


def _staged(path: Path, change: Change | None = None) -> Path:
    """Write ``_state()``, changed by ``change``, as a checkpoint of 2 pipeline stages: stage 0
    holds model tensor ``w`` and the optimizer state in ``pp0/``, stage 1 tensor ``b`` in
    ``pp1/``, and ``metadata.json`` records the degree."""
    model, optimizer, state, metadata = copy.deepcopy(_state())
    if change is not None:
        change(model, optimizer, state, metadata)
    path.mkdir(parents=True)
    stages = [{"model": {"w": model["w"]}, "optimizer": optimizer}, {"model": {"b": model["b"]}}]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for stage, entries in enumerate(stages):
            dcp.save(entries, checkpoint_id=str(path / f"pp{stage}"), no_dist=True)
    torch.save(state, path / "train_state.pt")
    (path / "metadata.json").write_text(json.dumps({**metadata, "pp": 2}))
    return path


def _streamed(counts: tuple[int, int]) -> Change:
    """A change to a streamed dataset's position on 2 data-parallel ranks, rank ``r`` having
    drawn ``counts[r]`` batches, saved as the training entry saves a ``StreamingDataLoader``:
    rank 0's state as ``dataloader``, every rank's in the per-rank envelope."""

    def change(_model, _optimizer, state, _metadata):
        stream = {"source": {"name": "web"}, "data_parallel_size": 2, "seed": 0, "batch_size": 2}
        loaders = [
            {
                "epoch": 0,
                "batches_yielded": count,
                "stream": stream,
                "data_parallel_rank": rank,
                "base_seed_rng_state": None,
            }
            for rank, count in enumerate(counts)
        ]
        state["dataloader"] = loaders[0]
        state[PER_RANK_KEY] = build_per_rank_envelope(
            {
                rank: {"rng": state["rng"], "dataloader": loader}
                for rank, loader in enumerate(loaders)
            },
            world_size=2,
            data_parallel={0: (0, 2), 1: (1, 2)},
        )

    return change


def _older_position(batches: int, replicas: int | None, batch_size: int | None) -> Change:
    """A change to a loader state as a version that predates ``global_position`` saved it: rank
    0's ``batches_yielded`` on ``replicas`` ranks, with no sampler state when ``replicas`` is
    None, and with its ``batch_size`` when one is given."""

    def change(_model, _optimizer, state, _metadata):
        loader: dict = {"epoch": 0, "batches_yielded": batches}
        if replicas is not None:
            loader["sampler"] = {"epoch": 0, "seed": 0, "num_replicas": replicas, "rank": 0}
        if batch_size is not None:
            loader["batch_size"] = batch_size
        state["dataloader"] = loader

    return change


def _resumed_at(path: Path, batch_size: int) -> int:
    """The sample of the epoch's global order a loader of ``batch_size`` on rank 0 of 2 resumes
    at from the loader state saved in ``path``, as a resume restores it."""
    dataset = TensorDataset(torch.arange(400))
    loader = StatefulDataLoader(
        dataset,
        batch_size=batch_size,
        sampler=DistributedSampler(dataset, num_replicas=2, rank=0, seed=0),
        config=DataConfig(num_workers=0, pin_memory=False),
    )
    loader.load_state_dict(torch.load(path / "train_state.pt", weights_only=False)["dataloader"])
    return loader.state_dict()["global_position"]


def _run(*argv: str) -> tuple[int, str]:
    """``main`` on ``argv``: its exit code, an argument error's included, and what it printed."""
    out = io.StringIO()
    with redirect_stdout(out):
        try:
            code = main(list(argv))
        except SystemExit as exit_:
            code = exit_.code
    return int(code or 0), out.getvalue()


def _keys(result) -> list[str]:
    return [difference["key"] for difference in result.differences]


class TestOneProcess:
    def test_two_saves_of_one_state_match(self, tmp_path):
        a, b = _checkpoint(tmp_path / "a"), _checkpoint(tmp_path / "b")
        result = compare_checkpoints(a, b)
        assert result.match
        assert result.differences == []
        assert result.compared == {
            "model": 2,
            "optimizer": 6,
            "other": 0,
            "train_state": 13,
            "metadata": 4,
        }
        code, out = _run(str(a), str(b))
        assert code == 0
        assert out.splitlines()[-1] == "The checkpoints match."

    def test_a_changed_element_is_reported_with_its_key_and_largest_difference(self, tmp_path):
        def change(model, *_):
            model["w"][1, 2] = 1.5

        a, b = _checkpoint(tmp_path / "a"), _checkpoint(tmp_path / "b", change)
        result = compare_checkpoints(a, b)
        assert result.differences == [
            {"key": "model.w", "kind": "value", "numel": 32, "differing": 1, "max_abs_diff": 0.5}
        ]
        code, out = _run(str(a), str(b))
        assert code == 1
        assert "model.w: 1 of 32 values differ, largest absolute difference 0.5" in out
        assert out.splitlines()[-2:] == [
            "Compared 2 model tensors, 6 optimizer entries, 0 other entries, 13 train state "
            "fields and 4 metadata.json fields: 1 differ, 0 only in A, 0 only in B.",
            "The checkpoints differ.",
        ]

    def test_an_optimizer_moment_and_a_param_group_setting_are_compared(self, tmp_path):
        """Each of Adam's two moments, and a param group's learning rate."""

        def change(_model, optimizer, *_):
            optimizer["state"]["w"]["exp_avg"][0, 0] += 2.0
            optimizer["state"]["w"]["exp_avg_sq"][1, 3] += 0.5
            optimizer["param_groups"][0]["lr"] = 0.02

        result = compare_checkpoints(
            _checkpoint(tmp_path / "a"), _checkpoint(tmp_path / "b", change)
        )
        assert _keys(result) == [
            "optimizer.param_groups.0.lr",
            "optimizer.state.w.exp_avg",
            "optimizer.state.w.exp_avg_sq",
        ]
        assert result.differences[0] == {
            "key": "optimizer.param_groups.0.lr",
            "kind": "value",
            "a": 0.01,
            "b": 0.02,
        }
        assert [d["differing"] for d in result.differences[1:]] == [1, 1]
        assert result.differences[2]["max_abs_diff"] == pytest.approx(0.5)

    def test_a_tensor_in_one_checkpoint_only_is_reported(self, tmp_path):
        def extra(model, *_):
            model["extra"] = torch.zeros(3)

        a, b = _checkpoint(tmp_path / "a"), _checkpoint(tmp_path / "b", extra)
        result = compare_checkpoints(a, b)
        assert result.differences == [
            {"key": "model.extra", "kind": "only_in_b", "what": "float32 [3]"}
        ]
        assert compare_checkpoints(b, a).differences[0]["kind"] == "only_in_a"
        code, out = _run(str(a), str(b))
        assert code == 1
        assert "model.extra: only in B (float32 [3])" in out
        assert "0 differ, 0 only in A, 1 only in B." in out

    def test_a_shape_or_dtype_that_differs_is_reported_without_the_values(self, tmp_path):
        def change(model, *_):
            model["b"] = torch.zeros(9)
            model["w"] = model["w"].double()

        a, b = _checkpoint(tmp_path / "a"), _checkpoint(tmp_path / "b", change)
        result = compare_checkpoints(a, b)
        assert result.differences == [
            {"key": "model.b", "kind": "shape", "a": [8], "b": [9]},
            {"key": "model.w", "kind": "dtype", "a": "float32", "b": "float64"},
        ]
        code, out = _run(str(a), str(b))
        assert code == 1
        assert out.splitlines()[2:4] == [
            "model.b: shape [8] in A, [9] in B",
            "model.w: dtype float32 in A, float64 in B",
        ]

    def test_a_missing_train_state_is_reported(self, tmp_path):
        a = _checkpoint(tmp_path / "a")
        b = _checkpoint(tmp_path / "b", train_state=False)
        assert compare_checkpoints(a, b).differences == [
            {"key": "train_state.pt", "kind": "only_in_a"}
        ]

    def test_a_missing_metadata_json_is_reported_unless_both_lack_it(self, tmp_path):
        a = _checkpoint(tmp_path / "a")
        b = _checkpoint(tmp_path / "b", metadata_json=False)
        c = _checkpoint(tmp_path / "c", metadata_json=False)
        assert compare_checkpoints(a, b).differences == [
            {"key": "metadata.json", "kind": "only_in_a"}
        ]
        result = compare_checkpoints(b, c)
        assert result.match
        assert result.compared["metadata"] == 0

    def test_a_value_where_the_other_holds_a_tensor_is_reported_as_another_type(self, tmp_path):
        def as_value(model, *_):
            model["scale"] = 2.0

        def as_tensor(model, *_):
            model["scale"] = torch.tensor(2.0)

        a, b = _checkpoint(tmp_path / "a", as_value), _checkpoint(tmp_path / "b", as_tensor)
        assert compare_checkpoints(a, b).differences == [
            {
                "key": "model.scale",
                "kind": "type",
                "a": "a value that is not a tensor",
                "b": "float32 []",
            }
        ]
        code, out = _run(str(a), str(b))
        assert code == 1
        assert "model.scale: a value that is not a tensor in A, float32 [] in B" in out

    def test_an_entry_beside_the_model_and_optimizer_is_compared_as_another_entry(self, tmp_path):
        a = _checkpoint(tmp_path / "a", others={"extra": {"w": torch.zeros(2, 3)}})
        b = _checkpoint(tmp_path / "b", others={"extra": {"w": torch.ones(2, 3)}})
        result = compare_checkpoints(a, b)
        assert result.compared["other"] == 1
        assert result.differences == [
            {"key": "extra.w", "kind": "value", "numel": 6, "differing": 6, "max_abs_diff": 1.0}
        ]
        assert (
            "Compared 2 model tensors, 6 optimizer entries, 1 other entries"
            in _run(str(a), str(b))[1]
        )


class TestTolerances:
    def test_bitwise_by_default_and_within_a_tolerance_when_given(self):
        x = torch.tensor([1.0, 2.0, 0.0])
        y = torch.tensor([1.0, 2.0 + 2**-20, -0.0])
        assert tensor_difference(x, y) == {"numel": 3, "differing": 2, "max_abs_diff": 2**-20}
        assert tensor_difference(x, y, atol=1e-5) is None
        assert tensor_difference(x, y, rtol=1e-5) is None
        assert tensor_difference(x, y, rtol=1e-9)["differing"] == 1

    def test_nan_matches_nan_and_differs_from_a_number(self):
        nan = torch.tensor([float("nan"), 1.0])
        assert tensor_difference(nan, nan.clone()) is None
        assert tensor_difference(nan, torch.tensor([0.0, 1.0])) == {
            "numel": 2,
            "differing": 1,
            "max_abs_diff": float("inf"),
        }

    def test_a_bool_tensor_is_compared_bitwise_with_a_tolerance_or_without(self):
        """Its largest difference is 1 when any element differs."""
        x = torch.tensor([True, False, True])
        y = torch.tensor([True, True, True])
        expected = {"numel": 3, "differing": 1, "max_abs_diff": 1.0}
        assert tensor_difference(x, y) == expected
        assert tensor_difference(x, y, atol=1.0) == expected
        assert tensor_difference(x, x.clone(), rtol=0.5) is None

    def test_a_tolerance_applies_to_the_checkpoints_tensors(self, tmp_path):
        def nudge(model, *_):
            model["w"][1, 2] = 1.0 + 1e-6

        a, b = _checkpoint(tmp_path / "a"), _checkpoint(tmp_path / "b", nudge)
        assert _run(str(a), str(b))[0] == 1
        assert _run(str(a), str(b), "--atol", "1e-5")[0] == 0
        assert _run(str(a), str(b), "--rtol", "1e-5")[0] == 0


class TestTheTrainStateAndMetadata:
    def test_the_fields_that_describe_the_layout_are_listed_and_not_compared(self, tmp_path):
        """A resume on 4 ranks of 2 sequences saves another replica count, batch count, RNG
        state and global batch layout, at the same position of the same global batch; a run
        started from checkpoint.resume_path records its source as resumed_from."""

        def four_ranks(_model, _optimizer, state, metadata):
            state["dataloader"]["sampler"].update(num_replicas=4)
            state["dataloader"]["batches_yielded"] = 3
            state["rng"] = {"torch_cpu": torch.zeros(5, dtype=torch.uint8)}
            layout = {"dp_size": 4, "grad_accum_steps": 1}
            state["global_batch"].update(layout)
            metadata["global_batch"].update(layout)
            metadata["tracking"] = [{"backend": "tensorboard", "log_dir": "tb_logs"}]
            state["resumed_from"] = {"path": "/runs/a/step_2", "step": 2}
            metadata["resumed_from"] = {"path": "/runs/a/step_2", "step": 2}

        a, b = _checkpoint(tmp_path / "a"), _checkpoint(tmp_path / "b", four_ranks)
        result = compare_checkpoints(a, b)
        assert result.match
        differ = [entry["key"] for entry in result.not_compared if entry["differs"]]
        assert differ == [
            "train_state.dataloader.batches_yielded",
            "train_state.dataloader.sampler.num_replicas",
            "train_state.global_batch.dp_size",
            "train_state.global_batch.grad_accum_steps",
            "train_state.resumed_from",
            "train_state.rng",
            "metadata.global_batch.dp_size",
            "metadata.global_batch.grad_accum_steps",
            "metadata.resumed_from",
            "metadata.tracking",
        ]
        code, out = _run(str(a), str(b))
        assert code == 0
        assert "Not compared, as they describe the layout or the saving run, and differ:" in out

    def test_the_data_position_step_and_global_batch_are_compared(self, tmp_path):
        """And the run's other records, such as the data phase it is in."""

        def change(_model, _optimizer, state, metadata):
            state["dataloader"]["global_position"] = 26
            state["step"] = metadata["step"] = 4
            state["global_batch"]["global_batch_size"] = 16
            state["phase_idx"] = 1

        result = compare_checkpoints(
            _checkpoint(tmp_path / "a"), _checkpoint(tmp_path / "b", change)
        )
        assert _keys(result) == [
            "train_state.dataloader.global_position",
            "train_state.global_batch.global_batch_size",
            "train_state.phase_idx",
            "train_state.step",
            "metadata.step",
        ]
        assert result.differences[0] == {
            "key": "train_state.dataloader.global_position",
            "kind": "value",
            "a": 24,
            "b": 26,
        }

    @pytest.mark.parametrize(
        ("replicas", "batch_size"),
        [(2, None), (2, 2), (None, None)],
        ids=["without_a_batch_size", "with_a_batch_size", "without_a_sampler_state"],
    )
    def test_an_older_position_counted_in_batches_is_compared(self, tmp_path, replicas, batch_size):
        """A loader state saved before global_position was recorded counts one rank's batches,
        which is its position: 3 and 4 batches on 2 ranks resume at different samples. The
        count is compared as saved, with a saved batch size or without one, and without a
        sampler state."""
        a = _checkpoint(tmp_path / "a", _older_position(3, replicas, batch_size))
        same = _checkpoint(tmp_path / "same", _older_position(3, replicas, batch_size))
        b = _checkpoint(tmp_path / "b", _older_position(4, replicas, batch_size))
        assert compare_checkpoints(a, same).match
        result = compare_checkpoints(a, b)
        assert result.differences == [
            {"key": "train_state.dataloader.batches_yielded", "kind": "value", "a": 3, "b": 4}
        ]
        assert _run(str(a), str(b))[0] == 1

    def test_an_older_position_is_compared_as_saved_as_a_resume_reads_it(self, tmp_path):
        """3 batches of a saved 4 and 6 batches of a saved 2, on 2 ranks, would both be 24
        samples if each count were multiplied by its saved batch size, but a resume reads such a
        count in batches of its own batch size: at 2, the first resumes at sample 12 and the
        second at 24. So the count and the saved batch size are compared as saved, and differ.
        6 batches on 2 ranks and 3 on 4 differ in the count and the replica count the same way,
        with a saved batch size or without one."""
        a = _checkpoint(tmp_path / "a", _older_position(3, 2, 4))
        b = _checkpoint(tmp_path / "b", _older_position(6, 2, 2))
        assert (_resumed_at(a, batch_size=2), _resumed_at(b, batch_size=2)) == (12, 24)
        result = compare_checkpoints(a, b)
        assert result.differences == [
            {"key": "train_state.dataloader.batch_size", "kind": "value", "a": 4, "b": 2},
            {"key": "train_state.dataloader.batches_yielded", "kind": "value", "a": 3, "b": 6},
        ]
        assert _run(str(a), str(b))[0] == 1
        for batch_size in (2, None):
            name = f"sized_{batch_size}"
            a = _checkpoint(tmp_path / f"a_{name}", _older_position(6, 2, batch_size))
            b = _checkpoint(tmp_path / f"b_{name}", _older_position(3, 4, batch_size))
            assert _keys(compare_checkpoints(a, b)) == [
                "train_state.dataloader.batches_yielded",
                "train_state.dataloader.sampler.num_replicas",
            ]

    def test_a_stream_position_is_compared_rank_by_rank(self, tmp_path):
        """A streamed dataset's position is each data-parallel rank's epoch and batch count,
        from the per-rank state, so a count that differs on rank 1 alone is reported."""
        a = _checkpoint(tmp_path / "a", _streamed((3, 3)))
        same = _checkpoint(tmp_path / "same", _streamed((3, 3)))
        b = _checkpoint(tmp_path / "b", _streamed((3, 4)))
        assert compare_checkpoints(a, same).match
        assert compare_checkpoints(a, b).differences == [
            {
                "key": "train_state.dataloader.data_parallel_ranks.1",
                "kind": "value",
                "a": [0, 3],
                "b": [0, 4],
            }
        ]

    @pytest.mark.parametrize("ranks", ["no_per_rank_state", "no_data_parallel_rank"])
    def test_a_stream_position_without_each_ranks_position_is_rank_zeros(self, tmp_path, ranks):
        """Saved without the per-rank envelope, or with loader states that do not record their
        data-parallel rank, a stream's position is rank 0's batch count alone."""

        def counted(count: int) -> Change:
            streamed = _streamed((count, count))

            def change(model, optimizer, state, metadata):
                streamed(model, optimizer, state, metadata)
                if ranks == "no_per_rank_state":
                    del state[PER_RANK_KEY]
                    return
                for entry in state[PER_RANK_KEY]["ranks"].values():
                    entry["dataloader"] = {
                        k: v for k, v in entry["dataloader"].items() if k != "data_parallel_rank"
                    }

            return change

        a = _checkpoint(tmp_path / "a", counted(3))
        b = _checkpoint(tmp_path / "b", counted(4))
        assert compare_checkpoints(a, b).differences == [
            {"key": "train_state.dataloader.batches_yielded", "kind": "value", "a": 3, "b": 4}
        ]

    def test_an_older_mixture_position_is_its_count_of_samples(self, tmp_path):
        """A mixture's loader state saved before global_position was recorded counts
        samples_consumed, compared as saved; its batch count and batch size are then listed as
        not compared."""

        def older(samples: int, batches: int, batch_size: int) -> Change:
            def change(_model, _optimizer, state, _metadata):
                state["dataloader"] = {
                    "epoch": 0,
                    "samples_consumed": samples,
                    "batches_yielded": batches,
                    "batch_size": batch_size,
                    "sampler": {"epoch": 0, "seed": 0, "num_replicas": 2, "rank": 0},
                }

            return change

        a = _checkpoint(tmp_path / "a", older(12, 6, 2))
        same = _checkpoint(tmp_path / "same", older(12, 3, 4))
        b = _checkpoint(tmp_path / "b", older(14, 7, 2))
        result = compare_checkpoints(a, same)
        assert result.match
        assert [entry["key"] for entry in result.not_compared if entry["differs"]] == [
            "train_state.dataloader.batch_size",
            "train_state.dataloader.batches_yielded",
        ]
        assert compare_checkpoints(a, b).differences == [
            {"key": "train_state.dataloader.samples_consumed", "kind": "value", "a": 12, "b": 14}
        ]

    def test_a_train_state_without_a_loader_state_is_compared_as_saved(self, tmp_path):
        """A run without a stateful loader saves no data position: against one with a
        position, that record is only in A and each field of the position only in B."""

        def no_loader(_model, _optimizer, state, _metadata):
            state["dataloader"] = None

        a = _checkpoint(tmp_path / "a", no_loader)
        same = _checkpoint(tmp_path / "same", no_loader)
        b = _checkpoint(tmp_path / "b")
        assert compare_checkpoints(a, same).match
        assert compare_checkpoints(a, b).differences == [
            {"key": "train_state.dataloader", "kind": "only_in_a"},
            {"key": "train_state.dataloader.dataset_length", "kind": "only_in_b"},
            {"key": "train_state.dataloader.epoch", "kind": "only_in_b"},
            {"key": "train_state.dataloader.global_position", "kind": "only_in_b"},
            {"key": "train_state.dataloader.sampler.epoch", "kind": "only_in_b"},
            {"key": "train_state.dataloader.sampler.seed", "kind": "only_in_b"},
        ]

    def test_nan_matches_nan_and_another_object_compares_by_its_repr(self, tmp_path):
        """A record of the run that is NaN in both matches; one that JSON does not hold, such
        as a dtype, is compared by its repr."""

        def records(loss: float, dtype: torch.dtype) -> Change:
            def change(_model, _optimizer, state, _metadata):
                state["last_loss"] = loss
                state["autocast_dtype"] = dtype

            return change

        a = _checkpoint(tmp_path / "a", records(float("nan"), torch.bfloat16))
        same = _checkpoint(tmp_path / "same", records(float("nan"), torch.bfloat16))
        b = _checkpoint(tmp_path / "b", records(2.5, torch.float16))
        assert compare_checkpoints(a, same).match
        assert compare_checkpoints(a, b).differences == [
            {
                "key": "train_state.autocast_dtype",
                "kind": "value",
                "a": "torch.bfloat16",
                "b": "torch.float16",
            },
            {"key": "train_state.last_loss", "kind": "value", "a": "nan", "b": 2.5},
        ]


class TestTheScript:
    def test_json_holds_the_verdict_the_counts_and_each_difference(self, tmp_path):
        def change(model, *_):
            model["w"][1, 2] = 1.5

        a, b = _checkpoint(tmp_path / "a"), _checkpoint(tmp_path / "b", change)
        code, out = _run(str(a), str(b), "--json")
        report = json.loads(out)
        assert code == 1
        assert report["match"] is False
        assert (report["a"], report["b"]) == (str(a.resolve()), str(b.resolve()))
        assert report["compared"]["model"] == 2
        assert report["differences"] == [
            {"key": "model.w", "kind": "value", "numel": 32, "differing": 1, "max_abs_diff": 0.5}
        ]
        assert json.loads(_run(str(a), str(a), "--json")[1])["match"] is True

    def test_the_script_exits_0_when_they_match_and_1_when_they_differ(self, tmp_path):
        def change(_model, _optimizer, state, _metadata):
            state["tokens_seen"] = 97

        a, b = _checkpoint(tmp_path / "a"), _checkpoint(tmp_path / "b", change)
        for other, code in ((a, 0), (b, 1)):
            done = subprocess.run(
                [sys.executable, str(SCRIPT), str(a), str(other)], capture_output=True, text=True
            )
            assert done.returncode == code, done.stderr
        assert "train_state.tokens_seen: 96 in A, 97 in B" in done.stdout

    @pytest.mark.parametrize(
        ("argv", "message"),
        [
            (("{missing}", "{a}"), "does not exist"),
            (("{empty}", "{a}"), "holds no DCP index"),
            (("{text}", "{a}"), "is neither a checkpoint step directory nor a digest"),
            (("{a}",), "give two checkpoints to compare, or one with --digest"),
            (("--digest", "{a}", "{a}"), "--digest takes one checkpoint and no tolerance"),
            (("{a}", "{a}", "--atol", "-1"), "atol must be a number >= 0, got -1.0"),
            (("{a}", "{a}", "--rtol", "x"), "argument --rtol: invalid float value"),
            (
                ("{record}", "{a}"),
                '{record} is a file but not a checkpoint digest: it has no "format": '
                '"kempnerforge.checkpoint_digest"',
            ),
            (
                ("{newer}", "{a}"),
                "{newer} is a digest of version 2, and this version reads version 1",
            ),
            (("--digest", "{text}"), "{text} is not a checkpoint step directory"),
        ],
        ids=[
            "missing",
            "not-a-checkpoint",
            "not-a-digest",
            "one-path",
            "digest-and-b",
            "negative",
            "not-a-number",
            "json-but-not-a-digest",
            "digest-of-a-newer-version",
            "digest-of-a-file",
        ],
    )
    def test_a_usage_error_exits_2(self, tmp_path, capsys, argv, message):
        a = _checkpoint(tmp_path / "a")
        (tmp_path / "empty").mkdir()
        (tmp_path / "text").write_text("not JSON")
        (tmp_path / "record.json").write_text(json.dumps({"step": 3}))
        newer = {"format": "kempnerforge.checkpoint_digest", "version": 2}
        (tmp_path / "newer.json").write_text(json.dumps(newer))
        paths = {"a": a, "missing": tmp_path / "missing", "empty": tmp_path / "empty"}
        paths.update(text=tmp_path / "text", record=tmp_path / "record.json")
        paths["newer"] = tmp_path / "newer.json"
        code, _ = _run(*(arg.format(**paths) for arg in argv))
        assert code == 2
        assert message.format(**paths) in capsys.readouterr().err

    @pytest.mark.parametrize(
        ("damage", "message"),
        [
            ("not-json", "{path} is not valid JSON: Expecting"),
            ("not-an-object", "{path} holds list, not an object"),
        ],
        ids=["not-json", "not-an-object"],
    )
    def test_a_metadata_json_that_cannot_be_read_exits_2(self, tmp_path, capsys, damage, message):
        a, b = _checkpoint(tmp_path / "a"), _checkpoint(tmp_path / "b")
        path = b / "metadata.json"
        path.write_text("{" if damage == "not-json" else "[1]")
        with pytest.raises(CheckpointCompareError, match="metadata.json"):
            compare_checkpoints(a, b)
        assert _run(str(a), str(b))[0] == 2
        assert message.format(path=path.resolve()) in capsys.readouterr().err

    def test_a_train_state_another_user_owns_is_refused_unread(self, tmp_path, capsys, monkeypatch):
        """``train_state.pt`` is a pickle, so the comparison refuses one another user owns, as
        a load does, and exits 2."""
        a, b = _checkpoint(tmp_path / "a"), _checkpoint(tmp_path / "b")
        uid = os.getuid()
        monkeypatch.setattr(os, "getuid", lambda: uid + 12345)
        refusal = f"Refusing to load {(a / 'train_state.pt').resolve()}: owned by uid={uid}"
        with pytest.raises(CheckpointCompareError, match=re.escape(refusal)):
            compare_checkpoints(a, b)
        assert _run(str(a), str(b))[0] == 2
        assert refusal in capsys.readouterr().err

    @pytest.mark.parametrize("damage", ["lost-shard", "damaged-train-state"])
    def test_a_checkpoint_that_cannot_be_read_exits_2(self, tmp_path, damage):
        """A read that fails says nothing of whether the checkpoints differ, so the script
        exits 2, not 1, and names the error."""
        a, b = _checkpoint(tmp_path / "a"), _checkpoint(tmp_path / "b")
        if damage == "lost-shard":
            for shard in b.glob("*.distcp"):
                shard.unlink()
        else:
            (b / "train_state.pt").write_bytes(b"not a pickle")
        done = subprocess.run(
            [sys.executable, str(SCRIPT), str(a), str(b)], capture_output=True, text=True
        )
        assert done.returncode == 2, done.stderr
        assert done.stdout == ""
        assert "compare_checkpoints.py: error: " in done.stderr, done.stderr

    def test_a_digest_recorded_once_compares_with_the_checkpoint_later(self, tmp_path, capsys):
        def change(model, *_):
            model["w"][1, 2] = 1.5

        a, b = _checkpoint(tmp_path / "a"), _checkpoint(tmp_path / "b", change)
        code, out = _run("--digest", str(a))
        assert code == 0
        digest = tmp_path / "a_digest.json"
        digest.write_text(out)
        assert json.loads(out)["entries"]["model.w"]["dtype"] == "float32"
        assert _run(str(digest), str(a))[0] == 0
        assert _run(str(digest), str(digest))[0] == 0
        assert _run(str(a), str(digest))[0] == 0
        code, out = _run(str(digest), str(b), "--json")
        assert code == 1
        differences = json.loads(out)["differences"]
        assert [(d["key"], d["kind"]) for d in differences] == [("model.w", "digest")]
        sha_a, sha_b = differences[0]["a"], differences[0]["b"]
        assert (
            f"model.w: the values differ (SHA-256 {sha_a[:12]} in A, {sha_b[:12]} in B)"
            in (_run(str(digest), str(b))[1])
        )
        assert _run(str(digest), str(b), "--atol", "1")[0] == 2
        assert "a digest does not hold" in capsys.readouterr().err
        with pytest.raises(CheckpointCompareError, match="a digest does not hold"):
            compare_checkpoints(digest, b, rtol=0.1)


FLAT = "saved without pipeline parallelism, with one DCP index at its top"
TWO_STAGES = "saved with pipeline parallelism at pp=2, with one DCP index per stage in pp0/ to pp1/"


class TestPipelineStages:
    def test_staged_checkpoints_compare_each_stages_entries_by_name(self, tmp_path):
        def change(model, *_):
            model["w"][1, 2] = 1.5

        a, b = _staged(tmp_path / "a"), _staged(tmp_path / "b", change)
        assert compare_checkpoints(a, _staged(tmp_path / "same")).match
        result = compare_checkpoints(a, b)
        assert result.differences == [
            {
                "key": "pp0/model.w",
                "kind": "value",
                "numel": 32,
                "differing": 1,
                "max_abs_diff": 0.5,
            }
        ]
        assert (result.compared["model"], result.compared["optimizer"]) == (2, 6)

    def test_checkpoints_of_other_pipeline_layouts_are_reported_and_their_entries_not_compared(
        self, tmp_path
    ):
        a, b = _checkpoint(tmp_path / "a"), _staged(tmp_path / "b")
        result = compare_checkpoints(a, b)
        assert result.differences == [
            {"key": "layout", "kind": "layout", "a": FLAT, "b": TWO_STAGES},
            {"key": "metadata.pp", "kind": "only_in_b"},
        ]
        assert (result.compared["model"], result.compared["optimizer"]) == (0, 0)
        code, out = _run(str(a), str(b))
        assert code == 1
        assert f"layout: {FLAT} in A, {TWO_STAGES} in B, so their entries are not compared" in out

    def test_a_stage_whose_save_did_not_complete_cannot_be_compared(self, tmp_path, capsys):
        a, b = _staged(tmp_path / "a"), _staged(tmp_path / "b")
        (b / "pp1" / ".metadata").unlink()
        refusal = (
            f"{b.resolve() / 'pp1'} holds no DCP index (.metadata): the save of that stage did "
            "not complete"
        )
        with pytest.raises(CheckpointCompareError, match=re.escape(refusal)):
            compare_checkpoints(a, b)
        assert _run(str(a), str(b))[0] == 2
        assert refusal in capsys.readouterr().err


MODEL = ModelConfig(dim=16, n_layers=1, n_heads=2, vocab_size=32, max_seq_len=16)
FP32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
EMBEDDING = "token_embedding.embedding.weight"
SAVES = ("same", "model", "moment", "stepped")


def _build(rank: int, dp: int, root: str, seed: int) -> tuple:
    """A tiny FSDP2 model of ``dp`` ranks with its optimizer, scheduler and loader, its
    accumulation derived from 8 sequences a step."""
    mesh = init_device_mesh("cpu", (dp,), mesh_dim_names=("dp_shard",))
    config = JobConfig(
        model=MODEL,
        train=TrainConfig(
            batch_size=2,
            seq_len=8,
            global_batch_size=8,
            compile_model=False,
            compute_precision="fp32",
        ),
        optimizer=OptimizerConfig(lr=1e-2, fused=False),
        checkpoint=CheckpointConfig(dir=f"{root}/a", ignore_rank_state_mismatch=True),
    )
    resolve_global_batch(config, mesh)
    runtime = RuntimeContext(rank, rank, dp, torch.device("cpu"), mesh)
    torch.manual_seed(seed)
    model = build_parallel_model(
        MODEL, torch.device("cpu"), mesh, mp_policy=FP32, param_dtype=torch.float32
    )
    optimizer = build_optimizer(model, config.optimizer)
    scheduler = build_scheduler(optimizer, config.scheduler, max_steps=10)
    dataset = TensorDataset(torch.arange(40))
    sampler = DistributedSampler(dataset, num_replicas=dp, rank=rank, seed=0)
    loader = StatefulDataLoader(
        dataset, batch_size=2, sampler=sampler, config=DataConfig(num_workers=0, pin_memory=False)
    )
    return config, runtime, model, optimizer, scheduler, loader


def _manager(config: JobConfig, runtime, model, optimizer, directory: str):
    checkpoint = dataclasses.replace(config.checkpoint, dir=directory)
    return build_checkpoint_manager(
        dataclasses.replace(config, checkpoint=checkpoint), runtime, model, optimizer, None
    )


def _save_on_two_then_four(rank: int, world: int, port: int, root: str) -> None:
    """Train one step on 2 ranks and save it; load it on 4 ranks and save it again as it is,
    with one element of the embedding or of its first moment changed, and as step 2."""
    if rank < 2:
        with gloo_group(rank, 2, port, name="two"):
            config, runtime, model, optimizer, scheduler, loader = _build(rank, 2, root, seed=0)
            next(iter(loader))
            ids = torch.randint(0, MODEL.vocab_size, (2, 8))
            model(ids).float().mean().backward()
            optimizer.step()
            scheduler.step()
            manager = _manager(config, runtime, model, optimizer, f"{root}/a")
            extra = checkpoint_extra(config, 1, PhaseState())
            manager.save(1, tokens_seen=64, scheduler=scheduler, dataloader=loader, extra=extra)
            manager.wait()
    with gloo_group(rank, 4, port, name="four"):
        config, runtime, model, optimizer, scheduler, loader = _build(rank, 4, root, seed=1)
        loading = _manager(config, runtime, model, optimizer, f"{root}/a")
        step, tokens_seen, _ = loading.load(
            path=f"{root}/a/step_1", scheduler=scheduler, exact_resume=True
        )
        loading.apply_dataloader_state(loader)
        weight = dict(model.named_parameters())[EMBEDDING]
        moment = optimizer.state[weight]["exp_avg"]
        for name in SAVES:
            changed = {"model": weight, "moment": moment}.get(name)
            kept = None
            if changed is not None and rank == 0:
                with torch.no_grad():
                    local = changed.to_local()
                    kept = local[0, 0].clone()
                    local[0, 0] = kept + 1.0
            saved_step = 2 if name == "stepped" else step
            manager = _manager(config, runtime, model, optimizer, f"{root}/{name}")
            extra = checkpoint_extra(config, saved_step, PhaseState())
            manager.save(
                saved_step,
                tokens_seen=tokens_seen,
                scheduler=scheduler,
                dataloader=loader,
                extra=extra,
            )
            manager.wait()
            if changed is not None and kept is not None:
                with torch.no_grad():
                    changed.to_local()[0, 0] = kept


class TestAcrossRanks:
    @pytest.mark.timeout(240)
    def test_one_state_saved_on_two_and_four_ranks_compares_equal_and_a_change_is_reported(
        self, tmp_path
    ):
        spawn(_save_on_two_then_four, 4, str(tmp_path))
        saved = tmp_path / "a" / "step_1"
        same = compare_checkpoints(saved, tmp_path / "same" / "step_1")
        assert same.match, same.report()
        assert same.compared["model"] == 12
        assert same.compared["optimizer"] > 12
        differ = {entry["key"] for entry in same.not_compared if entry["differs"]}
        assert {"train_state.dataloader.sampler.num_replicas", "train_state.per_rank"} <= differ
        assert "metadata.global_batch.dp_size" in differ
        assert _run(str(saved), str(tmp_path / "same" / "step_1"))[0] == 0

        model = compare_checkpoints(saved, tmp_path / "model" / "step_1")
        assert _keys(model) == [f"model.{EMBEDDING}"]
        assert model.differences[0]["differing"] == 1
        assert model.differences[0]["max_abs_diff"] == pytest.approx(1.0, abs=1e-5)
        moment = compare_checkpoints(saved, tmp_path / "moment" / "step_1")
        assert _keys(moment) == [f"optimizer.state.{EMBEDDING}.exp_avg"]
        stepped = compare_checkpoints(saved, tmp_path / "stepped" / "step_2")
        assert _keys(stepped) == ["train_state.step", "metadata.step"]
        for name, step in (("model", 1), ("moment", 1), ("stepped", 2)):
            assert _run(str(saved), str(tmp_path / name / f"step_{step}"))[0] == 1
