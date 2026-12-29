"""``data.batch_record``: rank 0's record of the data positions each training step consumed.

The setting and its refusals, and a record that opens but whose first line, or the agreement
after it, fails, which closes the file and fails the run; a real run's record, one line per
step, whose positions are
contiguous, advance by the global batch and name the samples each step trained on; no file
with the setting off; an auto-resume and a warm start, which append their line and continue
the positions; a 2-rank and a 4-rank run of one global batch, and a resume from 2 ranks onto
4, on gloo; a step skipped for a NaN loss, the attempt that reaches the NaN limit, before a
rollback and before a stop, and a rollback; a mixture's weights, recorded where
a data phase changes them and restored by a resume, which with the positions name the samples
each step trained on, also those of a step that runs past an epoch's end just after a phase
reweights the mixture, whose line gives the weights that epoch ended with, and whose records
differ, between runs whose phases differ, first where the differing weights draw; and the
loader's epoch end, the manager's loaded checkpoint, a line a kill cut short, a write that
fails, a record that has ended, a loader swapped for one that keeps no position, a pass that
ends inside its epoch, and a video run's sources.
"""

from __future__ import annotations

import dataclasses
import errno
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.data import DataLoader, TensorDataset

import kempnerforge.training.batch_record as batch_record
import kempnerforge.training.entry as entry
from kempnerforge.checkpoint.manager import CheckpointManager
from kempnerforge.config.adapter import AdapterConfig
from kempnerforge.config.checkpoint import CheckpointConfig
from kempnerforge.config.data import DataConfig, DatasetSource, TrainingPhase
from kempnerforge.config.job import JobConfig
from kempnerforge.config.loader import load_config
from kempnerforge.config.model import ModelConfig
from kempnerforge.config.training import TrainConfig
from kempnerforge.config.video import VideoConfig
from kempnerforge.config.vision import VisionEncoderConfig
from kempnerforge.config.vlm import VLMConfig
from kempnerforge.data.dataloader import StatefulDataLoader
from kempnerforge.data.sampler import GLOBAL_ORDER, DistributedSampler, MixtureSampler
from kempnerforge.training.batch_record import BATCH_RECORD_FILE, BatchRecord, read_batch_record
from kempnerforge.training.data_pipeline import DataPipeline
from kempnerforge.training.loop import run_training_loop, text_step
from kempnerforge.training.runtime import RuntimeContext, resolve_global_batch
from tests.gloo_ranks import gloo_group, spawn
from tests.unit.test_train_entry import FakeShutdownHandler, make_config, make_session

MODEL = ModelConfig(dim=16, n_layers=1, n_heads=2, vocab_size=256, max_seq_len=16)
SEQ = 8
FIRST_TOKEN_INVERSE = pow(SEQ + 1, -1, MODEL.vocab_size)
BUILD_MODEL = entry.build_model
STREAMING_REFUSAL = (
    r"data.batch_record = True records the position each step reaches in the epoch's sample "
    r"order, but data.hf_streaming = True streams the data"
)


def _shards(root: Path, samples: int, first: int = 0) -> Path:
    """A token shard of ``samples`` samples of ``SEQ + 1`` tokens that count up through the
    vocabulary, so each of the first 256 samples starts with a token of its own, which names it.
    With ``first``, sample ``i`` starts as sample ``first + i`` of a shard without it does."""
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    tokens = (np.arange(samples * (SEQ + 1)) + first * (SEQ + 1)) % MODEL.vocab_size
    np.save(data / "shard_0.npy", tokens.astype(np.uint16))
    return data


def _config(data: Path, ckpt: Path, max_steps: int, **settings: Any) -> JobConfig:
    """A tiny run on ``data``, saving every 2 steps into ``ckpt``, with the record on."""
    record = settings.pop("batch_record", True)
    checkpoint = {"dir": str(ckpt), "interval": 2}
    checkpoint.update(settings.pop("checkpoint", {}))
    train = {
        "batch_size": 2,
        "seq_len": SEQ,
        "max_steps": max_steps,
        "compile_model": False,
        "compute_precision": "fp32",
        **settings,
    }
    return JobConfig(
        model=MODEL,
        train=TrainConfig(**train),
        data=DataConfig(
            dataset_path=str(data), num_workers=0, pin_memory=False, batch_record=record
        ),
        checkpoint=CheckpointConfig(**checkpoint),
    )


def _train(monkeypatch, config: JobConfig, step_fn=None) -> list[int]:
    """``run_training`` in this one CPU process; return the sample index of every row each
    forward pass ran on, in order, read off the row's first token."""
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(entry, "ShutdownHandler", lambda **_kw: FakeShutdownHandler())
    rows: list[int] = []

    def counted(*args: Any, **kwargs: Any):
        model, pipeline = BUILD_MODEL(*args, **kwargs)
        model.register_forward_pre_hook(
            lambda _module, inputs: rows.extend(
                token * FIRST_TOKEN_INVERSE % MODEL.vocab_size for token in inputs[0][:, 0].tolist()
            )
        )
        return model, pipeline

    monkeypatch.setattr(entry, "build_model", counted)
    entry.run_training(config, step_fn=step_fn)
    return rows


def _order(samples: int, seed: int, epoch: int) -> list[int]:
    """The epoch's global sample order, which record positions index: a one-replica sampler's."""
    sampler = DistributedSampler(range(samples), num_replicas=1, rank=0, seed=seed)
    sampler.set_epoch(epoch)
    return list(sampler)


def _named(line: dict, samples: int, seed: int) -> list[int]:
    """The dataset indices a step line's positions name, in order, across any epoch it ends."""
    epoch, start = line["before"]["epoch"], line["before"]["position"]
    named: list[int] = []
    for end in line.get("epoch_ends", []):
        named += _order(samples, seed, epoch)[start:end]
        epoch, start = epoch + 1, 0
    return named + _order(samples, seed, epoch)[start : line["after"]["position"]]


def _steps(lines: list[dict]) -> list[dict]:
    return [line for line in lines if line["event"] == "step"]


def _saved_position(step_dir: Path) -> dict[str, int]:
    state = torch.load(step_dir / "train_state.pt", weights_only=False)["dataloader"]
    return {"epoch": state["epoch"], "position": state["global_position"]}


class TestTheSetting:
    def test_it_is_off_by_default(self):
        assert DataConfig().batch_record is False

    def test_the_loader_reads_it_from_the_toml_and_the_command_line(self, tmp_path):
        toml = tmp_path / "run.toml"
        toml.write_text("[data]\nbatch_record = true\n")
        assert load_config(toml, cli_args=[]).data.batch_record is True
        assert load_config(toml, cli_args=["--data.batch_record=false"]).data.batch_record is False

    def test_a_streamed_dataset_is_refused_when_built_and_by_validate(self):
        """A stream's position is each rank's count of batches in its own part of the stream,
        which names no sample."""
        with pytest.raises(ValueError, match=STREAMING_REFUSAL):
            DataConfig(hf_dataset_name="wikitext", hf_streaming=True, batch_record=True)
        config = JobConfig(data=DataConfig(hf_dataset_name="wikitext", hf_streaming=True))
        config.data.batch_record = True
        with pytest.raises(ValueError, match=STREAMING_REFUSAL):
            config.validate()


class TestARunRecordsEachStep:
    def test_one_line_per_step_whose_positions_advance_by_the_global_batch(
        self, tmp_path, monkeypatch
    ):
        """6 sequences a step (3 micro-steps of 2) over 20 samples: four steps, the fourth
        across the end of the epoch, each starting where the last ended; each checkpoint saves
        the position its step's line ends at."""
        data, ckpt = _shards(tmp_path, 20), tmp_path / "ckpt"
        _train(monkeypatch, _config(data, ckpt, max_steps=4, grad_accum_steps=3))
        lines = read_batch_record(ckpt / BATCH_RECORD_FILE)
        start, steps = lines[0], lines[1:]
        assert start == {
            "event": "start",
            "step": 0,
            "tokens_seen": 0,
            "position": {"epoch": 0, "position": 0},
            "data": {
                "sources": {"data.dataset_path": str(data)},
                "dataset": "MemoryMappedDataset",
                "samples": 20,
                "sampler": "DistributedSampler",
                "seed": 42,
                "seq_len": SEQ,
            },
            "global_batch": 6,
            "layout": {"dp_size": 1, "batch_size": 2, "grad_accum_steps": 3},
        }
        assert [line["event"] for line in steps] == ["step"] * 4
        assert [line["step"] for line in steps] == [1, 2, 3, 4]
        assert [line["tokens_seen"] for line in steps] == [48, 96, 144, 192]
        previous = start["position"]
        for line in steps:
            assert line["before"] == previous
            previous = line["after"]
        positions = [(line["before"]["position"], line["after"]["position"]) for line in steps]
        assert positions == [(0, 6), (6, 12), (12, 18), (18, 4)]
        assert [line.get("epoch_ends") for line in steps] == [None, None, None, [20]]
        assert steps[3]["after"]["epoch"] == 1
        assert _saved_position(ckpt / "step_2") == steps[1]["after"]
        assert _saved_position(ckpt / "step_4") == steps[3]["after"]

    def test_the_positions_name_the_samples_each_step_trained_on(self, tmp_path, monkeypatch):
        """The rows each step's forward passes ran are the samples its positions name in the
        epoch's global order, across the end of the epoch too, as a reader recovers them."""
        data, ckpt = _shards(tmp_path, 20), tmp_path / "ckpt"
        rows = _train(monkeypatch, _config(data, ckpt, max_steps=4, grad_accum_steps=3))
        lines = read_batch_record(ckpt / BATCH_RECORD_FILE)
        seed, samples = lines[0]["data"]["seed"], lines[0]["data"]["samples"]
        named = [index for line in _steps(lines) for index in _named(line, samples, seed)]
        assert len(rows) == 4 * 6
        assert rows == named

    def test_with_the_setting_off_no_file_is_written(self, tmp_path, monkeypatch):
        data, ckpt = _shards(tmp_path, 20), tmp_path / "ckpt"
        _train(monkeypatch, _config(data, ckpt, max_steps=2, batch_record=False))
        assert (ckpt / "step_2").is_dir()
        assert not (ckpt / BATCH_RECORD_FILE).exists()


class TestAResumeAppendsItsLine:
    def test_an_auto_resume_appends_its_line_and_continues_with_no_gap_or_repeat(
        self, tmp_path, monkeypatch
    ):
        data, ckpt = _shards(tmp_path, 40), tmp_path / "ckpt"
        _train(monkeypatch, _config(data, ckpt, max_steps=2, grad_accum_steps=3))
        rows = _train(monkeypatch, _config(data, ckpt, max_steps=4, grad_accum_steps=3))
        lines = read_batch_record(ckpt / BATCH_RECORD_FILE)
        assert [line["event"] for line in lines] == [
            "start",
            "step",
            "step",
            "resume",
            "step",
            "step",
        ]
        resume = lines[3]
        assert resume["exact"] is True
        assert resume["checkpoint"] == str((ckpt / "step_2").resolve())
        assert (resume["step"], resume["tokens_seen"]) == (2, 96)
        assert resume["position"] == lines[2]["after"] == {"epoch": 0, "position": 12}
        assert lines[4]["before"] == resume["position"]
        assert lines[4]["after"] == lines[5]["before"]
        covered = [p for line in _steps(lines) for p in range(*_span(line))]
        assert covered == list(range(24))
        seed = lines[0]["data"]["seed"]
        assert rows == [i for line in lines[4:] for i in _named(line, 40, seed)]

    def test_a_warm_start_marks_its_line_as_not_exact(self, tmp_path, monkeypatch):
        """A run started from another run's checkpoint with checkpoint.load_path opens its own
        record with a resume line that is not exact, at the step and position it loaded."""
        data = _shards(tmp_path, 40)
        _train(monkeypatch, _config(data, tmp_path / "first", max_steps=2, grad_accum_steps=3))
        source = tmp_path / "first" / "step_2"
        warm = _config(
            data,
            tmp_path / "second",
            max_steps=3,
            grad_accum_steps=3,
            checkpoint={"load_path": str(source)},
        )
        _train(monkeypatch, warm)
        lines = read_batch_record(tmp_path / "second" / BATCH_RECORD_FILE)
        assert [line["event"] for line in lines] == ["resume", "step"]
        assert lines[0]["exact"] is False
        assert lines[0]["checkpoint"] == str(source.resolve())
        assert (lines[0]["step"], lines[0]["position"]) == (2, {"epoch": 0, "position": 12})
        assert lines[1]["before"] == lines[0]["position"]
        assert lines[1]["after"] == {"epoch": 0, "position": 18}

    def test_a_start_from_resume_path_marks_its_line_exact(self, tmp_path, monkeypatch):
        """A new run started from another run's checkpoint with checkpoint.resume_path opens its
        own record with an exact resume line, though that load sets no resumed_step, and goes on
        from the position the source saved."""
        data = _shards(tmp_path, 40)
        _train(monkeypatch, _config(data, tmp_path / "first", max_steps=2, grad_accum_steps=3))
        source = tmp_path / "first" / "step_2"
        branch = _config(
            data,
            tmp_path / "second",
            max_steps=3,
            grad_accum_steps=3,
            checkpoint={"resume_path": str(source)},
        )
        _train(monkeypatch, branch)
        lines = read_batch_record(tmp_path / "second" / BATCH_RECORD_FILE)
        assert [line["event"] for line in lines] == ["resume", "step"]
        assert lines[0]["exact"] is True
        assert lines[0]["checkpoint"] == str(source.resolve())
        assert (lines[0]["step"], lines[0]["position"]) == (2, {"epoch": 0, "position": 12})
        assert lines[1]["before"] == lines[0]["position"]
        assert lines[1]["after"] == {"epoch": 0, "position": 18}


B_FIRST = 100
"""Rows of source ``b`` of a mixture name samples from ``B_FIRST`` on, those of ``a`` below 40."""


def _mixture_config(
    root: Path, ckpt: Path, max_steps: int, phases: list[tuple[int, dict[str, float]]]
) -> JobConfig:
    """A run on a mixture of two sources of 40 samples, ``a`` and ``b``, weighted 1 each and then
    as each ``(start_step, weights)`` phase says, in batches of 2, saving every 2 steps."""
    sources = [
        DatasetSource(path=str(_shards(root / "a", 40)), weight=1.0, name="a"),
        DatasetSource(path=str(_shards(root / "b", 40, first=B_FIRST)), weight=1.0, name="b"),
    ]
    data = DataConfig(
        datasets=sources,
        phases=[TrainingPhase(start_step=step, dataset_weights=w) for step, w in phases],
        num_workers=0,
        pin_memory=False,
        batch_record=True,
    )
    train = TrainConfig(
        batch_size=2,
        seq_len=SEQ,
        max_steps=max_steps,
        compile_model=False,
        compute_precision="fp32",
    )
    return JobConfig(
        model=MODEL,
        train=train,
        data=data,
        checkpoint=CheckpointConfig(dir=str(ckpt), interval=2),
    )


def _mixture_samples(start: dict, epoch_weights: list, epoch: int = 0) -> list[int]:
    """The samples, by the row names ``_train`` reads, of the mixture's global order in ``epoch``
    that ``epoch_weights`` give, as a reader rebuilds it from the record: a one-replica sampler
    over the recorded sources, with the record loaded."""
    sampler = MixtureSampler(
        cumulative_sizes=[0, 40, 80],
        weights=[1.0, 1.0],
        num_replicas=1,
        rank=0,
        seed=start["data"]["seed"],
    )
    sampler.load_state_dict({"epoch": epoch, "order": GLOBAL_ORDER, "epoch_weights": epoch_weights})
    order = sampler._epoch_order().tolist()
    return [index if index < 40 else B_FIRST + index - 40 for index in order]


def _replayed(lines: list[dict]) -> list[int]:
    """The rows a mixture run's record names, step by step, as the docs say to replay it: each
    epoch's order from the weights the record gives for it, a finished epoch's from the line
    that ran past its end (``ended_epoch_weights``), the last epoch's from its line's
    ``epoch_weights`` or else the last ones written for that epoch."""
    start = lines[0]
    latest: dict[int, list] = {}
    if "epoch_weights" in start["data"]:
        latest[start["position"]["epoch"]] = start["data"]["epoch_weights"]
    rows: list[int] = []
    for line in _steps(lines):
        epoch, first = line["before"]["epoch"], line["before"]["position"]
        ended = line.get("ended_epoch_weights", [])
        for end, weights in zip(line.get("epoch_ends", []), ended, strict=True):
            rows += _mixture_samples(start, weights, epoch)[first:end]
            epoch, first = epoch + 1, 0
        if "epoch_weights" in line:
            latest[line["after"]["epoch"]] = line["epoch_weights"]
        rows += _mixture_samples(start, latest[epoch], epoch)[first : line["after"]["position"]]
    return rows


A_ONLY, B_ONLY = {"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 1.0}


class TestAMixturesWeights:
    def test_the_weights_are_recorded_where_a_phase_changes_them_and_name_the_samples(
        self, tmp_path, monkeypatch
    ):
        """A phase at step 0 draws source a alone, and one at step 2 source b alone. The first
        line gives the weights the first pass draws with, step 1 the epoch's record from
        position 0, and step 3 the record with b's weights from position 4, where step 2 left
        the data. The order those weights give, read at each step's positions, is the rows the
        steps trained on: a's samples, then b's."""
        ckpt = tmp_path / "ckpt"
        config = _mixture_config(tmp_path, ckpt, 4, [(0, A_ONLY), (2, B_ONLY)])
        rows = _train(monkeypatch, config)
        lines = read_batch_record(ckpt / BATCH_RECORD_FILE)
        start, steps = lines[0], _steps(lines)
        assert start["data"]["sampler"] == "MixtureSampler"
        assert start["data"]["weights"] == [1.0, 0.0]
        assert "epoch_weights" not in start["data"]
        assert [line.get("epoch_weights") for line in steps] == [
            [[0, [1.0, 0.0]]],
            None,
            [[0, [1.0, 0.0]], [4, [0.0, 1.0]]],
            None,
        ]
        order = _mixture_samples(start, steps[2]["epoch_weights"])
        assert rows == [i for line in steps for i in order[slice(*_span(line))]]
        assert all(i < 40 for i in rows[:4]) and all(i >= B_FIRST for i in rows[4:])

    def test_a_resume_records_the_weights_it_restored_and_goes_on_as_the_uninterrupted_run(
        self, tmp_path, monkeypatch
    ):
        """Resumed at step 2, where the phase of b starts: the resume line gives the epoch's
        record the checkpoint restored, a's weights from position 0, and b's weights for the
        next pass, and the steps after it record and train what the uninterrupted run's do."""
        phases = [(0, A_ONLY), (2, B_ONLY)]
        whole = tmp_path / "whole"
        rows = _train(monkeypatch, _mixture_config(tmp_path, whole, 4, phases))
        ckpt = tmp_path / "ckpt"
        _train(monkeypatch, _mixture_config(tmp_path, ckpt, 2, phases))
        resumed_rows = _train(monkeypatch, _mixture_config(tmp_path, ckpt, 4, phases))
        lines = read_batch_record(ckpt / BATCH_RECORD_FILE)
        assert [line["event"] for line in lines] == [
            "start",
            "step",
            "step",
            "resume",
            "step",
            "step",
        ]
        resume = lines[3]
        assert resume["exact"] is True
        assert resume["data"]["weights"] == [0.0, 1.0]
        assert resume["data"]["epoch_weights"] == [[0, [1.0, 0.0]]]
        uninterrupted = _steps(read_batch_record(whole / BATCH_RECORD_FILE))
        assert lines[4:] == uninterrupted[2:]
        assert resumed_rows == rows[4:]

    def test_a_step_into_the_next_epoch_records_the_weights_the_epoch_ended_with(
        self, tmp_path, monkeypatch
    ):
        """80 samples in batches of 2, 3 a step, a alone until a phase of b alone at step 13:
        the next step takes epoch 0's last 2 samples, which b's weights draw from position 78,
        and then 4 of epoch 1. Its line gives the record epoch 0 ended with, a's weights from
        position 0 and b's from 78, beside epoch 1's, and the replay the docs describe names
        the rows every step trained on, those of the step across the epoch's end included."""
        ckpt = tmp_path / "ckpt"
        config = _mixture_config(tmp_path, ckpt, 15, [(0, A_ONLY), (13, B_ONLY)])
        config = dataclasses.replace(
            config, train=dataclasses.replace(config.train, grad_accum_steps=3)
        )
        rows = _train(monkeypatch, config)
        lines = read_batch_record(ckpt / BATCH_RECORD_FILE)
        crossing = _steps(lines)[13]
        assert (crossing["step"], crossing["before"], crossing["after"]) == (
            14,
            {"epoch": 0, "position": 78},
            {"epoch": 1, "position": 4},
        )
        assert crossing["epoch_ends"] == [80]
        assert crossing["ended_epoch_weights"] == [[[0, [1.0, 0.0]], [78, [0.0, 1.0]]]]
        assert crossing["epoch_weights"] == [[0, [0.0, 1.0]]]
        assert all(i < 40 for i in rows[:78]) and all(i >= B_FIRST for i in rows[78:])
        assert rows == _replayed(lines)
        ended = [len(line.get("ended_epoch_weights", [])) for line in _steps(lines)]
        assert ended == [0] * 13 + [1, 0]

    def test_runs_whose_phases_differ_later_record_alike_until_those_weights_draw(
        self, tmp_path, monkeypatch
    ):
        """Two runs alike but for a phase at step 2, in one of them, that draws b alone train on
        the same rows and record the same lines until the step after it, whose line gives b's
        weights from position 4, where the other run's gives none; from there they train on
        other rows."""
        lines, rows = {}, {}
        for name, phases in (("plain", [(0, A_ONLY)]), ("later", [(0, A_ONLY), (2, B_ONLY)])):
            ckpt = tmp_path / name
            rows[name] = _train(monkeypatch, _mixture_config(tmp_path, ckpt, 4, phases))
            lines[name] = read_batch_record(ckpt / BATCH_RECORD_FILE)
        assert lines["plain"][:3] == lines["later"][:3]
        assert "epoch_weights" not in lines["plain"][3]
        assert lines["later"][3]["epoch_weights"] == [[0, [1.0, 0.0]], [4, [0.0, 1.0]]]
        assert rows["plain"][:4] == rows["later"][:4]
        assert all(i < 40 for i in rows["plain"][4:])
        assert all(i >= B_FIRST for i in rows["later"][4:])

    def test_mixtures_whose_phases_draw_other_sources_record_other_weights(
        self, tmp_path, monkeypatch
    ):
        """Two runs alike but for a phase at step 0 that draws a alone in one and b alone in the
        other train on other samples, and their records say so from the first line."""
        lines = {}
        for name, weights in (("a", A_ONLY), ("b", B_ONLY)):
            ckpt = tmp_path / name
            _train(monkeypatch, _mixture_config(tmp_path, ckpt, 1, [(0, weights)]))
            lines[name] = read_batch_record(ckpt / BATCH_RECORD_FILE)
        assert lines["a"][0]["data"]["weights"] == [1.0, 0.0]
        assert lines["b"][0]["data"]["weights"] == [0.0, 1.0]
        assert lines["a"][1]["epoch_weights"] == [[0, [1.0, 0.0]]]
        assert lines["b"][1]["epoch_weights"] == [[0, [0.0, 1.0]]]


def _span(line: dict) -> tuple[int, int]:
    """A step line's positions in its epoch, for a step that stays in one."""
    assert line["before"]["epoch"] == line["after"]["epoch"]
    return line["before"]["position"], line["after"]["position"]


GLOO_PHASES = (
    ("two", 2, "a", 2),
    ("four", 4, "b", 4),
    ("grown", 4, "a", 4),
)
"""Each phase's group name, data-parallel size, checkpoint directory and max_steps."""


def _run_training_on_gloo(config: JobConfig) -> None:
    """``run_training`` on this gloo group's ranks, a CPU mesh of ``dp_shard`` over all."""
    world, rank = dist.get_world_size(), dist.get_rank()

    def setup(job: JobConfig) -> RuntimeContext:
        job.validate(world)
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp_shard",))
        resolve_global_batch(job, mesh)
        return RuntimeContext(rank, rank, world, torch.device("cpu"), mesh)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(entry, "setup_distributed", setup)
        patch.setattr(entry, "ShutdownHandler", lambda **_kw: FakeShutdownHandler())
        patch.setattr(entry, "destroy_distributed", lambda: None)
        entry.run_training(config)


def _train_on_two_and_four(rank: int, world: int, port: int, root: str) -> None:
    """8 sequences a step on 2 ranks into ``a`` and on 4 ranks into ``b``, then ``a`` resumed
    on 4 ranks, each phase in a group of its own."""
    data = Path(root) / "data"
    for name, dp, directory, max_steps in GLOO_PHASES:
        if rank >= dp:
            continue
        with gloo_group(rank, dp, port, name=name):
            config = _config(
                data,
                Path(root) / directory,
                max_steps=max_steps,
                global_batch_size=8,
                checkpoint={"ignore_rank_state_mismatch": True},
            )
            _run_training_on_gloo(config)


class TestAcrossDataParallelSizes:
    @pytest.mark.timeout(300)
    def test_two_and_four_ranks_record_the_same_positions_and_a_resume_onto_four_continues(
        self, tmp_path
    ):
        """One global batch of 8 sequences: the 2-rank run takes 2 micro-steps and the 4-rank
        run 1, and every step's line holds the same positions and token count; the 2-rank run,
        resumed on 4 ranks with checkpoint.ignore_rank_state_mismatch, appends an exact resume
        line and goes on from where it stopped. Rank 0 alone writes each record."""
        _shards(tmp_path, 40)
        spawn(_train_on_two_and_four, 4, str(tmp_path))
        grown = read_batch_record(tmp_path / "a" / BATCH_RECORD_FILE)
        four = read_batch_record(tmp_path / "b" / BATCH_RECORD_FILE)
        assert [line["event"] for line in grown] == [
            "start",
            "step",
            "step",
            "resume",
            "step",
            "step",
        ]
        assert [line["event"] for line in four] == ["start", "step", "step", "step", "step"]
        assert grown[0]["layout"] == {"dp_size": 2, "batch_size": 2, "grad_accum_steps": 2}
        assert four[0]["layout"] == {"dp_size": 4, "batch_size": 2, "grad_accum_steps": 1}
        assert grown[3]["layout"] == four[0]["layout"]
        assert grown[0]["global_batch"] == grown[3]["global_batch"] == four[0]["global_batch"] == 8
        assert _steps(grown) == _steps(four)
        assert [_span(line) for line in _steps(four)] == [(0, 8), (8, 16), (16, 24), (24, 32)]
        assert [line["tokens_seen"] for line in _steps(four)] == [64, 128, 192, 256]
        resume = grown[3]
        assert resume["exact"] is True
        assert (resume["step"], resume["position"]) == (2, grown[2]["after"])
        assert grown[4]["before"] == resume["position"]


class _OneRankManager:
    """What ``open_batch_record`` reads of the checkpoint manager, on one rank of a fresh start.

    The agreement keeps each error it is handed in ``agreed`` and raises ``failure``, as one
    that timed out does, or else the error it was handed, as one rank's agreement does.
    """

    loaded_checkpoint = None
    resumed_step = None
    resumed_from = None

    def __init__(self, failure: BaseException | None = None) -> None:
        self.failure = failure
        self.agreed: list[BaseException | None] = []

    def agree(self, error: BaseException | None, what: str = "Checkpoint save") -> None:
        self.agreed.append(error)
        if self.failure is not None:
            raise self.failure
        if error is not None:
            raise error


def _closed_records(monkeypatch) -> list[BatchRecord]:
    """The records that ``BatchRecord.close`` closes from now on, in order."""
    closed: list[BatchRecord] = []
    close = BatchRecord.close

    def recorded(self: BatchRecord) -> None:
        close(self)
        closed.append(self)

    monkeypatch.setattr(BatchRecord, "close", recorded)
    return closed


class TestRefusals:
    def test_a_run_without_a_loader_is_refused_before_its_first_step(self):
        config = make_config()
        config.data.batch_record = True
        session = make_session(config)
        expected = r"but this run has no data loader, so it trains on random tokens"
        with pytest.raises(ValueError, match=expected):
            run_training_loop(session)
        assert session.checkpointer.saves == []

    def test_a_loader_that_keeps_no_position_in_the_global_order_is_refused(self):
        config = make_config()
        config.data.batch_record = True
        loader = DataLoader(TensorDataset(torch.zeros(8, 4, dtype=torch.long)), batch_size=2)
        session = make_session(config, data=DataPipeline(dataloader=loader))
        with pytest.raises(ValueError, match=r"but this run has a DataLoader\. Set"):
            run_training_loop(session)

    def test_a_record_rank_zero_cannot_open_fails_the_run_before_its_first_step(self, tmp_path):
        config = make_config()
        config.data.batch_record = True
        (tmp_path / "file").write_text("")
        config.checkpoint.dir = str(tmp_path / "file" / "ckpt")
        session = make_session(config, data=DataPipeline(dataloader=_loader(8)))
        session.checkpointer.loaded_checkpoint = None
        with pytest.raises(OSError):
            run_training_loop(session)
        assert session.checkpointer.saves == []

    @pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs Linux's /dev/full")
    def test_a_first_line_rank_zero_cannot_write_closes_the_file_and_fails_the_run(
        self, tmp_path, monkeypatch
    ):
        """The record opens on /dev/full, where its first line fails with ENOSPC, as on a full
        disk: rank 0 closes the file and hands the error to the agreement, which raises it."""
        config = make_config()
        config.data.batch_record = True
        config.checkpoint.dir = str(tmp_path / "ckpt")
        (tmp_path / "ckpt").mkdir()
        (tmp_path / "ckpt" / BATCH_RECORD_FILE).symlink_to("/dev/full")
        closed = _closed_records(monkeypatch)
        manager = _OneRankManager()
        pipeline = DataPipeline(dataloader=_loader(8))
        with pytest.raises(OSError) as raised:
            batch_record.open_batch_record(config, pipeline, manager, rank=0, step=0, tokens_seen=0)
        assert raised.value.errno == errno.ENOSPC
        assert manager.agreed == [raised.value]
        assert [record.closed for record in closed] == [True]

    def test_an_agreement_that_fails_after_rank_zero_opened_the_record_closes_it(
        self, tmp_path, monkeypatch
    ):
        """Rank 0 opened the record and wrote its first line, and the agreement that every rank
        got that far raises, as one that timed out does: rank 0 closes the file and raises."""
        config = make_config()
        config.data.batch_record = True
        config.checkpoint.dir = str(tmp_path / "ckpt")
        closed = _closed_records(monkeypatch)
        manager = _OneRankManager(RuntimeError("Timed out waiting 5000ms for recv operation"))
        pipeline = DataPipeline(dataloader=_loader(8))
        with pytest.raises(RuntimeError, match="Timed out waiting 5000ms"):
            batch_record.open_batch_record(config, pipeline, manager, rank=0, step=0, tokens_seen=0)
        assert manager.agreed == [None]
        assert [record.closed for record in closed] == [True]
        lines = read_batch_record(tmp_path / "ckpt" / BATCH_RECORD_FILE)
        assert [line["event"] for line in lines] == ["start"]


def _nan_on_first_visit(steps: set[int]):
    """``text_step``, with a NaN loss on the first visit of the iterations that start at
    ``steps``."""
    visits: dict[int, int] = {}

    def step_fn(session, step):
        visits[step] = visits.get(step, 0) + 1
        result = text_step(session, step)
        if step in steps and visits[step] == 1:
            return dataclasses.replace(result, loss=float("nan"))
        return result

    return step_fn


class TestNanStepsAndRollbacks:
    def test_a_skipped_step_is_marked_and_a_rollback_goes_on_from_the_checkpoint(
        self, tmp_path, monkeypatch
    ):
        """NaN on the first visit of the iterations at steps 2 and 3: step 3 is skipped and
        recorded, and the attempt at step 3, the second NaN in a row, is recorded as a
        nan_attempt with the batches it took before the rollback to step 2, whose position the
        next step starts from, and the run goes on to step 5. Every row a forward pass ran on is
        named by a step or attempt line, in order."""
        data, ckpt = _shards(tmp_path, 60), tmp_path / "ckpt"
        config = _config(
            data,
            ckpt,
            max_steps=5,
            grad_accum_steps=3,
            nan_max_consecutive=2,
            nan_max_rollbacks=1,
        )
        rows = _train(monkeypatch, config, step_fn=_nan_on_first_visit({2, 3}))
        lines = read_batch_record(ckpt / BATCH_RECORD_FILE)
        events = [
            (line["event"], line.get("step", line.get("at_step")), line.get("nan_skipped"))
            for line in lines
        ]
        assert events == [
            ("start", 0, None),
            ("step", 1, None),
            ("step", 2, None),
            ("step", 3, True),
            ("nan_attempt", 3, None),
            ("rollback", 2, None),
            ("step", 3, None),
            ("step", 4, None),
            ("step", 5, None),
        ]
        skipped, attempt, rollback, redone = lines[3], lines[4], lines[5], lines[6]
        assert skipped["before"] == lines[2]["after"]
        assert skipped["tokens_seen"] == lines[2]["tokens_seen"] == 96
        assert attempt == {
            "event": "nan_attempt",
            "at_step": 3,
            "tokens_seen": 96,
            "before": {"epoch": 0, "position": 18},
            "after": {"epoch": 0, "position": 24},
        }
        assert attempt["before"] == skipped["after"]
        assert rollback["at_step"] == 3
        assert rollback["checkpoint"] == str((ckpt / "step_2").resolve())
        assert rollback["position"] == lines[2]["after"] == {"epoch": 0, "position": 12}
        assert redone["before"] == rollback["position"]
        assert [_span(line) for line in lines[6:]] == [(12, 18), (18, 24), (24, 30)]
        took = [line for line in lines if line["event"] in ("step", "nan_attempt")]
        assert rows == [i for line in took for i in _named(line, 60, lines[0]["data"]["seed"])]

    @pytest.mark.parametrize("rollbacks", [0, 1], ids=["no_rollback", "nothing_to_roll_back_to"])
    def test_the_attempt_that_stops_the_run_is_recorded(self, tmp_path, monkeypatch, rollbacks):
        """train.nan_max_consecutive = 1 and a NaN on the first step: the run stops at once,
        with rollbacks off, or with one allowed and no checkpoint to roll back to. The record
        holds the attempt and the batch it took, which a step line would not show, written
        before the stop."""
        data, ckpt = _shards(tmp_path, 60), tmp_path / "ckpt"
        config = _config(
            data, ckpt, max_steps=5, nan_max_consecutive=1, nan_max_rollbacks=rollbacks
        )
        rows = _train(monkeypatch, config, step_fn=_nan_on_first_visit({0}))
        lines = read_batch_record(ckpt / BATCH_RECORD_FILE)
        assert [line["event"] for line in lines] == ["start", "nan_attempt"]
        assert lines[1] == {
            "event": "nan_attempt",
            "at_step": 0,
            "tokens_seen": 0,
            "before": {"epoch": 0, "position": 0},
            "after": {"epoch": 0, "position": 2},
        }
        assert rows == _named(lines[1], 60, lines[0]["data"]["seed"])
        assert len(rows) == 2


def _loader(samples: int, *, replicas: int = 1, batch_size: int = 2) -> StatefulDataLoader:
    """A worker-free loader over ``samples`` indices, as rank 0 of ``replicas``."""
    dataset = TensorDataset(torch.arange(samples))
    sampler = DistributedSampler(dataset, num_replicas=replicas, rank=0, seed=0)
    config = DataConfig(num_workers=0, pin_memory=False)
    return StatefulDataLoader(dataset, batch_size=batch_size, sampler=sampler, config=config)


def _mixture_loader() -> StatefulDataLoader:
    """A worker-free loader, in batches of 2, over a mixture of two sources of 8 indices each,
    weighted alike, as rank 0 of 1."""
    sampler = MixtureSampler(
        cumulative_sizes=[0, 8, 16], weights=[1.0, 1.0], num_replicas=1, rank=0, seed=0
    )
    config = DataConfig(num_workers=0, pin_memory=False)
    return StatefulDataLoader(
        TensorDataset(torch.arange(16)), batch_size=2, sampler=sampler, config=config
    )


def _logged(level: int, call) -> list[str]:
    """Run ``call`` and return the messages the batch record logged at ``level`` or above."""
    records: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    capture = _Capture(level=level)
    batch_record.logger.addHandler(capture)
    try:
        call()
    finally:
        batch_record.logger.removeHandler(capture)
    return [record.getMessage() for record in records]


class TestTheRecordsEdges:
    def test_the_loaders_epoch_end_is_where_its_position_stops(self):
        """20 samples in batches of 2 on 1 rank end at 20; on rank 0 of 2 in batches of 3 each
        rank takes 3 batches of its 10 samples, so the epoch ends at 18, from any position."""
        for loader, end in ((_loader(20), 20), (_loader(20, replicas=2, batch_size=3), 18)):
            assert loader.epoch_end(0) == end
            batches = iter(loader)
            for _ in range(len(loader)):
                next(batches)
            assert loader.state_dict()["global_position"] == end
            assert loader.epoch_end(end) == end
        assert _loader(20, replicas=2, batch_size=3).epoch_end(6) == 18

    def test_the_manager_names_the_checkpoint_it_loaded(self, tmp_path):
        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path / "ckpt")), model, optimizer)
        assert manager.loaded_checkpoint is None
        manager.save(1)
        manager.wait()
        manager.load()
        assert manager.loaded_checkpoint == (tmp_path / "ckpt" / "step_1").resolve()
        empty = CheckpointManager(CheckpointConfig(dir=str(tmp_path / "none")), model, optimizer)
        empty.load()
        assert empty.loaded_checkpoint is None

    def test_a_line_a_kill_cut_short_stays_on_its_own_and_is_skipped_when_read(self, tmp_path):
        path = tmp_path / BATCH_RECORD_FILE
        whole = {"event": "step", "step": 1}
        path.write_text(json.dumps(whole) + '\n{"event": "st')
        record = BatchRecord(path, DataPipeline(dataloader=_loader(8)))
        record.open_run(make_config(), 1, 0, None, False)
        record.close()
        read: list[dict] = []
        warnings = _logged(logging.WARNING, lambda: read.extend(read_batch_record(path)))
        assert [line["event"] for line in read] == ["step", "start"]
        assert warnings == [f"Skipping line 2 of {path}, which is not whole JSON"]

    @pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs Linux's /dev/full")
    def test_a_write_that_fails_ends_the_record_and_training_goes_on(self):
        """Writing to /dev/full fails with ENOSPC; the step's line is lost, an error says the
        record ends, and nothing raises, since rank 0 alone writes."""
        record = BatchRecord(Path("/dev/full"), DataPipeline(dataloader=_loader(8)))
        errors = _logged(logging.ERROR, lambda: record.write_step(1, 16))
        assert record.closed
        assert len(errors) == 1
        assert errors[0].startswith("The batch record /dev/full ends here")
        assert "writing the line of step 1 failed" in errors[0]
        record.write_step(2, 32)

    def test_a_record_that_has_ended_writes_no_more_lines(self, tmp_path):
        """No run's first line, step line or rollback line; closing it again does nothing."""
        path = tmp_path / BATCH_RECORD_FILE
        record = BatchRecord(path, DataPipeline(dataloader=_loader(8)))
        record.open_run(make_config(), 0, 0, None, False)
        record.close()
        record.close()
        record.open_run(make_config(), 0, 0, None, False)
        record.write_step(1, 16)
        record.rollback(1, 0, 0, None)
        assert record.closed
        assert [line["event"] for line in read_batch_record(path)] == ["start"]

    def test_a_loader_swapped_for_one_without_a_position_ends_the_record(self, tmp_path):
        """The record cannot read where such a loader is, so it logs why it ends, writes no
        more lines and raises nothing, and training goes on without it."""
        path = tmp_path / BATCH_RECORD_FILE
        pipeline = DataPipeline(dataloader=_loader(8))
        record = BatchRecord(path, pipeline)
        record.open_run(make_config(), 0, 0, None, False)
        pipeline.dataloader = DataLoader(TensorDataset(torch.arange(8)), batch_size=2)
        errors = _logged(logging.ERROR, lambda: record.write_step(1, 16))
        assert record.closed
        assert errors == [
            f"The batch record {path} ends here, and training goes on without it: the training "
            "loader is now a DataLoader, which keeps no position in the epoch's sample order"
        ]
        record.rollback(1, 0, 0, None)
        assert [line["event"] for line in read_batch_record(path)] == ["start"]

    def test_a_pass_that_ends_inside_its_epoch_keeps_no_weights_record_for_it(self, tmp_path):
        """A closed loader's pass ends inside the epoch, so end_epoch keeps nothing for it: the
        step that later runs into the next epoch, whose end the record did not see, gives no
        record for the epoch it finished."""
        path = tmp_path / BATCH_RECORD_FILE
        loader = _mixture_loader()
        record = BatchRecord(path, DataPipeline(dataloader=loader))
        next(iter(loader))
        loader.close()
        record.end_epoch()
        for _ in iter(loader):
            pass
        next(iter(loader))
        record.write_step(1, 20)
        assert read_batch_record(path) == [
            {
                "event": "step",
                "step": 1,
                "tokens_seen": 20,
                "before": {"epoch": 0, "position": 0},
                "after": {"epoch": 1, "position": 2},
                "epoch_ends": [16],
                "ended_epoch_weights": [None],
                "epoch_weights": [[0, [0.5, 0.5]]],
            }
        ]

    def test_a_video_runs_first_line_names_its_video_dataset(self, tmp_path):
        """Among the sources that tell its record from another run's."""
        config = JobConfig(
            model=ModelConfig(max_seq_len=1024),
            train=TrainConfig(seq_len=512),
            vision_encoder=VisionEncoderConfig(type="random", num_tokens=16),
            adapter=AdapterConfig(),
            vlm=VLMConfig.for_arch("joint_decoder", max_text_len=64),
            video=VideoConfig(data_root="/data/clips", dataset_name="webvid-2M", max_samples=100),
        )
        path = tmp_path / BATCH_RECORD_FILE
        record = BatchRecord(path, DataPipeline(dataloader=_loader(8)))
        record.open_run(config, 0, 0, None, False)
        record.close()
        assert read_batch_record(path)[0]["data"]["sources"] == {
            "video.data_root": "/data/clips",
            "video.dataset_type": "webvid",
            "video.dataset_name": "webvid-2M",
            "video.split": "train",
            "video.max_samples": 100,
        }
