"""``train.global_batch_size``: a fixed global batch, its accumulation derived from the mesh.

The division and its refusals; the config's own checks; the resolution on a run's mesh, which
takes the data-parallel size and not the world size, and on which every rank of a gloo group
agrees; and the training loop, which runs the derived number of micro-steps.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

import kempnerforge.training.entry as entry
import kempnerforge.training.runtime as runtime
from kempnerforge.config.checkpoint import CheckpointConfig
from kempnerforge.config.data import DataConfig
from kempnerforge.config.distributed import DistributedConfig
from kempnerforge.config.job import JobConfig
from kempnerforge.config.loader import load_config
from kempnerforge.config.model import ModelConfig
from kempnerforge.config.training import TrainConfig
from kempnerforge.training.hooks import HookRunner, StepContext, TrainingHook
from kempnerforge.training.runtime import (
    resolve_global_batch,
    resolve_grad_accum_steps,
    setup_distributed,
)
from tests.gloo_ranks import gloo_group, spawn
from tests.unit.test_train_entry import FakeShutdownHandler

MODEL = ModelConfig(dim=16, n_layers=1, n_heads=2, vocab_size=32, max_seq_len=16)
SEQ = 8


def _config(**train: Any) -> JobConfig:
    return JobConfig(train=TrainConfig(**train))


def _one_cpu_process(monkeypatch) -> None:
    """Make the training setup see one CPU process, without leaving its rank variables behind."""
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _runtime_logs(call):
    """Run ``call`` and return its result and the records the runtime module logged."""
    records: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    capture = _Capture(level=logging.INFO)
    runtime.logger.addHandler(capture)
    try:
        result = call()
    finally:
        runtime.logger.removeHandler(capture)
    return result, records


class TestResolveGradAccumSteps:
    @pytest.mark.parametrize(("dp_size", "expected"), [(4, 16), (8, 8)], ids=["dp4", "dp8"])
    def test_256_sequences_of_4_take_16_micro_steps_on_dp4_and_8_on_dp8(self, dp_size, expected):
        assert resolve_grad_accum_steps(256, dp_size, 4) == expected

    @pytest.mark.parametrize(
        ("global_batch_size", "dp_size", "batch_size", "reason"),
        [
            (264, 8, 4, "is not a multiple of data-parallel size 8 x train.batch_size 4 = 32"),
            (16, 8, 4, "is less than one micro-step"),
            (0, 4, 4, "needs positive operands"),
            (-256, 4, 4, "needs positive operands"),
            (256, 0, 4, "needs positive operands"),
        ],
        ids=["non-integral", "below-one", "zero", "negative", "no-ranks"],
    )
    def test_a_division_that_is_no_whole_positive_number_names_every_operand(
        self, global_batch_size, dp_size, batch_size, reason
    ):
        with pytest.raises(ValueError) as refused:
            resolve_grad_accum_steps(global_batch_size, dp_size, batch_size)
        message = str(refused.value)
        assert reason in message
        assert f"train.global_batch_size {global_batch_size}" in message
        assert f"data-parallel size {dp_size}" in message
        assert f"train.batch_size {batch_size}" in message

    @pytest.mark.parametrize(
        ("global_batch_size", "remedy"),
        [(264, "a multiple of 32, such as 256 or 288"), (16, "a multiple of 32, lower")],
        ids=["non-integral", "below-one"],
    )
    def test_the_refusal_says_what_to_change(self, global_batch_size, remedy):
        with pytest.raises(ValueError, match=remedy):
            resolve_grad_accum_steps(global_batch_size, 8, 4)


class TestTheSetting:
    def test_it_is_unset_by_default(self):
        assert TrainConfig().global_batch_size is None

    @pytest.mark.parametrize("value", [0, -8])
    def test_a_size_that_is_not_positive_is_refused(self, value):
        expected = rf"positive number of sequences, or unset \(got {value}\)"
        with pytest.raises(ValueError, match=expected):
            TrainConfig(global_batch_size=value)

    @pytest.mark.parametrize(
        ("value", "nearest"), [(250, "248 or 252"), (3, "4")], ids=["between", "below"]
    )
    def test_a_size_no_data_parallel_size_divides_is_refused_when_built(self, value, nearest):
        """Every rank runs whole micro-batches, so a size that batch_size does not divide
        fails at any data-parallel size, before any process group starts."""
        expected = (
            rf"train.global_batch_size \({value}\) must be a multiple of train.batch_size "
            rf"\(4\).*such as {nearest}"
        )
        with pytest.raises(ValueError, match=expected):
            TrainConfig(batch_size=4, global_batch_size=value)

    def test_the_loader_reads_it_from_the_toml_and_the_command_line(self, tmp_path):
        toml = tmp_path / "run.toml"
        toml.write_text("[train]\nbatch_size = 4\nglobal_batch_size = 256\n")
        assert load_config(toml, cli_args=[]).train.global_batch_size == 256
        override = ["--train.global_batch_size=128"]
        assert load_config(toml, cli_args=override).train.global_batch_size == 128

    def test_pipeline_parallelism_is_refused(self):
        """Under pipeline parallelism grad_accum_steps is the schedule's microbatch count."""
        expected = (
            r"train.global_batch_size = 256 is not supported with pipeline parallelism "
            r"\(distributed.pp = 2\).*Unset train.global_batch_size and set "
            r"train.grad_accum_steps, or set distributed.pp = 1"
        )
        with pytest.raises(ValueError, match=expected):
            JobConfig(
                train=TrainConfig(batch_size=4, global_batch_size=256),
                distributed=DistributedConfig(pp=2),
            )
        config = _config(batch_size=4, global_batch_size=256)
        config.distributed.pp = 2
        with pytest.raises(ValueError, match=expected):
            config.validate(world_size=2)


class TestResolveGlobalBatch:
    def test_unset_leaves_the_accumulation_as_set(self):
        config = _config(grad_accum_steps=3)
        result, records = _runtime_logs(lambda: resolve_global_batch(config, None))
        assert result is None
        assert config.train.grad_accum_steps == 3
        assert records == []

    def test_set_derives_the_accumulation_for_the_data_parallel_size(self):
        """Without a mesh the run has one data-parallel rank."""
        config = _config(batch_size=4, global_batch_size=12)
        assert resolve_global_batch(config, None) == 3
        assert config.train.grad_accum_steps == 3

    def test_an_accumulation_set_to_the_derived_value_is_kept(self):
        config = _config(batch_size=4, grad_accum_steps=3, global_batch_size=12)
        assert resolve_global_batch(config, None) == 3

    def test_a_conflicting_accumulation_is_refused_and_left_as_set(self):
        config = _config(batch_size=4, grad_accum_steps=5, global_batch_size=12)
        expected = (
            r"train.grad_accum_steps = 5 conflicts with train.global_batch_size = 12, which "
            r"gives grad_accum_steps = 3 for data-parallel size 1 x train.batch_size 4"
        )
        with pytest.raises(ValueError, match=expected):
            resolve_global_batch(config, None)
        assert config.train.grad_accum_steps == 5

    def test_the_package_logger_logs_the_resolution_for_rank_zero(self):
        """The package's handler emits only rank 0's records, except those marked for every
        rank, and this one is not."""
        config = _config(batch_size=4, global_batch_size=12)
        _, records = _runtime_logs(lambda: resolve_global_batch(config, None))
        assert [r.getMessage() for r in records] == [
            "train.global_batch_size 12 = data-parallel size 1 x train.batch_size 4 x "
            "train.grad_accum_steps 3"
        ]
        assert records[0].levelno == logging.INFO
        assert not getattr(records[0], "every_rank", False)

    def test_the_training_setup_resolves_it_before_any_build_phase(self, monkeypatch):
        """``setup_distributed``, the first phase ``run_training`` runs, sets the derived value,
        and the config it logs holds it."""
        _one_cpu_process(monkeypatch)
        config = JobConfig(
            model=MODEL,
            train=TrainConfig(batch_size=2, seq_len=SEQ, global_batch_size=6, compile_model=False),
        )
        runtime = setup_distributed(config)
        assert runtime.device_mesh is None
        assert config.train.grad_accum_steps == 3


AGREEMENT_LAYOUTS: dict[int, list[tuple[tuple[str, ...], tuple[int, ...], int]]] = {
    4: [
        (("dp_shard",), (4,), 16),
        (("dp_replicate", "dp_shard"), (2, 2), 16),
        (("dp_shard", "tp"), (2, 2), 32),
        (("dp_shard", "ep", "tp"), (1, 2, 2), 64),
    ],
    8: [
        (("dp_shard",), (8,), 8),
        (("dp_replicate", "dp_shard"), (2, 4), 8),
    ],
}


def _resolve_on_each_mesh(rank: int, world: int, port: int, out_dir: str) -> None:
    """Resolve 256 sequences of 4 on each mesh of ``world`` ranks; rank 0 records every rank's
    values."""
    with gloo_group(rank, world, port):
        mine = []
        for names, sizes, _ in AGREEMENT_LAYOUTS[world]:
            mesh = init_device_mesh("cpu", sizes, mesh_dim_names=names)
            config = _config(batch_size=4, global_batch_size=256)
            mine.append([resolve_global_batch(config, mesh), config.train.grad_accum_steps])
        everyone: list = [None] * world
        dist.all_gather_object(everyone, mine)
        if rank == 0:
            Path(out_dir, f"world{world}.json").write_text(json.dumps(everyone))


class TestEveryRankAgrees:
    @pytest.mark.parametrize("world", sorted(AGREEMENT_LAYOUTS), ids=lambda w: f"world{w}")
    def test_every_rank_derives_the_same_accumulation_from_the_data_parallel_size(
        self, tmp_path, world
    ):
        """Ranks that differ only in tp or ep share a data-parallel rank, so 4 ranks of
        dp_shard 2 x tp 2 take 32 micro-steps where 4 ranks of dp_shard 4 take 16."""
        spawn(_resolve_on_each_mesh, world, str(tmp_path))
        everyone = json.loads((tmp_path / f"world{world}.json").read_text())
        expected = [[accum, accum] for _, _, accum in AGREEMENT_LAYOUTS[world]]
        assert everyone == [expected] * world


class _TokenCount(TrainingHook):
    def __init__(self) -> None:
        self.tokens_seen: list[int] = []

    def on_step_end(self, ctx: StepContext) -> None:
        self.tokens_seen.append(ctx.tokens_seen)


class TestTheTrainingLoopRunsTheDerivedMicroSteps:
    @staticmethod
    def _run(tmp_path: Path, monkeypatch, global_batch_size: int, max_steps: int):
        """``run_training`` on token shards with a tiny model; return the forward passes the
        model ran and the tokens seen after each step."""
        data_dir = tmp_path / "data"
        if not data_dir.exists():
            data_dir.mkdir()
            np.save(data_dir / "shard_0.npy", (np.arange(900) % MODEL.vocab_size).astype(np.uint16))
        config = JobConfig(
            model=MODEL,
            train=TrainConfig(
                batch_size=2,
                seq_len=SEQ,
                max_steps=max_steps,
                global_batch_size=global_batch_size,
                compile_model=False,
                compute_precision="fp32",
            ),
            data=DataConfig(dataset_path=str(data_dir), num_workers=0, pin_memory=False),
            checkpoint=CheckpointConfig(dir=str(tmp_path / "ckpt"), interval=1),
        )
        forwards: list[int] = []
        build_model = entry.build_model

        def counted(*args: Any, **kwargs: Any):
            model, pipeline = build_model(*args, **kwargs)
            model.register_forward_pre_hook(lambda _module, _args: forwards.append(1))
            return model, pipeline

        _one_cpu_process(monkeypatch)
        monkeypatch.setattr(entry, "build_model", counted)
        monkeypatch.setattr(entry, "ShutdownHandler", lambda **_kw: FakeShutdownHandler())
        hook = _TokenCount()
        entry.run_training(config, hooks=HookRunner([hook]))
        return config, len(forwards), hook.tokens_seen

    def test_each_step_runs_the_derived_micro_steps(self, tmp_path, monkeypatch):
        """6 sequences of 2 on one rank take 3 micro-steps a step."""
        config, forwards, tokens = self._run(tmp_path, monkeypatch, 6, max_steps=2)
        assert config.train.grad_accum_steps == 3
        assert forwards == 2 * 3
        assert tokens == [3 * 2 * SEQ, 2 * 3 * 2 * SEQ]
