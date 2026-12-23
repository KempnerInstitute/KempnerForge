"""``train.global_batch_size``: a fixed global batch, its accumulation derived from the mesh.

The division and its refusals; the config's own checks; the resolution on a run's mesh, which
takes the data-parallel size and not the world size, and on which every rank of a gloo group
agrees; the record a checkpoint keeps and the refusal of a resume with another global batch,
on the size that saved it and after a resize; and the training loop, which runs the derived
number of micro-steps.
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
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor

import kempnerforge.training.entry as entry
import kempnerforge.training.runtime as runtime
from kempnerforge.config.checkpoint import CheckpointConfig
from kempnerforge.config.data import DataConfig
from kempnerforge.config.distributed import DistributedConfig
from kempnerforge.config.job import JobConfig
from kempnerforge.config.loader import load_config
from kempnerforge.config.model import ModelConfig
from kempnerforge.config.optimizer import OptimizerConfig
from kempnerforge.config.training import TrainConfig
from kempnerforge.distributed.parallel import build_parallel_model
from kempnerforge.training.data_pipeline import PhaseState
from kempnerforge.training.entry import build_checkpoint_manager, restore_checkpoint
from kempnerforge.training.hooks import HookRunner, StepContext, TrainingHook
from kempnerforge.training.loop import checkpoint_extra, run_training_loop
from kempnerforge.training.optimizer import build_optimizer
from kempnerforge.training.runtime import (
    RuntimeContext,
    global_batch_record,
    resolve_global_batch,
    resolve_grad_accum_steps,
    setup_distributed,
)
from tests.gloo_ranks import gloo_group, spawn
from tests.unit.test_checkpoint import _make_mock_mgr, _manager_warnings
from tests.unit.test_train_entry import (
    FakeResumeManager,
    FakeShutdownHandler,
    make_config,
    make_session,
)

MODEL = ModelConfig(dim=16, n_layers=1, n_heads=2, vocab_size=32, max_seq_len=16)
FP32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
SEQ = 8
RECORD = {"global_batch_size": 256, "dp_size": 4, "batch_size": 4, "grad_accum_steps": 16}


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


class TestTheRecordACheckpointKeeps:
    def test_a_run_with_the_setting_records_the_requested_and_derived_values(self):
        config = _config(batch_size=4, global_batch_size=256)
        config.train.grad_accum_steps = 16
        assert global_batch_record(config.train) == RECORD
        assert checkpoint_extra(config, 5, PhaseState())["global_batch"] == RECORD

    def test_a_run_without_it_records_nothing(self):
        assert global_batch_record(TrainConfig()) is None
        assert "global_batch" not in checkpoint_extra(_config(), 5, PhaseState())

    def test_the_save_writes_it_to_metadata_json(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=1, extra={"global_batch": RECORD})
        metadata = json.loads((tmp_path / "step_1" / "metadata.json").read_text())
        assert metadata["global_batch"] == RECORD


def _expected(global_batch_size: int | None, batch_size: int, grad_accum_steps: int) -> dict:
    return {
        "global_batch_size": global_batch_size,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
    }


class TestAResumeKeepsTheGlobalBatch:
    """The manager compares the run's global batch with the checkpoint's record before any state
    is read; this manager has one data-parallel rank."""

    @staticmethod
    def _saved(tmp_path, monkeypatch, record: Any = RECORD) -> Path:
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=1, extra=None if record is None else {"global_batch": record})
        return tmp_path / "step_1"

    @pytest.mark.parametrize(
        ("expected", "current"),
        [
            (_expected(512, 4, 128), "train.global_batch_size 512 = data-parallel size 1"),
            (_expected(None, 4, 16), "train.global_batch_size unset: 64 = data-parallel size 1"),
        ],
        ids=["set", "unset"],
    )
    def test_another_global_batch_is_refused_before_any_state_is_read(
        self, tmp_path, monkeypatch, expected, current
    ):
        from kempnerforge.checkpoint import manager as mgr_mod

        path = self._saved(tmp_path, monkeypatch)
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        with pytest.raises(ValueError) as refused:
            mgr.load(path=str(path), global_batch_expected=expected)
        message = str(refused.value)
        assert "was saved with a global batch of 256 sequences" in message
        assert (
            "train.global_batch_size 256 = data-parallel size 4 x train.batch_size 4 x "
            "train.grad_accum_steps 16" in message
        )
        assert current in message
        assert (
            "set train.global_batch_size = 256 with train.grad_accum_steps unset or 1, so that "
            "it is derived for this run's data-parallel size" in message
        )
        assert message.endswith(
            "To train on with another global batch, start a new run from the checkpoint: set "
            "checkpoint.load_path to it, with checkpoint.resume_path unset, and checkpoint.dir "
            "to a new, empty directory."
        ), message
        mgr_mod.dcp.FileSystemReader.assert_not_called()
        mgr_mod.dcp.load.assert_not_called()

    @pytest.mark.parametrize(
        "expected",
        [_expected(256, 4, 64), _expected(None, 4, 64)],
        ids=["set", "unset-with-the-same-product"],
    )
    def test_the_same_global_batch_on_another_data_parallel_size_loads(
        self, tmp_path, monkeypatch, expected
    ):
        path = self._saved(tmp_path, monkeypatch)
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        (step, _, extra), warnings = _manager_warnings(
            lambda: mgr.load(path=str(path), global_batch_expected=expected)
        )
        assert step == 1
        assert extra["global_batch"] == RECORD
        assert mgr.accepted_global_batch == 256
        assert not any("global batch" in w for w in warnings)

    def test_a_checkpoint_without_a_record_is_not_compared(self, tmp_path, monkeypatch):
        """A checkpoint saved without the setting keeps today's resume on any global batch."""
        path = self._saved(tmp_path, monkeypatch, record=None)
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        (step, _, _), warnings = _manager_warnings(
            lambda: mgr.load(path=str(path), global_batch_expected=_expected(512, 4, 128))
        )
        assert step == 1
        assert mgr.accepted_global_batch is None
        assert not any("global batch" in w for w in warnings)

    @pytest.mark.parametrize(
        ("record", "reason"),
        [
            ("unreadable", "cannot read"),
            ({"global_batch_size": 0}, "records global_batch = {'global_batch_size': 0}"),
            (256, "records global_batch = 256"),
        ],
        ids=["unreadable", "not-positive", "not-a-record"],
    )
    def test_a_record_that_cannot_be_read_loads_with_one_warning(
        self, tmp_path, monkeypatch, record, reason
    ):
        path = self._saved(tmp_path, monkeypatch)
        meta_path = path / "metadata.json"
        if record == "unreadable":
            meta_path.write_text("{")
        else:
            meta = json.loads(meta_path.read_text())
            meta_path.write_text(json.dumps({**meta, "global_batch": record}))
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        (step, _, _), warnings = _manager_warnings(
            lambda: mgr.load(path=str(path), global_batch_expected=_expected(512, 4, 128))
        )
        assert step == 1
        assert mgr.accepted_global_batch is None
        skipped = [w for w in warnings if w.startswith("The global batch is not compared")]
        assert len(skipped) == 1 and reason in skipped[0]

    def test_a_weights_only_warm_start_is_not_compared(self, tmp_path, monkeypatch):
        path = self._saved(tmp_path, monkeypatch)
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        step, _, _ = mgr.load(
            path=str(path),
            exclude_keys=["optimizer", "train_state"],
            global_batch_expected=_expected(512, 4, 128),
        )
        assert step == 0
        assert mgr.accepted_global_batch is None

    def test_a_resume_passes_the_runs_settings_and_a_warm_start_passes_none(
        self, tmp_path, monkeypatch
    ):
        config = _config(batch_size=4, grad_accum_steps=16, global_batch_size=256)
        config.checkpoint.dir = str(tmp_path)
        config.checkpoint.load_path = str(tmp_path / "elsewhere")
        model = torch.nn.Linear(2, 2)
        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: tmp_path / "step_7")
        resume = FakeResumeManager()
        restore_checkpoint(config, model, None, resume)
        assert resume.load_kwargs["global_batch_expected"] == _expected(256, 4, 16)
        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: None)
        warm = FakeResumeManager()
        restore_checkpoint(config, model, None, warm)
        assert warm.load_kwargs["global_batch_expected"] is None

    def test_a_resume_without_the_setting_takes_on_the_accepted_global_batch(
        self, tmp_path, monkeypatch
    ):
        """So its own checkpoints record it. A warm start, which compares nothing, takes
        nothing."""
        model = torch.nn.Linear(2, 2)
        manager = FakeResumeManager()
        manager.accepted_global_batch = 256
        resumed = _config(batch_size=4, grad_accum_steps=64)
        resumed.checkpoint.dir = str(tmp_path)
        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: tmp_path / "step_7")
        restore_checkpoint(resumed, model, None, manager)
        assert resumed.train.global_batch_size == 256
        taken = {**RECORD, "dp_size": 1, "grad_accum_steps": 64}
        assert global_batch_record(resumed.train) == taken
        warm = _config(batch_size=4, grad_accum_steps=64)
        warm.checkpoint.dir = str(tmp_path)
        warm.checkpoint.load_path = str(tmp_path / "elsewhere")
        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: None)
        restore_checkpoint(warm, model, None, manager)
        assert warm.train.global_batch_size is None


class TestARunWithoutTheSettingOnAnotherLayout:
    def test_the_manager_multiplies_by_its_data_parallel_size_not_the_world_size(
        self, tmp_path, monkeypatch
    ):
        """4 ranks of dp_shard 2 x tp 2 with 4 x 32 sequences train on 2 x 4 x 32 = 256, the
        record's global batch; with 16 micro-steps they train on 128, which is refused."""
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=1, extra={"global_batch": RECORD})
        path = tmp_path / "step_1"
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr._world_size = 4
        mgr._dp_info = (0, 2)
        metadata = mgr._broadcast_metadata(path)
        assert mgr._check_global_batch(metadata, path, _expected(None, 4, 32)) == 256
        with pytest.raises(ValueError, match="but this run's is 128 sequences"):
            mgr._check_global_batch(metadata, path, _expected(None, 4, 16))


class TestOnlyRankZeroWarns:
    @pytest.mark.parametrize("record", [256, "unreadable"], ids=["not-a-record", "unreadable"])
    def test_another_rank_skips_an_invalid_record_quietly(self, tmp_path, monkeypatch, record):
        """Rank 0 warns once that the global batch is not compared; every other rank decides
        from the same record without a warning of its own."""
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=1, extra={"global_batch": RECORD if record == "unreadable" else record})
        path = tmp_path / "step_1"
        if record == "unreadable":
            (path / "metadata.json").write_text("{")
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr._rank = 1
        accepted, quiet = _manager_warnings(
            lambda: mgr._check_global_batch(
                mgr._broadcast_metadata(path), path, _expected(512, 4, 128)
            )
        )
        assert accepted is None
        assert quiet == []


RESIZE_STEP = 3
RESIZE_TOKENS = RESIZE_STEP * 16 * SEQ
RESIZE_PHASES: list[tuple[str, int, int | None, int]] = [
    ("save", 2, 16, 1),
    ("same", 2, 16, 1),
    ("grown", 4, 16, 1),
    ("changed", 4, 32, 1),
    ("unset", 4, None, 2),
]
"""Each phase's name, data-parallel size, ``global_batch_size`` and ``grad_accum_steps``."""


def _weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.full_tensor() if isinstance(param, DTensor) else param.detach().clone()
        for name, param in model.named_parameters()
    }


def _phase(rank: int, dp: int, root: str, global_batch_size: int | None, accum: int) -> tuple:
    """A run on ``dp`` ranks of ``dp_shard``, its accumulation resolved as the setup does."""
    mesh = init_device_mesh("cpu", (dp,), mesh_dim_names=("dp_shard",))
    config = JobConfig(
        model=MODEL,
        train=TrainConfig(
            batch_size=2,
            seq_len=SEQ,
            grad_accum_steps=accum,
            global_batch_size=global_batch_size,
            compile_model=False,
            compute_precision="fp32",
        ),
        optimizer=OptimizerConfig(lr=1e-2, fused=False),
        checkpoint=CheckpointConfig(dir=f"{root}/ckpt", ignore_rank_state_mismatch=True),
    )
    resolve_global_batch(config, mesh)
    runtime = RuntimeContext(
        rank=rank, local_rank=rank, world_size=dp, device=torch.device("cpu"), device_mesh=mesh
    )
    torch.manual_seed(0)
    model = build_parallel_model(
        MODEL, torch.device("cpu"), mesh, mp_policy=FP32, param_dtype=torch.float32
    )
    optimizer = build_optimizer(model, config.optimizer)
    manager = build_checkpoint_manager(config, runtime, model, optimizer, None)
    return config, model, optimizer, manager


def _save_then_resume(rank: int, world: int, port: int, root: str) -> None:
    """Save on 2 ranks with 16 sequences a step, then resume on 2 and 4 ranks as auto-resume
    does, each phase in a group of its own; each rank records each phase's outcome."""
    for name, dp, global_batch_size, accum in RESIZE_PHASES:
        if rank >= dp:
            continue
        with gloo_group(rank, dp, port, name=name):
            config, model, optimizer, manager = _phase(rank, dp, root, global_batch_size, accum)
            outcome: dict[str, Any] = {"grad_accum_steps": config.train.grad_accum_steps}
            if name == "save":
                ids = torch.randint(0, MODEL.vocab_size, (2, SEQ))
                model(ids).float().mean().backward()
                optimizer.step()
                extra = checkpoint_extra(config, RESIZE_STEP, PhaseState())
                manager.save(RESIZE_STEP, tokens_seen=RESIZE_TOKENS, extra=extra)
            else:
                before = _weights(model)
                try:
                    outcome["restored"] = list(restore_checkpoint(config, model, None, manager))
                except ValueError as error:
                    outcome["refused"] = str(error)
                    after = _weights(model)
                    outcome["untouched"] = all(torch.equal(after[k], v) for k, v in before.items())
            Path(root, f"{name}.rank{rank}.json").write_text(json.dumps(outcome))


class TestAResumeAcrossAResize:
    @pytest.mark.timeout(240)
    def test_the_global_batch_is_kept_or_the_resume_is_refused_on_every_rank(self, tmp_path):
        """Saved with 16 sequences a step on 2 ranks (4 micro-steps of 2), the run resumes on
        2 ranks, and on 4 ranks with 2 micro-steps derived; 32 sequences on 4 ranks is
        refused on every rank before any weight is read; and a run without the setting
        resumes when its own product is 16."""
        spawn(_save_then_resume, 4, str(tmp_path))

        def outcomes(name: str, dp: int) -> list[dict]:
            return [json.loads((tmp_path / f"{name}.rank{r}.json").read_text()) for r in range(dp)]

        metadata = json.loads((tmp_path / "ckpt" / "step_3" / "metadata.json").read_text())
        assert metadata["global_batch"] == {
            "global_batch_size": 16,
            "dp_size": 2,
            "batch_size": 2,
            "grad_accum_steps": 4,
        }
        resumed = {"restored": [RESIZE_STEP, RESIZE_TOKENS]}
        assert outcomes("save", 2) == [{"grad_accum_steps": 4}] * 2
        assert outcomes("same", 2) == [{"grad_accum_steps": 4, **resumed}] * 2
        assert outcomes("grown", 4) == [{"grad_accum_steps": 2, **resumed}] * 4
        assert outcomes("unset", 4) == [{"grad_accum_steps": 2, **resumed}] * 4
        changed = outcomes("changed", 4)
        assert [o["grad_accum_steps"] for o in changed] == [4] * 4
        assert all(o["untouched"] for o in changed)
        for outcome in changed:
            message = outcome["refused"]
            assert "was saved with a global batch of 16 sequences" in message
            assert "data-parallel size 2 x train.batch_size 2 x train.grad_accum_steps 4" in message
            assert "but this run's is 32 sequences" in message
            assert "data-parallel size 4 x train.batch_size 2 x train.grad_accum_steps 4" in message


class TestTheLoopChecksTheResolution:
    @pytest.mark.parametrize(
        ("grad_accum_steps", "refused"), [(1, True), (3, False)], ids=["skipped", "resolved"]
    )
    def test_a_run_whose_accumulation_does_not_give_its_global_batch_is_refused(
        self, grad_accum_steps, refused
    ):
        """A run assembled without ``setup_distributed`` keeps the configured accumulation;
        the loop refuses it before the first step instead of training, and recording, 6
        sequences a step while it trains on 2."""
        config = make_config(global_batch_size=6, grad_accum_steps=grad_accum_steps)
        session = make_session(config)
        if not refused:
            assert run_training_loop(session)[0] == config.train.max_steps
            return
        expected = (
            r"train.global_batch_size = 6, but this run trains on 2 sequences per step "
            r"\(data-parallel size 1 x train.batch_size 2 x train.grad_accum_steps 1\).*"
            r"resolve_global_batch"
        )
        with pytest.raises(ValueError, match=expected):
            run_training_loop(session)
        assert session.checkpointer.saves == []


class _TokenCount(TrainingHook):
    def __init__(self) -> None:
        self.tokens_seen: list[int] = []

    def on_step_end(self, ctx: StepContext) -> None:
        self.tokens_seen.append(ctx.tokens_seen)


class TestTheTrainingLoopRunsTheDerivedMicroSteps:
    @staticmethod
    def _run(
        tmp_path: Path,
        monkeypatch,
        global_batch_size: int | None,
        max_steps: int,
        grad_accum_steps: int = 1,
    ):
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
                grad_accum_steps=grad_accum_steps,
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

    def test_each_step_runs_the_derived_micro_steps_and_a_resume_keeps_the_global_batch(
        self, tmp_path, monkeypatch
    ):
        """6 sequences of 2 on one rank take 3 micro-steps a step; the resume with 6 runs on,
        and one with 4 is refused."""
        config, forwards, tokens = self._run(tmp_path, monkeypatch, 6, max_steps=2)
        assert config.train.grad_accum_steps == 3
        assert forwards == 2 * 3
        assert tokens == [3 * 2 * SEQ, 2 * 3 * 2 * SEQ]
        saved = tmp_path / "ckpt" / "step_2"
        record = {"global_batch_size": 6, "dp_size": 1, "batch_size": 2, "grad_accum_steps": 3}
        assert json.loads((saved / "metadata.json").read_text())["global_batch"] == record
        assert torch.load(saved / "train_state.pt", weights_only=False)["global_batch"] == record

        _, forwards, tokens = self._run(tmp_path, monkeypatch, 6, max_steps=3)
        assert forwards == 3
        assert tokens == [3 * 3 * 2 * SEQ]

        expected = (
            r"was saved with a global batch of 6 sequences .* but this run's is 4 sequences "
            r"\(train.global_batch_size 4 = data-parallel size 1 x train.batch_size 2 x "
            r"train.grad_accum_steps 2\)"
        )
        with pytest.raises(ValueError, match=expected):
            self._run(tmp_path, monkeypatch, 4, max_steps=4)

    def test_a_resume_without_the_setting_keeps_the_record_for_the_next_resume(
        self, tmp_path, monkeypatch
    ):
        """A resume that leaves the setting unset and takes 3 micro-steps of 2, the 6 sequences
        recorded, takes the record on, so its checkpoint records 6 too and a second resume
        with 2 micro-steps is refused."""
        self._run(tmp_path, monkeypatch, 6, max_steps=2)
        config, forwards, _ = self._run(
            tmp_path, monkeypatch, None, max_steps=3, grad_accum_steps=3
        )
        assert config.train.global_batch_size == 6
        assert forwards == 3
        record = {"global_batch_size": 6, "dp_size": 1, "batch_size": 2, "grad_accum_steps": 3}
        saved = tmp_path / "ckpt" / "step_3"
        assert json.loads((saved / "metadata.json").read_text())["global_batch"] == record

        expected = (
            r"was saved with a global batch of 6 sequences .* but this run's is 4 sequences "
            r"\(train.global_batch_size unset: 4 = data-parallel size 1 x train.batch_size 2 x "
            r"train.grad_accum_steps 2\)"
        )
        with pytest.raises(ValueError, match=expected):
            self._run(tmp_path, monkeypatch, None, max_steps=4, grad_accum_steps=2)
