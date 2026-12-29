"""Unit tests for the extracted training entry point.

These cover the seams that only became reachable without a GPU once
``scripts/train.py:main()`` was decomposed: the step loop driven by a fake
checkpoint manager, the batch iterator, phase scheduling, the step-body
dispatch, and the data-pipeline builder.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from kempnerforge.config.checkpoint import CheckpointConfig, DynamicCheckpointWindow
from kempnerforge.config.data import DataConfig, TrainingPhase
from kempnerforge.config.job import JobConfig
from kempnerforge.config.model import ModelConfig
from kempnerforge.config.training import TrainConfig
from kempnerforge.resilience.health import NaNDetector
from kempnerforge.training.data_pipeline import (
    DataPipeline,
    PhaseState,
    advance_phases,
    build_data_pipeline,
    build_phase_state,
)
from kempnerforge.training.hooks import HookRunner, TrainingHook
from kempnerforge.training.loop import (
    BatchStream,
    StepFn,
    TrainingSession,
    checkpoint_extra,
    pipeline_step,
    run_training_loop,
    select_step_fn,
    text_step,
    vlm_step,
)
from kempnerforge.training.runtime import RuntimeContext
from tests.gloo_ranks import gloo_group, mark, run_to_outcomes, wait_for_outcome, write_outcome
from tests.loader_workers import worker_sockets_fit

VOCAB = 16
DIM = 8
DATA_PG_TIMEOUT_S = 30
DATA_BUILD_DEADLINE_S = 15
AGREEMENT_TIMEOUT_S = 5
EVAL_SET = "no-such-org/no-such-eval-set"
UNREACHABLE = f"ConnectionError: Couldn't reach '{EVAL_SET}' on the Hub (OfflineModeIsEnabled)"
EVAL_SET_DEADLINE_S = 30
EVAL_SET_PG_TIMEOUT_S = 60


def _fake_batches(n: int) -> list[dict[str, torch.Tensor]]:
    return [{"input_ids": torch.tensor([i])} for i in range(n)]


class TinyTextModel(nn.Module):
    """(B, T) ids -> (B, T, V) logits; the contract the text step body uses."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, DIM)
        self.out = nn.Linear(DIM, VOCAB)

    def forward(self, input_ids: torch.Tensor, doc_ids: Any = None) -> torch.Tensor:
        return self.out(self.embed(input_ids))


class FakeCheckpointManager:
    """A pending save stays ``flushing`` until a test sets ``write_ended``."""

    def __init__(self) -> None:
        self.ownership: list[str] = []
        self.saves: list[tuple[int, int, dict]] = []
        self.waits = 0
        self.flushes = 0
        self.tracking_source = None
        self.checkpoint_registrar = None
        self.has_pending_save = False
        self.write_ended = False
        self.restored_extra: dict = {}
        self.restored_optimizer = False
        self.agreements: list[tuple[str, BaseException | None]] = []
        self.has_pending_dataloader_state = False
        self.resumed_step: int | None = None

    @property
    def flushing(self) -> bool:
        return self.has_pending_save and not self.write_ended

    def agree(self, error: BaseException | None, what: str = "Checkpoint save") -> None:
        """Record what the ranks agree on; one rank, so its own error is the outcome."""
        self.agreements.append((what, error))
        if error is not None:
            raise error

    def save(self, step, tokens_seen=0, scheduler=None, dataloader=None, extra=None) -> None:
        self.saves.append((step, tokens_seen, dict(extra or {})))

    def set_tracking_source(self, source) -> None:
        self.tracking_source = source

    def set_checkpoint_registrar(self, registrar) -> None:
        self.checkpoint_registrar = registrar

    def wait(self) -> None:
        self.waits += 1
        self.has_pending_save = False

    def flush_pending_save(self) -> None:
        self.flushes += 1
        self.has_pending_save = False

    def apply_dataloader_state(self, dataloader) -> None:
        pass

    @property
    def saved_steps(self) -> list[int]:
        return [s for s, _, _ in self.saves]

    def claim_dir(self) -> None:
        self.ownership.append("claim")

    def release_dir(self) -> None:
        self.ownership.append("release")


class FakeShutdownHandler:
    """Requests shutdown once ``after_steps`` checks have been made."""

    def __init__(self, after_steps: int | None = None) -> None:
        self.after_steps = after_steps
        self.checks = 0
        self.reinstalls = 0
        self.registered = False
        self.requested = False
        self.finished = False

    def register(self) -> None:
        self.registered = True

    def request(self) -> None:
        self.requested = True

    def reinstall(self) -> None:
        self.reinstalls += 1

    def should_shutdown(self) -> bool:
        self.checks += 1
        return self.after_steps is not None and self.checks >= self.after_steps

    def finish(self) -> None:
        self.finished = True


class RecordingHook(TrainingHook):
    def __init__(self) -> None:
        self.begins = 0
        self.ends: list[tuple[int, int]] = []
        self.steps: list[int] = []
        self.lrs: list[float] = []
        self.saves: list[int] = []

    def on_train_begin(self, config: JobConfig) -> None:
        self.begins += 1

    def on_step_end(self, ctx) -> None:
        self.steps.append(ctx.step)
        self.lrs.append(ctx.lr)

    def on_checkpoint_save(self, step: int, path: str) -> None:
        self.saves.append(step)

    def on_train_end(self, step: int, tokens_seen: int) -> None:
        self.ends.append((step, tokens_seen))


class FakeMixtureDataset:
    def __init__(self, names: list[str]) -> None:
        self.dataset_names = names
        self.cumulative_sizes = [8 * (i + 1) for i in range(len(names))]

    def __len__(self) -> int:
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0


class FakeMixtureSampler:
    def __init__(self) -> None:
        self.calls: list[tuple[list[float], float]] = []
        self.checked: list[list[float]] = []

    def update_weights(self, weights, temperature) -> None:
        self.calls.append((list(weights), temperature))

    def check_weights(self, weights) -> None:
        self.checked.append(list(weights))


def make_config(**train_kwargs: Any) -> JobConfig:
    train = {
        "batch_size": 2,
        "seq_len": 4,
        "max_steps": 4,
        "grad_accum_steps": 1,
        "compile_model": False,
    }
    train.update(train_kwargs)
    return JobConfig(
        model=ModelConfig(dim=DIM, n_layers=1, n_heads=1, vocab_size=VOCAB, max_seq_len=64),
        train=TrainConfig(**train),  # type: ignore[arg-type]
        checkpoint=CheckpointConfig(dir="unused", interval=2),
    )


def make_session(config: JobConfig, **overrides: Any) -> TrainingSession:
    model = TinyTextModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _s: 1.0)
    kwargs: dict[str, Any] = {
        "config": config,
        "runtime": _runtime(),
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "loss_fn": lambda logits, labels: torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), labels.reshape(-1)
        ),
        "step_fn": select_step_fn(config),
        "data": DataPipeline(),
        "phases": PhaseState(),
        "checkpointer": FakeCheckpointManager(),
        "tracker": _make_tracker(config),
        "hooks": HookRunner(),
        "nan_detector": NaNDetector(action="warn", max_consecutive=10),
        "shutdown_handler": FakeShutdownHandler(),
    }
    kwargs.update(overrides)
    return TrainingSession(**kwargs)


def _runtime() -> RuntimeContext:
    return RuntimeContext(
        rank=0,
        local_rank=0,
        world_size=1,
        device=torch.device("cpu"),
        device_mesh=None,
    )


def _make_tracker(config: JobConfig):
    from kempnerforge.metrics.tracker import MetricsTracker

    return MetricsTracker(config, num_gpus=1)


def _nan_on(steps: set[int], step_fn: StepFn = text_step) -> StepFn:
    """Wrap a step body so the iterations that start at ``steps`` report a NaN loss."""

    def nan_step(session: TrainingSession, step: int):
        result = step_fn(session, step)
        return dataclasses.replace(result, loss=float("nan")) if step in steps else result

    return nan_step


def _bad_update_on(bad_step: int, step_fn: StepFn = text_step) -> StepFn:
    """Wrap a step body so the iteration that starts at ``bad_step`` makes a bad update.

    The step's loss and the gradient norm it reports stay finite, so the NaN check
    lets it through, but its gradients turn NaN after the norm is taken, so the
    optimizer writes NaN into the weights and every later loss is NaN.
    """

    def bad_update(session: TrainingSession, step: int):
        result = step_fn(session, step)
        if step == bad_step:
            for p in session.model.parameters():
                if p.grad is not None:
                    p.grad.fill_(float("nan"))
        return result

    return bad_update


class TestBatchStream:
    def test_no_dataloader_reports_no_data(self):
        stream = BatchStream(DataPipeline())
        stream.ensure_started()
        assert stream.has_data is False

    def test_restarts_iterator_at_epoch_boundary(self):
        stream = BatchStream(DataPipeline(dataloader=_fake_batches(2)))
        seen = [int(stream.next_batch()["input_ids"]) for _ in range(5)]
        assert seen == [0, 1, 0, 1, 0]

    def test_next_batch_starts_the_iterator_itself(self):
        stream = BatchStream(DataPipeline(dataloader=_fake_batches(3)))
        assert int(stream.next_batch()["input_ids"]) == 0

    def test_reset_forces_a_fresh_iterator(self):
        stream = BatchStream(DataPipeline(dataloader=_fake_batches(3)))
        assert int(stream.next_batch()["input_ids"]) == 0
        stream.reset()
        assert int(stream.next_batch()["input_ids"]) == 0

    def test_reset_hands_the_restart_to_the_loader(self):
        """A loader with ``restart()`` drops its own iterator, so its saved state follows."""

        class _Loader:
            def __init__(self):
                self.restarted = 0

            def __iter__(self):
                return iter(_fake_batches(3))

            def restart(self):
                self.restarted += 1

        loader = _Loader()
        stream = BatchStream(DataPipeline(dataloader=loader))
        stream.next_batch()

        stream.reset()

        assert loader.restarted == 1
        assert int(stream.next_batch()["input_ids"]) == 0

    def test_close_is_safe_without_a_loader(self):
        BatchStream(DataPipeline()).close()

    def test_close_is_safe_on_a_worker_free_loader(self):
        stream = BatchStream(DataPipeline(dataloader=_fake_batches(3)))
        stream.next_batch()
        stream.close()
        assert stream._iter is None

    def test_close_hands_the_call_to_the_loader(self):
        """The loader shuts its own workers down, through its sentinel path."""

        class _Loader:
            def __init__(self):
                self.closed = 0

            def __iter__(self):
                return iter(_fake_batches(3))

            def close(self):
                self.closed += 1

        loader = _Loader()
        stream = BatchStream(DataPipeline(dataloader=loader))
        stream.next_batch()

        stream.close()

        assert loader.closed == 1
        assert stream._iter is None

    def test_close_stops_a_plain_dataloaders_persistent_workers(self):
        if not worker_sockets_fit():
            pytest.skip("the temp directory path is too long for DataLoader worker sockets")
        batches = _fake_batches(4)
        loader = DataLoader(batches, batch_size=None, num_workers=2, persistent_workers=True)
        stream = BatchStream(DataPipeline(dataloader=loader))
        stream.next_batch()
        workers = list(loader._iterator._workers)

        stream.close()

        assert [worker.exitcode for worker in workers] == [0, 0]
        assert loader._iterator is None

    def test_close_prefers_a_dataloaders_own_close(self):
        class _ClosingLoader(DataLoader):
            closed = 0

            def close(self):
                self.closed += 1

        loader = _ClosingLoader(_fake_batches(2), batch_size=None)
        stream = BatchStream(DataPipeline(dataloader=loader))
        stream.next_batch()

        stream.close()

        assert loader.closed == 1

    def test_close_is_idempotent(self):
        stream = BatchStream(DataPipeline(dataloader=_fake_batches(3)))
        stream.next_batch()
        stream.close()
        stream.close()

    def test_ensure_started_is_idempotent(self):
        stream = BatchStream(DataPipeline(dataloader=_fake_batches(3)))
        stream.ensure_started()
        assert int(stream.next_batch()["input_ids"]) == 0
        stream.ensure_started()
        assert int(stream.next_batch()["input_ids"]) == 1

    def test_empty_shard_raises_a_named_error(self):
        stream = BatchStream(DataPipeline(dataloader=[]))
        with pytest.raises(RuntimeError, match="no batches for this rank"):
            stream.next_batch()

    def test_follows_a_swapped_dataloader(self):
        pipeline = DataPipeline(dataloader=_fake_batches(3))
        stream = BatchStream(pipeline)
        assert int(stream.next_batch()["input_ids"]) == 0
        pipeline.dataloader = [{"input_ids": torch.tensor([99])}]
        stream.ensure_started()
        assert int(stream.next_batch()["input_ids"]) == 99


class TestSessionBatches:
    def test_follows_a_replaced_data_pipeline(self):
        session = make_session(make_config())
        assert session.batches.has_data is False
        session.data = DataPipeline(dataloader=_fake_batches(2))
        assert session.batches.has_data is True
        assert int(session.batches.next_batch()["input_ids"]) == 0


class TestDataPipelineInvariants:
    def test_rejects_a_mixture_without_a_sampler(self):
        with pytest.raises(ValueError, match="must be set together"):
            DataPipeline(mixture_dataset=FakeMixtureDataset(["a"]))  # type: ignore[arg-type]

    def test_rejects_weights_that_miss_a_dataset(self):
        with pytest.raises(ValueError, match="must cover every"):
            DataPipeline(
                mixture_dataset=FakeMixtureDataset(["a", "b"]),  # type: ignore[arg-type]
                mixture_sampler=FakeMixtureSampler(),  # type: ignore[arg-type]
                mixture_weights={"a": 1.0},
            )


class TestSelectStepFn:
    def test_text_only(self):
        assert select_step_fn(make_config()) is text_step

    def test_pipeline_wins_over_everything(self):
        config = make_config()
        config.distributed.pp = 2
        assert select_step_fn(config) is pipeline_step

    def test_vlm(self, tiny_vlm_configs):
        mc, vision, adapter, vlm = tiny_vlm_configs
        config = JobConfig(
            model=mc,
            train=TrainConfig(batch_size=1, seq_len=64, max_steps=1),
            vision_encoder=vision,
            adapter=adapter,
            vlm=vlm,
        )
        assert select_step_fn(config) is vlm_step


class TestTextStep:
    def test_step_result_keeps_its_positional_fields(self):
        """The fields added for the token counts come last, after the existing ones."""
        from kempnerforge.training.loop import StepResult

        result = StepResult(1.0, 0.5, 7)
        assert (result.text_tokens, result.tokens, result.seq_len) == (7, None, None)

    def test_synthetic_batches_produce_gradients(self):
        config = make_config(grad_accum_steps=2)
        session = make_session(config)
        result = session.step_fn(session, 0)
        assert result.loss > 0
        assert result.grad_norm > 0
        assert result.dataset_tokens is None
        assert result.dataset_losses is None
        assert all(p.grad is not None for p in session.model.parameters())

    def test_reads_from_the_dataloader_when_present(self):
        config = make_config()
        batches = [
            {
                "input_ids": torch.zeros(2, 4, dtype=torch.long),
                "labels": torch.zeros(2, 4, dtype=torch.long),
            }
        ]
        session = make_session(config, data=DataPipeline(dataloader=batches))
        result = session.step_fn(session, 0)
        assert result.loss > 0

    def test_group_ids_reach_the_model_when_the_batch_has_them(self):
        """A batch's ``attention_group_ids`` reach the model; a batch without them adds none."""
        seen: list[dict[str, Any]] = []

        class GroupAwareModel(TinyTextModel):
            def forward(self, input_ids, doc_ids=None, **kwargs):
                seen.append(kwargs)
                return super().forward(input_ids, doc_ids)

        plain = {
            "input_ids": torch.zeros(2, 4, dtype=torch.long),
            "labels": torch.zeros(2, 4, dtype=torch.long),
        }
        groups = torch.tensor([[0, 0, -1, -1], [-1, 1, 1, -1]])
        session = make_session(
            make_config(grad_accum_steps=2),
            model=GroupAwareModel(),
            data=DataPipeline(dataloader=[{**plain, "attention_group_ids": groups}, plain]),
        )
        session.step_fn(session, 0)
        assert [set(kwargs) for kwargs in seen] == [{"attention_group_ids"}, set()]
        assert torch.equal(seen[0]["attention_group_ids"], groups)


class TestAutocastFallback:
    """``TrainingSession.autocast_dtype`` puts the step body's forward under ``torch.autocast``."""

    @pytest.mark.parametrize(
        ("autocast_dtype", "expected"), [(None, torch.float32), (torch.bfloat16, torch.bfloat16)]
    )
    def test_text_step_forward(
        self, autocast_dtype: torch.dtype | None, expected: torch.dtype
    ) -> None:
        session = make_session(make_config(), autocast_dtype=autocast_dtype)
        seen: list[torch.dtype] = []
        session.model.out.register_forward_hook(lambda _m, _i, out: seen.append(out.dtype))
        session.step_fn(session, 0)
        assert seen == [expected]
        for p in session.model.parameters():
            assert p.dtype == torch.float32
            assert p.grad is not None and p.grad.dtype == torch.float32

    def test_vlm_step_forward(self) -> None:
        model = TinyVlmModel()
        batch = {
            "pixel_values": torch.zeros(2, 3, 4, 4),
            "input_ids": torch.zeros(2, 4, dtype=torch.long),
            "labels": torch.zeros(2, 4, dtype=torch.long),
        }
        session = make_session(
            make_config(),
            model=model,
            data=DataPipeline(dataloader=[batch]),
            step_fn=vlm_step,
            autocast_dtype=torch.bfloat16,
        )
        seen: list[torch.dtype] = []
        model.proj.register_forward_hook(lambda _m, _i, out: seen.append(out.dtype))
        session.step_fn(session, 0)
        assert seen == [torch.bfloat16]

    def test_pipeline_schedule_runs_under_autocast(self, monkeypatch: pytest.MonkeyPatch) -> None:
        enabled: list[bool] = []

        class Schedule(FakeSchedule):
            def step(self, *args: Any, **kwargs: Any) -> None:
                enabled.append(torch.is_autocast_enabled("cpu"))
                super().step(*args, **kwargs)

        session, _ = TestPipelineStep()._session(monkeypatch, rank=0, size=2, sched=Schedule())
        session.autocast_dtype = torch.bfloat16
        session.step_fn(session, 0)
        assert enabled == [True]

    def test_context(self) -> None:
        with make_session(make_config(), autocast_dtype=torch.bfloat16).autocast():
            assert torch.is_autocast_enabled("cpu")
            assert torch.get_autocast_dtype("cpu") == torch.bfloat16
        with make_session(make_config()).autocast():
            assert not torch.is_autocast_enabled("cpu")


class TestVlmTextTokenGuard:
    def test_missing_count_is_loud(self, tiny_vlm_configs):
        from kempnerforge.training.loop import StepResult, _log_periodic_metrics

        mc, vision, adapter, vlm = tiny_vlm_configs
        config = JobConfig(
            model=mc,
            train=TrainConfig(batch_size=1, seq_len=64, max_steps=1),
            vision_encoder=vision,
            adapter=adapter,
            vlm=vlm,
        )
        session = make_session(make_config())
        session.config = config
        with pytest.raises(RuntimeError, match="no text-token count"):
            _log_periodic_metrics(session, StepResult(loss=1.0, grad_norm=0.1), 1)


class TestCheckpointExtra:
    def test_only_the_plugins_list_without_phases_or_run_ids(self):
        assert checkpoint_extra(make_config(), 5, PhaseState()) == {"plugins": []}

    def test_records_a_copy_of_the_plugins_list(self):
        config = make_config()
        config.plugins = ["pkg.components"]
        extra = checkpoint_extra(config, 5, PhaseState())
        assert extra["plugins"] == ["pkg.components"]
        assert extra["plugins"] is not config.plugins

    def test_includes_phase_index_when_phases_configured(self):
        phases = PhaseState(phases=[TrainingPhase(start_step=1)], next_idx=1)
        assert checkpoint_extra(make_config(), 5, phases) == {"phase_idx": 1, "plugins": []}

    def test_includes_a_nonzero_nan_count(self):
        extra = checkpoint_extra(make_config(), 5, PhaseState(), consecutive_nans=2)
        assert extra == {"plugins": [], "consecutive_nans": 2}

    def test_a_zero_nan_count_adds_nothing(self):
        extra = checkpoint_extra(make_config(), 5, PhaseState(), consecutive_nans=0)
        assert extra == {"plugins": []}

    def test_includes_a_nonzero_rollback_count(self):
        extra = checkpoint_extra(make_config(), 5, PhaseState(), nan_rollbacks=2)
        assert extra == {"plugins": [], "nan_rollbacks": 2}

    def test_a_zero_rollback_count_adds_nothing(self):
        extra = checkpoint_extra(make_config(), 5, PhaseState(), nan_rollbacks=0)
        assert extra == {"plugins": []}

    def test_includes_metrics_run_ids(self):
        config = make_config()
        config.metrics.wandb_run_id = "wid"
        config.metrics.mlflow_run_id = "mid"
        extra = checkpoint_extra(config, 5, PhaseState())
        assert extra == {"wandb_run_id": "wid", "mlflow_run_id": "mid", "plugins": []}

    def test_includes_vlm_freeze_metadata(self, tiny_vlm_configs):
        mc, vision, adapter, vlm = tiny_vlm_configs
        config = JobConfig(
            model=mc,
            train=TrainConfig(batch_size=1, seq_len=64, max_steps=1),
            vision_encoder=vision,
            adapter=adapter,
            vlm=vlm,
        )
        assert "vlm_freeze" in checkpoint_extra(config, 3, PhaseState())

    def test_vlm_freeze_metadata_takes_a_parameter_pattern(self, tiny_vlm_configs):
        """A pattern the build applies goes into the metadata written after every step."""
        from kempnerforge.config.vlm import FreezeSpec, VLMConfig

        mc, vision, adapter, _ = tiny_vlm_configs
        freeze = [FreezeSpec("transformer"), FreezeSpec("transformer.layers.1.*", False)]
        config = JobConfig(
            model=mc,
            train=TrainConfig(batch_size=1, seq_len=64, max_steps=1),
            vision_encoder=vision,
            adapter=adapter,
            vlm=VLMConfig(max_text_len=32, freeze=freeze),
        )
        meta = checkpoint_extra(config, 3, PhaseState())["vlm_freeze"]
        assert {"module": "transformer.layers.1.*", "frozen": False} in meta


def _mixture_pipeline() -> DataPipeline:
    return DataPipeline(
        mixture_dataset=FakeMixtureDataset(["a", "b"]),  # type: ignore[arg-type]
        mixture_sampler=FakeMixtureSampler(),  # type: ignore[arg-type]
        mixture_weights={"a": 1.0, "b": 3.0},
    )


class TestPhaseState:
    def test_no_phases_configured(self):
        state = build_phase_state(make_config(), DataPipeline(), step=0)
        assert state.phases == []
        assert state.next_idx == 0
        assert state.lr_scale == 1.0

    def test_phases_are_ordered_by_start_step(self):
        config = make_config()
        config.data = DataConfig(phases=[TrainingPhase(start_step=2), TrainingPhase(start_step=10)])
        state = build_phase_state(config, DataPipeline(), step=0)
        assert [p.start_step for p in state.phases] == [2, 10]

    def test_legacy_anneal_fields_become_one_phase(self):
        config = make_config()
        config.data = DataConfig(anneal_start_step=7, anneal_weights={"a": 2.0})
        state = build_phase_state(config, DataPipeline(), step=0)
        assert len(state.phases) == 1
        assert state.phases[0].start_step == 7
        assert state.phases[0].dataset_weights == {"a": 2.0}

    def test_original_weights_recorded_from_mixture(self):
        config = make_config()
        data = _mixture_pipeline()
        state = build_phase_state(config, data, step=0)
        assert state.original_weights == {"a": 1.0, "b": 3.0}

    def test_resume_re_derives_the_active_phase(self):
        config = make_config()
        config.data = DataConfig(
            phases=[
                TrainingPhase(start_step=5, dataset_weights={"a": 9.0}, lr_scale=0.5),
                TrainingPhase(start_step=50, dataset_weights={"a": 1.0}),
            ]
        )
        data = _mixture_pipeline()
        state = build_phase_state(config, data, step=10)
        assert state.next_idx == 1
        assert state.lr_scale == 0.5
        assert data.mixture_sampler.calls[-1][0] == [9.0, 3.0]  # type: ignore[union-attr]

    def test_every_phase_is_checked_against_the_sampler(self):
        """A resume at step 10 checks the phase it re-enters and the one after it."""
        config = make_config()
        config.data = DataConfig(
            phases=[
                TrainingPhase(start_step=5, dataset_weights={"a": 9.0}),
                TrainingPhase(start_step=50, dataset_weights={"b": 0.0}),
            ]
        )
        data = _mixture_pipeline()
        build_phase_state(config, data, step=10)
        assert data.mixture_sampler.checked == [[9.0, 3.0], [1.0, 0.0]]  # type: ignore[union-attr]

    def test_without_a_mixture_a_resume_re_derives_the_active_lr_scale(self):
        config = make_config()
        config.data = DataConfig(
            phases=[
                TrainingPhase(start_step=5, lr_scale=0.5),
                TrainingPhase(start_step=50, lr_scale=0.1),
            ]
        )
        state = build_phase_state(config, DataPipeline(), step=10)
        assert state.next_idx == 1
        assert state.lr_scale == 0.5


class TestAdvancePhases:
    def test_without_a_mixture_a_phase_sets_its_lr_scale_and_keeps_the_iterator(self):
        """The phase becomes active, and ``advance_phases`` returns False: no weights changed,
        so the caller keeps its data iterator."""
        state = PhaseState(phases=[TrainingPhase(start_step=1, lr_scale=0.5)])
        assert advance_phases(state, DataPipeline(), 5) is False
        assert state.next_idx == 1
        assert state.lr_scale == 0.5

    def test_fires_once_then_stays_put(self):
        data = _mixture_pipeline()
        state = build_phase_state(
            _config_with_phases([TrainingPhase(start_step=2, lr_scale=0.25)]), data, step=0
        )
        assert advance_phases(state, data, 1) is False
        assert advance_phases(state, data, 2) is True
        assert state.lr_scale == 0.25
        assert state.next_idx == 1
        assert advance_phases(state, data, 3) is False

    def test_catches_up_across_skipped_phases(self):
        data = _mixture_pipeline()
        state = build_phase_state(
            _config_with_phases(
                [
                    TrainingPhase(start_step=2, lr_scale=0.5),
                    TrainingPhase(start_step=3, lr_scale=0.1),
                ]
            ),
            data,
            step=0,
        )
        assert advance_phases(state, data, 4) is True
        assert state.next_idx == 2
        assert state.lr_scale == 0.1


def _config_with_phases(phases: list[TrainingPhase]) -> JobConfig:
    config = make_config()
    config.data = DataConfig(phases=phases)
    return config


class TestRunTrainingLoop:
    def test_runs_to_max_steps_and_accounts_tokens(self):
        config = make_config(max_steps=4)
        session = make_session(config)
        step, tokens_seen = run_training_loop(session)
        assert step == 4
        assert tokens_seen == 4 * config.train.batch_size * config.train.seq_len

    def test_saves_on_the_interval_and_drains_at_the_end(self):
        config = make_config(max_steps=4)
        config.checkpoint.interval = 2
        session = make_session(config)
        run_training_loop(session)
        ckpt: FakeCheckpointManager = session.checkpointer  # type: ignore[assignment]
        assert ckpt.saved_steps == [2, 4]
        assert ckpt.waits == 1

    def test_final_step_is_saved_when_off_schedule(self):
        config = make_config(max_steps=3)
        config.checkpoint.interval = 2
        session = make_session(config)
        run_training_loop(session)
        ckpt: FakeCheckpointManager = session.checkpointer  # type: ignore[assignment]
        assert ckpt.saved_steps == [2, 3]

    def test_initial_weights_saved_inside_a_dynamic_window(self):
        config = make_config(max_steps=1)
        config.checkpoint.dyn_ckpt_window = DynamicCheckpointWindow(start=0, stop=8)
        session = make_session(config)
        run_training_loop(session)
        ckpt: FakeCheckpointManager = session.checkpointer  # type: ignore[assignment]
        assert ckpt.saved_steps[0] == 0

    def test_resume_skips_the_initial_save(self):
        config = make_config(max_steps=3)
        config.checkpoint.dyn_ckpt_window = DynamicCheckpointWindow(start=0, stop=8)
        session = make_session(config)
        run_training_loop(session, step=2, tokens_seen=99)
        ckpt: FakeCheckpointManager = session.checkpointer  # type: ignore[assignment]
        assert 0 not in ckpt.saved_steps

    def test_a_resume_from_step_0_does_not_save_it_again(self, monkeypatch, caplog):
        """The run loaded step 0, which a second save would rewrite in place (#319); the
        window's later steps are still saved, each with its hook."""
        import logging

        config = make_config(max_steps=2)
        config.checkpoint.dyn_ckpt_window = DynamicCheckpointWindow(start=0, stop=8)
        ckpt = FakeCheckpointManager()
        ckpt.resumed_step = 0
        hook = RecordingHook()
        session = make_session(config, checkpointer=ckpt, hooks=HookRunner([hook]))
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        with caplog.at_level(logging.INFO, logger="kempnerforge"):
            run_training_loop(session, step=0)
        assert ckpt.saved_steps == [1, 2]
        assert hook.saves == [1, 2]
        skips = [r.getMessage() for r in caplog.records if "step 0 again" in r.getMessage()]
        assert skips == [
            "Not saving step 0 again: the run resumed from step_0, and a second save would "
            "rewrite its shards in place"
        ]

    def test_resume_continues_the_token_count(self):
        config = make_config(max_steps=3)
        session = make_session(config)
        step, tokens_seen = run_training_loop(session, step=2, tokens_seen=1000)
        assert step == 3
        assert tokens_seen == 1000 + config.train.batch_size * config.train.seq_len

    def test_nan_rollback_stops_without_a_final_save(self):
        config = make_config(max_steps=10)
        session = make_session(
            config,
            loss_fn=lambda logits, labels: logits.sum() * float("nan"),
            nan_detector=NaNDetector(action="warn", max_consecutive=3),
        )
        step, _ = run_training_loop(session)
        ckpt: FakeCheckpointManager = session.checkpointer  # type: ignore[assignment]
        assert step == 2
        assert ckpt.saves == []
        assert ckpt.waits == 1

    def test_nan_stop_says_the_rollback_is_manual(self, monkeypatch, caplog):
        """The stop's error gives the manual rollback, and the loop reads the new name."""
        import logging
        import warnings

        config = make_config(max_steps=10)
        session = make_session(
            config,
            loss_fn=lambda logits, labels: logits.sum() * float("nan"),
            nan_detector=NaNDetector(action="warn", max_consecutive=3),
        )
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        with (
            caplog.at_level(logging.ERROR, logger="kempnerforge"),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            run_training_loop(session)
        errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
        assert len(errors) == 1
        assert "Too many consecutive NaNs at step 2" in errors[0]
        assert "Nothing rolls back on its own" in errors[0]
        assert "checkpoint.load_path" in errors[0]
        assert not [w for w in caught if "should_rollback" in str(w.message)]

    def test_a_finite_loss_with_nan_gradients_skips_the_step(self):
        """NaN gradients under a finite loss never reach the optimizer."""

        def loss_fn(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            logits.register_hook(lambda grad: torch.full_like(grad, float("nan")))
            return logits.float().mean()

        config = make_config(max_steps=10)
        session = make_session(
            config, loss_fn=loss_fn, nan_detector=NaNDetector(action="warn", max_consecutive=3)
        )
        before = [p.detach().clone() for p in session.model.parameters()]
        step, _ = run_training_loop(session)
        assert step == 2
        assert session.nan_detector.state.total_nans == 3
        for old, new in zip(before, session.model.parameters(), strict=True):
            assert torch.equal(old, new)

    def test_shutdown_writes_an_emergency_checkpoint_and_leaves_the_handler_armed(self):
        config = make_config(max_steps=10)
        config.checkpoint.interval = 100
        handler = FakeShutdownHandler(after_steps=2)
        session = make_session(config, shutdown_handler=handler)
        step, _ = run_training_loop(session)
        ckpt: FakeCheckpointManager = session.checkpointer  # type: ignore[assignment]
        assert step == 2
        assert ckpt.saved_steps == [2]
        assert handler.finished is False
        assert ckpt.waits == 1

    def test_shutdown_on_a_scheduled_step_saves_it_once(self):
        """The scheduled save at step 2, with its save hook, is the emergency checkpoint."""
        config = make_config(max_steps=10)
        config.checkpoint.interval = 2
        ckpt = FakeCheckpointManager()
        handler = FakeShutdownHandler(after_steps=2)
        hook = RecordingHook()
        session = make_session(
            config, checkpointer=ckpt, shutdown_handler=handler, hooks=HookRunner([hook])
        )
        step, _ = run_training_loop(session)
        assert step == 2
        assert ckpt.saved_steps == [2]
        assert hook.saves == [2]
        assert handler.finished is False
        assert ckpt.waits == 2

    def test_every_wait_runs_while_the_shutdown_watchdog_is_armed(self, monkeypatch):
        """Neither the scheduled save's wait nor the final flush runs after ``finish()``."""
        config = make_config(max_steps=10)
        config.checkpoint.interval = 2
        ckpt = FakeCheckpointManager()
        handler = FakeShutdownHandler(after_steps=2)
        finished_at_wait: list[bool] = []
        real_wait = ckpt.wait

        def wait() -> None:
            finished_at_wait.append(handler.finished)
            real_wait()

        monkeypatch.setattr(ckpt, "wait", wait)
        session = make_session(config, checkpointer=ckpt, shutdown_handler=handler)
        run_training_loop(session)
        assert finished_at_wait == [False, False]
        assert handler.finished is False

    def test_shutdown_after_a_scheduled_save_still_saves_its_own_step(self):
        """Step 2 is saved on the schedule; a shutdown at step 3 must still save step 3."""
        config = make_config(max_steps=10)
        config.checkpoint.interval = 2
        ckpt = FakeCheckpointManager()
        handler = FakeShutdownHandler(after_steps=3)
        session = make_session(config, checkpointer=ckpt, shutdown_handler=handler)
        step, _ = run_training_loop(session)
        assert step == 3
        assert ckpt.saved_steps == [2, 3]
        assert handler.finished is False

    @pytest.mark.parametrize(
        "after_steps,expected",
        [(6, [0, 1, 2, 4, 6]), (1, [0, 1])],
        ids=["at-step-6", "at-step-1"],
    )
    def test_shutdown_inside_a_dynamic_window_saves_each_step_once(self, after_steps, expected):
        """Inside the window milestones decide: step 1 is saved once and step 6 is still saved."""
        config = make_config(max_steps=10)
        config.checkpoint.interval = 2
        config.checkpoint.dyn_ckpt_window = DynamicCheckpointWindow(start=0, stop=8)
        ckpt = FakeCheckpointManager()
        handler = FakeShutdownHandler(after_steps=after_steps)
        session = make_session(config, checkpointer=ckpt, shutdown_handler=handler)
        step, _ = run_training_loop(session)
        assert step == after_steps
        assert ckpt.saved_steps == expected
        assert handler.finished is False

    @pytest.mark.parametrize("mode", ["disabled", "async", "async_with_pinned_mem"])
    def test_shutdown_on_a_scheduled_step_commits_that_one_save(self, monkeypatch, tmp_path, mode):
        """The real manager saves the step once and has committed it when the loop returns."""
        from kempnerforge.checkpoint.manager import CheckpointManager
        from kempnerforge.config.checkpoint import AsyncCheckpointMode

        config = make_config(max_steps=10)
        config.checkpoint.dir = str(tmp_path)
        config.checkpoint.interval = 2
        config.checkpoint.async_mode = AsyncCheckpointMode(mode)
        session = make_session(config, shutdown_handler=FakeShutdownHandler(after_steps=2))
        mgr = CheckpointManager(config.checkpoint, session.model, session.optimizer)
        saved: list[int] = []
        real_save = mgr.save

        def counting_save(step: int, **kwargs: Any) -> None:
            saved.append(step)
            real_save(step, **kwargs)

        monkeypatch.setattr(mgr, "save", counting_save)
        session.checkpointer = mgr
        step, _ = run_training_loop(session)
        assert step == 2
        assert saved == [2]
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_2").resolve()
        assert (tmp_path / "step_2" / ".metadata").is_file()

    def test_the_signal_handlers_are_reinstalled_at_every_step(self):
        """A compile can replace them below Python (#448); a skipped step reinstalls too."""
        config = make_config(max_steps=4)
        handler = FakeShutdownHandler()
        session = make_session(config, shutdown_handler=handler, step_fn=_nan_on({1}))
        run_training_loop(session)
        assert handler.reinstalls == 4

    def test_hooks_fire_for_every_step_and_save(self):
        config = make_config(max_steps=4)
        config.checkpoint.interval = 2
        hook = RecordingHook()
        session = make_session(config, hooks=HookRunner([hook]))
        run_training_loop(session)
        assert hook.begins == 1
        assert hook.steps == [1, 2, 3, 4]
        assert hook.saves == [2, 4]

    def test_exception_path_runs_no_collectives(self):
        config = make_config(max_steps=4)

        def boom(_session, step):
            raise RuntimeError("step blew up")

        session = make_session(config, step_fn=boom)
        with pytest.raises(RuntimeError, match="step blew up"):
            run_training_loop(session)
        ckpt: FakeCheckpointManager = session.checkpointer  # type: ignore[assignment]
        assert ckpt.waits == 0
        assert ckpt.saves == []

    def test_profiler_is_stopped_even_when_a_step_raises(self):
        class FakeProfiler:
            def __init__(self) -> None:
                self.started = self.stopped = 0

            def start(self) -> None:
                self.started += 1

            def stop(self) -> None:
                self.stopped += 1

            def step(self) -> None:
                pass

        prof = FakeProfiler()
        session = make_session(
            make_config(max_steps=4),
            step_fn=lambda _s, _i: (_ for _ in ()).throw(RuntimeError("boom")),
            profiler=prof,
            runtime=dataclasses.replace(_runtime(), rank=1),
        )
        with pytest.raises(RuntimeError, match="boom"):
            run_training_loop(session)
        assert (prof.started, prof.stopped) == (1, 1)

    def test_phase_lr_scale_multiplies_the_scheduled_lr(self):
        config = make_config(max_steps=1)
        session = make_session(config, phases=PhaseState(lr_scale=0.5))
        run_training_loop(session)
        assert session.optimizer.param_groups[0]["lr"] == pytest.approx(0.025)

    def test_metrics_and_hooks_get_the_lr_the_step_applied(self, monkeypatch):
        """Step k runs at the scheduler's factor for k - 1, which ``train/lr`` and
        ``StepContext.lr`` report, not the rate the next step will use."""
        model = TinyTextModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, s / 10))
        applied: list[float] = []

        def step_fn(session: TrainingSession, step: int):
            applied.append(session.optimizer.param_groups[0]["lr"])
            return text_step(session, step)

        hook = RecordingHook()
        session = make_session(
            make_config(max_steps=3),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step_fn=step_fn,
            hooks=HookRunner([hook]),
        )
        session.tracker.metrics_config.log_interval = 1
        logged: list[float] = []
        log_step = session.tracker._log_step
        monkeypatch.setattr(
            session.tracker, "_log_step", lambda s, m: (logged.append(m.lr), log_step(s, m))[1]
        )
        run_training_loop(session)
        assert applied == pytest.approx([0.0, 0.005, 0.01])
        assert hook.lrs == pytest.approx(applied)
        assert logged == pytest.approx(applied)


class TestNanSkippedStep:
    """A step skipped for a non-finite loss still crosses the step boundary.

    It skips the optimizer update, but the LR schedule, the step-keyed
    transitions and the shutdown check move with the step counter as on a
    finite step.
    """

    def test_lr_schedule_stays_on_the_step_counter(self):
        config = make_config(max_steps=6)
        hook = RecordingHook()
        session = make_session(config, step_fn=_nan_on({1, 3}), hooks=HookRunner([hook]))
        session.scheduler = torch.optim.lr_scheduler.LambdaLR(
            session.optimizer, lambda s: 1.0 / (1 + s)
        )
        step, _ = run_training_loop(session)
        assert step == 6
        assert session.scheduler.last_epoch == 6
        assert hook.steps == [1, 3, 5, 6]
        assert hook.lrs == pytest.approx([0.05 / s for s in hook.steps])

    def test_nan_stop_leaves_the_schedule_on_the_returned_step(self):
        config = make_config(max_steps=10)
        session = make_session(
            config,
            step_fn=_nan_on(set(range(10))),
            nan_detector=NaNDetector(action="warn", max_consecutive=3),
        )
        step, _ = run_training_loop(session)
        assert step == 2
        assert session.scheduler.last_epoch == 2

    def test_skipped_step_adds_no_tokens(self):
        """``tokens_seen`` counts the two steps that updated the model, not the skipped one."""
        config = make_config(max_steps=3)
        step, tokens_seen = run_training_loop(make_session(config, step_fn=_nan_on({1})))
        assert step == 3
        assert tokens_seen == 2 * config.train.batch_size * config.train.seq_len

    def test_skipped_step_runs_no_eval_nccl_check_profiler_step_or_metrics(self, monkeypatch):
        """Step 2 is due for eval and the NCCL check but is skipped, so only step 1's work runs."""
        import kempnerforge.training.loop as loop
        from kempnerforge.config.eval import EvalConfig

        calls: list[str] = []
        monkeypatch.setattr(loop, "run_eval", lambda *a, **k: calls.append("eval") or {})
        monkeypatch.setattr(loop, "check_nccl_health", lambda: calls.append("nccl") or True)

        class RecordingProfiler:
            def start(self) -> None:
                pass

            def stop(self) -> None:
                pass

            def step(self) -> None:
                calls.append("profiler")

        config = make_config(max_steps=2)
        config.eval = EvalConfig(enabled=True, interval=2, steps=1, dataset_path="/x")
        config.train.nccl_health_check_interval = 2
        session = make_session(
            config,
            step_fn=_nan_on({1}),
            eval_dataloader=["BATCH"],
            profiler=RecordingProfiler(),
            runtime=dataclasses.replace(_runtime(), rank=1),
        )
        logged: list[int] = []
        end_step = session.tracker.end_step
        monkeypatch.setattr(
            session.tracker, "end_step", lambda **kw: logged.append(kw["step"]) or end_step(**kw)
        )
        run_training_loop(session)
        assert calls == ["profiler"]
        assert logged == [1]

    def test_skipped_last_step_makes_no_final_save(self):
        """A run whose last step is skipped is not a clean finish, so it writes no final save."""
        config = make_config(max_steps=3)
        config.checkpoint.interval = 100
        ckpt = FakeCheckpointManager()
        step, _ = run_training_loop(make_session(config, checkpointer=ckpt, step_fn=_nan_on({2})))
        assert step == 3
        assert ckpt.saves == []

    def test_phase_lr_scale_applies_to_the_next_steps_lr(self):
        config = make_config(max_steps=1)
        session = make_session(config, phases=PhaseState(lr_scale=0.5), step_fn=_nan_on({0}))
        run_training_loop(session)
        assert session.optimizer.param_groups[0]["lr"] == pytest.approx(0.025)

    def _phase_session(self, phase: TrainingPhase, **overrides: Any) -> TrainingSession:
        """A two-step mixture run with one data phase; ``overrides`` go to ``make_session``."""
        data = _mixture_pipeline()
        data.dataloader = [
            {
                "input_ids": torch.zeros(2, 4, dtype=torch.long),
                "labels": torch.zeros(2, 4, dtype=torch.long),
            }
        ]
        config = make_config(max_steps=2)
        config.data = DataConfig(phases=[phase])
        phases = build_phase_state(config, data, step=0)
        return make_session(config, data=data, phases=phases, **overrides)

    def test_phase_due_on_a_skipped_step_fires_on_it(self, monkeypatch):
        """Step 2 is reached by a NaN step and is the last one, so only that step can fire it."""
        session = self._phase_session(
            TrainingPhase(start_step=2, dataset_weights={"a": 5.0}, lr_scale=0.5),
            step_fn=_nan_on({1}),
        )
        resets: list[int] = []
        reset = session.batches.reset
        monkeypatch.setattr(session.batches, "reset", lambda: resets.append(1) or reset())
        run_training_loop(session)
        assert session.phases.next_idx == 1
        assert session.phases.lr_scale == 0.5
        assert session.data.mixture_sampler.calls == [([5.0, 3.0], 1.0)]
        assert resets == [1]

    def test_a_phase_reached_by_a_skipped_step_scales_the_lr_from_the_same_update(self):
        """The phase's ``lr_scale`` first applies to step 2's update, as in an all-finite run."""

        def lr_at_each_step(nan_steps: set[int]) -> list[float]:
            lrs: list[float] = []
            body = _nan_on(nan_steps)

            def step_fn(session: TrainingSession, step: int):
                lrs.append(session.optimizer.param_groups[0]["lr"])
                return body(session, step)

            session = self._phase_session(
                TrainingPhase(start_step=2, dataset_weights={"a": 5.0}, lr_scale=0.5),
                step_fn=step_fn,
            )
            session.config.train.max_steps = 4
            run_training_loop(session)
            return lrs

        finite = lr_at_each_step(set())
        assert finite == pytest.approx([0.05, 0.05, 0.025, 0.025])
        assert lr_at_each_step({1}) == finite

    def test_shutdown_is_acted_on_at_the_skipped_step(self):
        """A pending shutdown is acted on at the first NaN step, not after the NaN run."""
        config = make_config(max_steps=10)
        ckpt = FakeCheckpointManager()
        handler = FakeShutdownHandler(after_steps=1)
        session = make_session(
            config,
            loss_fn=lambda logits, labels: logits.sum() * float("nan"),
            nan_detector=NaNDetector(action="warn", max_consecutive=3),
            checkpointer=ckpt,
            shutdown_handler=handler,
        )
        step, _ = run_training_loop(session)
        assert step == 1
        assert handler.checks == 1
        assert ckpt.saved_steps == [1]
        assert handler.finished is False
        assert ckpt.waits == 1

    def test_shutdown_on_a_skipped_scheduled_step_saves_it_once(self, monkeypatch):
        """The schedule skips a NaN step's save, so the emergency save is its only one."""
        config = make_config(max_steps=10)
        config.checkpoint.interval = 2
        ckpt = FakeCheckpointManager()
        handler = FakeShutdownHandler(after_steps=2)
        session = make_session(
            config, checkpointer=ckpt, shutdown_handler=handler, step_fn=_nan_on({1})
        )
        epochs: list[int] = []
        real_save = ckpt.save

        def save(step: int, **kwargs: Any) -> None:
            epochs.append(kwargs["scheduler"].last_epoch)
            real_save(step, **kwargs)

        monkeypatch.setattr(ckpt, "save", save)
        step, tokens_seen = run_training_loop(session)
        assert step == 2
        assert ckpt.saves == [(2, tokens_seen, {"plugins": [], "consecutive_nans": 1})]
        assert ckpt.waits == 1
        assert epochs == [2]
        assert handler.finished is False

    def test_nan_stop_is_not_saved_even_with_a_shutdown_pending(self):
        """The NaN that trips the stop ends the run before the shutdown check: no save."""
        config = make_config(max_steps=10)
        ckpt = FakeCheckpointManager()
        handler = FakeShutdownHandler(after_steps=2)
        session = make_session(
            config,
            loss_fn=lambda logits, labels: logits.sum() * float("nan"),
            nan_detector=NaNDetector(action="warn", max_consecutive=2),
            checkpointer=ckpt,
            shutdown_handler=handler,
        )
        step, _ = run_training_loop(session)
        assert step == 1
        assert handler.checks == 1
        assert ckpt.saves == []
        assert handler.finished is False

    def test_emergency_checkpoint_records_the_phase_the_skipped_step_entered(self, monkeypatch):
        """It also saves the dataloader and the NaN count, so the resume continues from both."""
        ckpt = FakeCheckpointManager()
        session = self._phase_session(
            TrainingPhase(start_step=2, dataset_weights={"a": 5.0}),
            checkpointer=ckpt,
            shutdown_handler=FakeShutdownHandler(after_steps=2),
            step_fn=_nan_on({1}),
        )
        loaders: list = []
        real_save = ckpt.save

        def save(step: int, **kwargs: Any) -> None:
            loaders.append(kwargs.get("dataloader"))
            real_save(step, **kwargs)

        monkeypatch.setattr(ckpt, "save", save)
        step, tokens_seen = run_training_loop(session)
        assert step == 2
        extra = {"phase_idx": 1, "plugins": [], "consecutive_nans": 1}
        assert ckpt.saves == [(2, tokens_seen, extra)]
        assert loaders == [session.data.dataloader]
        assert loaders[0] is not None

    def test_resume_from_its_emergency_checkpoint_matches_an_uninterrupted_run(self, tmp_path):
        """The real manager carries the skipped step's weights, schedule and RNG across."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        def run(ckpt_dir, shutdown_after=None, resume=False):
            config = make_config(max_steps=5)
            config.checkpoint.dir = str(ckpt_dir)
            config.checkpoint.interval = 100
            model = TinyTextModel()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0 / (1 + s))
            session = make_session(
                config,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step_fn=_nan_on({1}),
                shutdown_handler=FakeShutdownHandler(after_steps=shutdown_after),
            )
            session.checkpointer = CheckpointManager(config.checkpoint, model, optimizer)
            step, tokens_seen = 0, 0
            if resume:
                step, tokens_seen, _ = session.checkpointer.load(scheduler=scheduler)
            return session, run_training_loop(session, step=step, tokens_seen=tokens_seen)

        torch.manual_seed(0)
        full, full_end = run(tmp_path / "full")
        torch.manual_seed(0)
        _, stop_end = run(tmp_path / "split", shutdown_after=2)
        torch.manual_seed(1)
        resumed, resumed_end = run(tmp_path / "split", resume=True)
        assert stop_end[0] == 2
        assert resumed_end == full_end
        assert resumed.scheduler.last_epoch == full.scheduler.last_epoch == 5
        params = zip(full.model.parameters(), resumed.model.parameters(), strict=True)
        assert all(torch.equal(p, q) for p, q in params)

    def _keep_last_one(
        self, ckpt_dir, step_fn: StepFn, mode: str = "disabled"
    ) -> tuple[int, FakeShutdownHandler]:
        """Save every 2 steps with ``keep_last_n=1`` through the real manager; shut down at 4."""
        from kempnerforge.checkpoint.manager import CheckpointManager
        from kempnerforge.config.checkpoint import AsyncCheckpointMode

        config = make_config(max_steps=10)
        config.checkpoint.dir = str(ckpt_dir)
        config.checkpoint.interval = 2
        config.checkpoint.keep_last_n = 1
        config.checkpoint.async_mode = AsyncCheckpointMode(mode)
        handler = FakeShutdownHandler(after_steps=4)
        session = make_session(config, step_fn=step_fn, shutdown_handler=handler)
        session.checkpointer = CheckpointManager(
            config.checkpoint, session.model, session.optimizer
        )
        step, _ = run_training_loop(session)
        return step, handler

    @pytest.mark.parametrize("mode", ["disabled", "async", "async_with_pinned_mem"])
    def test_shutdown_after_a_bad_update_keeps_the_last_good_checkpoint(
        self, monkeypatch, caplog, tmp_path, mode
    ):
        """The update into step 3 writes NaN weights, so skipped step 4's shutdown saves nothing.

        Saved, those weights would become ``latest`` and, with ``keep_last_n=1``,
        prune step 2, so a resume would load NaN weights.
        """
        import logging

        from kempnerforge.checkpoint.manager import CheckpointManager

        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        with caplog.at_level(logging.ERROR, logger="kempnerforge"):
            step, handler = self._keep_last_one(tmp_path, _bad_update_on(2), mode)
        assert step == 4
        assert handler.finished is False
        assert sorted(d.name for d in tmp_path.glob("step_*")) == ["step_2"]
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_2").resolve()
        errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
        assert any("parameters are not finite" in m for m in errors)
        config = make_config()
        config.checkpoint.dir = str(tmp_path)
        resumed = TinyTextModel()
        mgr = CheckpointManager(
            config.checkpoint, resumed, torch.optim.SGD(resumed.parameters(), lr=0.05)
        )
        assert mgr.load()[0] == 2
        assert all(torch.isfinite(p).all() for p in resumed.parameters())

    def test_shutdown_on_a_skipped_step_with_finite_weights_still_saves_it(self, tmp_path):
        """A NaN loss alone leaves the weights finite, so skipped step 4 is saved as ``latest``."""
        step, handler = self._keep_last_one(tmp_path, _nan_on({3}))
        assert step == 4
        assert handler.finished is False
        assert (tmp_path / "step_4" / ".metadata").is_file()
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_4").resolve()

    def test_weights_are_checked_only_for_a_shutdown_on_a_skipped_step(self, monkeypatch):
        """The check is a collective pass over every weight, so no other step runs it."""
        import kempnerforge.training.loop as loop

        checks: list[int] = []

        def counting_check(model: nn.Module, device: torch.device) -> bool:
            checks.append(1)
            return True

        monkeypatch.setattr(loop, "params_are_finite", counting_check)

        def run(shutdown_after: int | None) -> tuple[list[int], int]:
            checks.clear()
            ckpt = FakeCheckpointManager()
            session = make_session(
                make_config(max_steps=4),
                checkpointer=ckpt,
                step_fn=_nan_on({1}),
                shutdown_handler=FakeShutdownHandler(after_steps=shutdown_after),
            )
            run_training_loop(session)
            return ckpt.saved_steps, len(checks)

        assert run(None) == ([4], 0)
        assert run(3) == ([3], 0)
        assert run(2) == ([2], 1)


def _stub_entry(
    monkeypatch, model: nn.Module, *, real_checkpoints: bool = False
) -> FakeCheckpointManager:
    """Replace every phase run_training builds so the orchestration runs on CPU.

    With ``real_checkpoints`` the checkpoint manager and the restore stay real, so the run
    saves into ``checkpoint.dir`` and resumes what it holds, and the fake goes unused.
    """
    import kempnerforge.training.entry as entry

    ckpt = FakeCheckpointManager()
    monkeypatch.setattr(entry, "setup_distributed", lambda _config: _runtime())
    monkeypatch.setattr(entry, "ShutdownHandler", lambda **_kw: FakeShutdownHandler())
    monkeypatch.setattr(entry, "build_model", lambda *_a, **_k: (model, None))
    monkeypatch.setattr(
        entry, "build_optimizer", lambda m, _c, **_k: torch.optim.SGD(m.parameters(), lr=0.05)
    )
    monkeypatch.setattr(
        entry,
        "build_scheduler",
        lambda o, _c, max_steps: torch.optim.lr_scheduler.LambdaLR(o, lambda _s: 1.0),
    )
    if not real_checkpoints:
        monkeypatch.setattr(entry, "build_checkpoint_manager", lambda *_a, **_k: ckpt)
        monkeypatch.setattr(entry, "restore_checkpoint", lambda *_a, **_k: (0, 0))
    monkeypatch.setattr(entry, "build_profiler", lambda *_a, **_k: None)
    monkeypatch.setattr(entry, "build_data_pipeline", lambda *_a, **_k: DataPipeline())
    monkeypatch.setattr(entry, "build_eval_dataloader", lambda *_a, **_k: None)
    monkeypatch.setattr(entry, "destroy_distributed", lambda: None)
    return ckpt


class TestRunTraining:
    def test_the_optimizer_is_built_with_the_modules_a_stage_unfreezes(self, monkeypatch):
        """The build froze the head and a stage unfreezes it, so run_training builds the
        optimizer while the head requires grad, then leaves it frozen for the first step."""
        import kempnerforge.training.entry as entry
        from kempnerforge.training.freeze import apply_freeze_specs
        from kempnerforge.training.loop import StepResult

        config = _head_config(max_steps=1)
        assert config.vlm is not None
        model = TinyVlmModel()
        apply_freeze_specs(model, config.vlm.freeze, config.vlm.module_patterns)
        _stub_entry(monkeypatch, model)
        seen: list = []

        def build_optimizer(m, _config, **_kwargs):
            seen.append([p.requires_grad for p in m.proj.parameters()])
            return torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.05)

        monkeypatch.setattr(entry, "build_optimizer", build_optimizer)
        entry.run_training(
            config, step_fn=lambda _s, _i: StepResult(loss=1.0, grad_norm=0.5, text_tokens=8)
        )
        assert seen == [[True, True]]
        assert not any(p.requires_grad for p in model.proj.parameters())

    def test_packed_vlm_batches_train_through_run_training(self, monkeypatch):
        """run_training drives vlm_step over packed rows with a real wrapper."""
        import kempnerforge.training.entry as entry
        from kempnerforge.data.vlm_dataset import pack_vlm_samples
        from kempnerforge.model.vlm import build_vlm_wrapper
        from kempnerforge.training.entry import run_training

        config = _vlm_config()
        config.data.pack_sequences = True
        config.train.max_steps = 2
        assert config.vision_encoder is not None and config.adapter is not None
        assert config.vlm is not None
        model = build_vlm_wrapper(config.model, config.vision_encoder, config.adapter, config.vlm)
        before = next(model.transformer.parameters()).detach().clone()

        def doc(text_len: int, seed: int) -> dict:
            gen = torch.Generator().manual_seed(seed)
            ids = torch.randint(0, 256, (text_len,), generator=gen)
            labels = torch.full((text_len,), -100, dtype=torch.long)
            labels[:-1] = ids[1:]
            return {
                "pixel_values": torch.randn(3, 16, 16, generator=gen),
                "input_ids": ids,
                "labels": labels,
                "text_len": torch.tensor(text_len),
            }

        batches = [
            pack_vlm_samples(
                [doc(10, 1), doc(20, 2), doc(6, 3)], seq_len=64, tokens_per_image=8, pad_id=0
            ),
            pack_vlm_samples([doc(30, 4), doc(24, 5)], seq_len=64, tokens_per_image=8, pad_id=0),
        ]
        assert [b["input_ids"].shape[0] for b in batches] == [1, 2]
        _stub_entry(monkeypatch, model)
        monkeypatch.setattr(
            entry, "build_data_pipeline", lambda *_a, **_k: DataPipeline(dataloader=batches)
        )
        run_training(config)
        assert not torch.equal(before, next(model.transformer.parameters()))

    def test_injected_data_fn_replaces_the_data_pipeline(self, monkeypatch):
        """A data_fn builds the pipeline in place of build_data_pipeline, with tokens_per_image."""
        import kempnerforge.training.entry as entry
        from kempnerforge.data.vlm_dataset import pack_vlm_samples
        from kempnerforge.model.vlm import build_vlm_wrapper, packed_tokens_per_image
        from kempnerforge.training.entry import run_training

        config = _vlm_config()
        config.data.pack_sequences = True
        config.train.max_steps = 2
        assert config.vision_encoder is not None and config.adapter is not None
        assert config.vlm is not None
        model = build_vlm_wrapper(config.model, config.vision_encoder, config.adapter, config.vlm)
        before = next(model.transformer.parameters()).detach().clone()
        tokens = packed_tokens_per_image(model)
        gen = torch.Generator().manual_seed(0)
        ids = torch.randint(0, 256, (12,), generator=gen)
        doc = {
            "pixel_values": torch.randn(3, 16, 16, generator=gen),
            "input_ids": ids,
            "labels": torch.cat([ids[1:], torch.tensor([-100])]),
            "text_len": torch.tensor(12),
        }
        batch = pack_vlm_samples([doc, doc], seq_len=64, tokens_per_image=tokens, pad_id=0)
        _stub_entry(monkeypatch, model)
        monkeypatch.setattr(
            entry, "build_data_pipeline", lambda *_a, **_k: pytest.fail("default pipeline built")
        )
        calls: list[tuple] = []

        def data_fn(cfg, runtime, *, tokens_per_image=None):
            calls.append((cfg, runtime.rank, tokens_per_image))
            return DataPipeline(dataloader=[batch, batch])

        run_training(config, data_fn=data_fn)
        assert calls == [(config, 0, tokens)]
        assert not torch.equal(before, next(model.transformer.parameters()))

    def test_a_saved_loader_position_reaches_an_injected_loader(self, monkeypatch):
        """The stashed loader state is loaded into data_fn's loader before its first batch."""
        from typing import cast

        import kempnerforge.training.entry as entry
        from kempnerforge.checkpoint.manager import CheckpointManager
        from kempnerforge.training.entry import run_training

        class Restoring(FakeCheckpointManager):
            """The manager's own apply_dataloader_state, with the report of what this one rank's
            loader can do with the position that it makes first."""

            _position_refusals = CheckpointManager._position_refusals

            def __init__(self) -> None:
                super().__init__()
                self._rank = 0
                self._pending_dataloader_state: dict | None = {"position": 7}
                self._pending_dataloader_warm_start = False
                self._pending_dataloader_carried = False
                self._pending_dataloader_missing = False

            def apply_dataloader_state(self, dataloader) -> None:
                CheckpointManager.apply_dataloader_state(cast(CheckpointManager, self), dataloader)

        _stub_entry(monkeypatch, nn.Linear(4, 4))
        ckpt = Restoring()
        monkeypatch.setattr(entry, "build_checkpoint_manager", lambda *_a, **_k: ckpt)

        class Loader:
            def __init__(self) -> None:
                self.loaded: list[dict] = []

            def load_state_dict(self, state: dict) -> None:
                self.loaded.append(state)

            def __iter__(self):
                raise RuntimeError(f"iterated after loading {self.loaded}")

        loader = Loader()
        config = _vlm_config()
        with pytest.raises(RuntimeError, match=r"iterated after loading \[\{'position': 7\}\]"):
            run_training(config, data_fn=lambda _c, _r, **_k: DataPipeline(dataloader=loader))
        assert loader.loaded == [{"position": 7}]
        assert ckpt._pending_dataloader_state is None

    @pytest.mark.parametrize("partition", [(1, 1), (0, 2)])
    def test_a_data_fn_with_another_partition_is_refused(self, monkeypatch, partition):
        """A builder whose dp_rank/dp_size differ from the mesh's is refused before training,
        through the ranks' agreement on the data build."""
        from kempnerforge.training.entry import run_training

        ckpt = _stub_entry(monkeypatch, nn.Linear(4, 4))
        rank, size = partition

        def data_fn(cfg, runtime, *, tokens_per_image=None):
            return DataPipeline(dp_rank=rank, dp_size=size)

        with pytest.raises(ValueError, match=rf"dp_rank={rank}, dp_size={size}, but") as refused:
            run_training(_vlm_config(), data_fn=data_fn)
        assert ckpt.agreements == [("Data pipeline build", refused.value)]

    def test_the_ranks_agree_on_the_data_build_before_its_loader_state_is_applied(
        self, monkeypatch
    ):
        """The saved loader position is applied only once every rank reported its build."""
        import kempnerforge.training.entry as entry
        from kempnerforge.training.entry import run_training

        class Applied(Exception):
            pass

        applied: list[tuple[object, list]] = []

        class Recording(FakeCheckpointManager):
            def apply_dataloader_state(self, dataloader) -> None:
                applied.append((dataloader, list(self.agreements)))
                raise Applied

        _stub_entry(monkeypatch, nn.Linear(4, 4))
        monkeypatch.setattr(entry, "build_checkpoint_manager", lambda *_a, **_k: Recording())
        loader = object()
        with pytest.raises(Applied):
            run_training(
                make_config(), data_fn=lambda _c, _r, **_k: DataPipeline(dataloader=loader)
            )
        assert applied == [(loader, [("Data pipeline build", None)])]

    def test_a_data_phase_the_built_sampler_refuses_fails_through_the_agreement(self, monkeypatch):
        """The builder's sampler refuses a later phase's weights; that refusal is this rank's
        outcome in the ranks' agreement on the data build."""
        from kempnerforge.training.entry import run_training

        ckpt = _stub_entry(monkeypatch, nn.Linear(4, 4))
        config = make_config()
        config.data = _tiny_phases()

        with pytest.raises(ValueError, match=r"^Data phase at step 50: Sub-dataset 'tiny'") as no:
            run_training(config, data_fn=lambda _c, _r, **_k: _web_and_tiny(0))
        assert ckpt.agreements == [("Data pipeline build", no.value)]

    def test_defaults_to_the_registry_selected_step_body(self, monkeypatch):
        from kempnerforge.training.entry import run_training

        model = TinyTextModel()
        before = model.out.weight.detach().clone()
        _stub_entry(monkeypatch, model)
        run_training(make_config(max_steps=2))
        assert not torch.equal(before, model.out.weight)

    def test_injected_step_fn_replaces_the_default(self, monkeypatch):
        from kempnerforge.training.entry import run_training
        from kempnerforge.training.loop import StepResult

        model = TinyTextModel()
        before = model.out.weight.detach().clone()
        _stub_entry(monkeypatch, model)
        seen: list[int] = []

        def custom_step(_session, step):
            seen.append(step)
            return StepResult(loss=1.0, grad_norm=0.5)

        run_training(make_config(max_steps=3), step_fn=custom_step)
        assert seen == [0, 1, 2]
        assert torch.equal(before, model.out.weight)

    @pytest.mark.parametrize(
        ("train_kwargs", "expected"),
        [({}, ("warn", 10)), ({"nan_action": "skip", "nan_max_consecutive": 2}, ("skip", 2))],
        ids=["defaults", "configured"],
    )
    def test_the_nan_detector_follows_the_train_config(self, monkeypatch, train_kwargs, expected):
        """Every step is NaN, so the run stops after ``nan_max_consecutive`` of them."""
        from kempnerforge.training.entry import run_training
        from kempnerforge.training.loop import StepResult

        _stub_entry(monkeypatch, TinyTextModel())
        seen: list[tuple[int, str, int]] = []

        def nan_step(session, step):
            seen.append((step, session.nan_detector.action, session.nan_detector.max_consecutive))
            return StepResult(loss=float("nan"), grad_norm=0.5)

        run_training(make_config(max_steps=20, **train_kwargs), step_fn=nan_step)
        assert seen == [(step, *expected) for step in range(expected[1])]

    def test_nan_action_raise_in_the_config_fails_the_run(self, monkeypatch):
        from kempnerforge.training.entry import run_training
        from kempnerforge.training.loop import StepResult

        _stub_entry(monkeypatch, TinyTextModel())
        with pytest.raises(RuntimeError, match="NaN/Inf loss at step 0"):
            run_training(
                make_config(max_steps=20, nan_action="raise"),
                step_fn=lambda _session, _step: StepResult(loss=float("nan"), grad_norm=0.5),
            )

    def test_a_resumed_run_counts_documents_on_from_the_checkpoint(self, monkeypatch):
        from kempnerforge.training.entry import run_training
        from kempnerforge.training.loop import StepResult

        ckpt = _stub_entry(monkeypatch, TinyTextModel())
        ckpt.restored_extra = {"documents_seen": 7}
        seen: list = []

        def counting_step(session, _step):
            seen.append(session.documents_seen)
            return StepResult(loss=1.0, grad_norm=0.5, documents=2)

        run_training(make_config(max_steps=2), step_fn=counting_step)
        assert seen == [7, 9]
        assert ckpt.saves[-1][2]["documents_seen"] == 11

    def test_teardown_is_cooperative_only_on_the_clean_path(self, monkeypatch):
        import kempnerforge.training.entry as entry
        from kempnerforge.training.entry import run_training
        from kempnerforge.training.loop import StepResult

        destroys: list[int] = []
        closes: list[int] = []

        class CountingTracker:
            def __init__(self, *_a, **_k) -> None:
                pass

            def init_backends(self, _config) -> None:
                pass

            def start_step(self) -> None:
                pass

            def end_step(self, **_kw):
                return None

            def log_eval(self, *_a) -> None:
                pass

            def tracking_entries(self) -> list:
                return []

            def checkpoint_fields(self, _step) -> dict:
                return {}

            def register_checkpoint(self, _step, _directory, _record) -> None:
                pass

            def close(self) -> None:
                closes.append(1)

        _stub_entry(monkeypatch, TinyTextModel())
        monkeypatch.setattr(entry, "MetricsTracker", CountingTracker)
        monkeypatch.setattr(entry, "destroy_distributed", lambda: destroys.append(1))

        def boom(_session, _step):
            raise RuntimeError("step blew up")

        with pytest.raises(RuntimeError, match="step blew up"):
            run_training(make_config(max_steps=2), step_fn=boom)
        assert destroys == []
        assert closes == [1]

        run_training(
            make_config(max_steps=2),
            step_fn=lambda _s, _i: StepResult(loss=1.0, grad_norm=0.5),
        )
        assert destroys == [1]
        assert closes == [1, 1]

    def test_the_checkpoint_dir_is_claimed_before_resuming_and_released_at_a_clean_exit(
        self, monkeypatch
    ):
        """A run owns checkpoint.dir from before it resumes until it ends cleanly; a run that
        raises in its loop keeps the claim, which a later run takes over once this one has
        ended (#353)."""
        import kempnerforge.training.entry as entry
        from kempnerforge.training.entry import run_training
        from kempnerforge.training.loop import StepResult

        ckpt = _stub_entry(monkeypatch, TinyTextModel())
        events = ckpt.ownership
        monkeypatch.setattr(
            entry, "restore_checkpoint", lambda *_a, **_k: events.append("restore") or (0, 0)
        )
        monkeypatch.setattr(entry, "destroy_distributed", lambda: events.append("destroy"))

        def boom(_session, _step):
            raise RuntimeError("step blew up")

        with pytest.raises(RuntimeError, match="step blew up"):
            run_training(make_config(max_steps=2), step_fn=boom)
        assert events == ["claim", "restore"]
        events.clear()
        run_training(
            make_config(max_steps=2),
            step_fn=lambda _s, _i: StepResult(loss=1.0, grad_norm=0.5),
        )
        assert events == ["claim", "restore", "release", "destroy"]

    @pytest.mark.parametrize("where", ["restore", "data_position"])
    def test_a_start_that_fails_before_the_loop_releases_the_claim(self, monkeypatch, where):
        """The restore refuses the checkpoint, or the loader its data position, before the loop
        begins: the run has saved nothing, so no save of it can still be writing to
        checkpoint.dir, and it releases the claim. The process group and the shutdown handler
        are left as on any failure."""
        import kempnerforge.training.entry as entry
        from kempnerforge.data.dataloader import DataPositionError
        from kempnerforge.training.entry import run_training
        from kempnerforge.training.loop import StepResult

        ckpt = _stub_entry(monkeypatch, TinyTextModel())
        handler = FakeShutdownHandler()
        monkeypatch.setattr(entry, "ShutdownHandler", lambda **_kw: handler)
        events = ckpt.ownership
        monkeypatch.setattr(entry, "destroy_distributed", lambda: events.append("destroy"))

        def restore(*_a, **_k):
            events.append("restore")
            if where == "restore":
                raise ValueError("the checkpoint was saved with another global batch")
            return 0, 0

        def apply_dataloader_state(_loader) -> None:
            raise DataPositionError("the saved data position cannot be resumed")

        monkeypatch.setattr(entry, "restore_checkpoint", restore)
        if where == "data_position":
            monkeypatch.setattr(ckpt, "apply_dataloader_state", apply_dataloader_state)
        with pytest.raises(ValueError, match="another global batch|cannot be resumed"):
            run_training(
                make_config(max_steps=2),
                step_fn=lambda _s, _i: StepResult(loss=1.0, grad_norm=0.5),
            )
        assert events == ["claim", "restore", "release"]
        assert not handler.finished

    def test_a_failed_start_releases_the_claim_before_the_tracker_closes(self, monkeypatch):
        """A tracker whose close raises in the teardown of a failed start cannot keep the
        claim on checkpoint.dir: the claim is released first."""
        import kempnerforge.training.entry as entry
        from kempnerforge.data.dataloader import DataPositionError
        from kempnerforge.training.entry import run_training
        from kempnerforge.training.loop import StepResult

        ckpt = _stub_entry(monkeypatch, TinyTextModel())
        events = ckpt.ownership
        monkeypatch.setattr(entry, "destroy_distributed", lambda: events.append("destroy"))

        def apply_dataloader_state(_loader) -> None:
            raise DataPositionError("the saved data position cannot be resumed")

        def close(_tracker) -> None:
            events.append("close")
            raise RuntimeError("the tracker could not flush")

        monkeypatch.setattr(ckpt, "apply_dataloader_state", apply_dataloader_state)
        monkeypatch.setattr(entry.MetricsTracker, "close", close)
        with pytest.raises(RuntimeError, match="the tracker could not flush"):
            run_training(
                make_config(max_steps=2),
                step_fn=lambda _s, _i: StepResult(loss=1.0, grad_norm=0.5),
            )
        assert events == ["claim", "release", "close"]

    def test_a_start_whose_claim_fails_after_it_holds_the_dir_releases_it(
        self, tmp_path, monkeypatch
    ):
        """The real claim holds checkpoint.dir before it sweeps the temp files of killed
        saves, so a sweep that fails the start leaves the owner record released, not to a
        later run's takeover."""
        import kempnerforge.checkpoint.manager as manager_module
        from kempnerforge.training.entry import run_training
        from kempnerforge.training.loop import StepResult

        _stub_entry(monkeypatch, TinyTextModel(), real_checkpoints=True)

        def sweep(_directory) -> None:
            raise PermissionError(13, "Permission denied", "step_1.tmp")

        monkeypatch.setattr(manager_module, "_remove_stale_temp_files", sweep)
        config = make_config(max_steps=2)
        config.checkpoint = CheckpointConfig(dir=str(tmp_path / "run"))
        with pytest.raises(PermissionError, match="Permission denied"):
            run_training(config, step_fn=lambda _s, _i: StepResult(loss=1.0, grad_norm=0.5))
        assert json.loads((tmp_path / "run" / ".owner").read_text())["released"] is True

    def test_the_teardown_runs_when_releasing_the_checkpoint_dir_fails(self, monkeypatch):
        """The process group is destroyed and the handler retired even so (#353)."""
        import kempnerforge.training.entry as entry
        from kempnerforge.training.entry import run_training
        from kempnerforge.training.loop import StepResult

        ckpt = _stub_entry(monkeypatch, TinyTextModel())
        handler = FakeShutdownHandler()
        monkeypatch.setattr(entry, "ShutdownHandler", lambda **_kw: handler)
        events = ckpt.ownership
        monkeypatch.setattr(entry, "destroy_distributed", lambda: events.append("destroy"))

        def release_fails():
            events.append("release")
            raise RuntimeError("release failed")

        monkeypatch.setattr(ckpt, "release_dir", release_fails)
        with pytest.raises(RuntimeError, match="release failed"):
            run_training(
                make_config(max_steps=2),
                step_fn=lambda _s, _i: StepResult(loss=1.0, grad_norm=0.5),
            )
        assert events == ["claim", "release", "destroy"]
        assert handler.finished

    def test_finish_runs_after_the_emergency_flush_and_the_teardown(self, monkeypatch):
        """The handler and its timer outlive the last ``wait()`` and the teardown (#313)."""
        import kempnerforge.training.entry as entry
        from kempnerforge.training.entry import run_training

        events: list[str] = []
        ckpt = _stub_entry(monkeypatch, TinyTextModel())
        handler = FakeShutdownHandler(after_steps=2)
        monkeypatch.setattr(handler, "finish", lambda: events.append("finish"))
        monkeypatch.setattr(entry, "ShutdownHandler", lambda **_kw: handler)
        monkeypatch.setattr(ckpt, "wait", lambda: events.append("wait"))
        monkeypatch.setattr(entry, "destroy_distributed", lambda: events.append("destroy"))
        config = make_config(max_steps=10)
        config.checkpoint.interval = 100
        run_training(config)
        assert ckpt.saved_steps == [2]
        assert events == ["wait", "destroy", "finish"]

    def test_a_failed_run_does_not_finish_the_shutdown_handler(self, monkeypatch):
        """On the exception path nothing calls ``finish()``; a real timer bounds the exit."""
        import kempnerforge.training.entry as entry
        from kempnerforge.training.entry import run_training

        _stub_entry(monkeypatch, TinyTextModel())
        handler = FakeShutdownHandler()
        monkeypatch.setattr(entry, "ShutdownHandler", lambda **_kw: handler)

        def boom(_session, _step):
            raise RuntimeError("step blew up")

        with pytest.raises(RuntimeError, match="step blew up"):
            run_training(make_config(max_steps=2), step_fn=boom)
        assert handler.finished is False

    def test_checkpoint_manager_reads_the_trackers_live_runs(self, monkeypatch):
        import kempnerforge.training.entry as entry
        from kempnerforge.training.entry import run_training
        from kempnerforge.training.loop import StepResult

        live = [{"backend": "tensorboard", "log_dir": "logs"}]

        class LiveTracker:
            def __init__(self, *_a, **_k) -> None:
                pass

            def init_backends(self, _config) -> None:
                pass

            def start_step(self) -> None:
                pass

            def end_step(self, **_kw):
                return None

            def log_eval(self, *_a) -> None:
                pass

            def tracking_entries(self) -> list:
                return live

            def checkpoint_fields(self, _step) -> dict:
                return {}

            def register_checkpoint(self, _step, _directory, _record) -> None:
                pass

            def close(self) -> None:
                pass

        ckpt = _stub_entry(monkeypatch, TinyTextModel())
        monkeypatch.setattr(entry, "MetricsTracker", LiveTracker)
        assert ckpt.tracking_source is None
        run_training(
            make_config(max_steps=1), step_fn=lambda _s, _i: StepResult(loss=1.0, grad_norm=0.5)
        )
        assert ckpt.tracking_source is not None
        assert ckpt.tracking_source() == live

    def test_checkpoint_manager_registers_checkpoints_through_the_tracker(self, monkeypatch):
        import kempnerforge.training.entry as entry
        from kempnerforge.training.entry import run_training
        from kempnerforge.training.loop import StepResult

        built: list = []

        class RegisteringTracker:
            def __init__(self, *_a, **_k) -> None:
                built.append(self)

            def init_backends(self, _config) -> None:
                pass

            def start_step(self) -> None:
                pass

            def end_step(self, **_kw):
                return None

            def log_eval(self, *_a) -> None:
                pass

            def tracking_entries(self) -> list:
                return []

            def checkpoint_fields(self, _step) -> dict:
                return {}

            def register_checkpoint(self, _step, _directory, _record) -> None:
                pass

            def close(self) -> None:
                pass

        ckpt = _stub_entry(monkeypatch, TinyTextModel())
        monkeypatch.setattr(entry, "MetricsTracker", RegisteringTracker)
        assert ckpt.checkpoint_registrar is None
        run_training(
            make_config(max_steps=1), step_fn=lambda _s, _i: StepResult(loss=1.0, grad_norm=0.5)
        )
        assert len(built) == 1 and ckpt.checkpoint_registrar is built[0]

    def test_injected_hooks_get_the_whole_lifecycle(self, monkeypatch):
        from kempnerforge.training.entry import run_training
        from kempnerforge.training.loop import StepResult

        model = TinyTextModel()
        _stub_entry(monkeypatch, model)
        hook = RecordingHook()
        config = make_config(max_steps=2)

        run_training(
            config,
            step_fn=lambda _s, _i: StepResult(loss=1.0, grad_norm=0.5),
            hooks=HookRunner([hook]),
        )
        assert hook.begins == 1
        assert hook.steps == [1, 2]
        tokens = 2 * config.train.batch_size * config.train.seq_len
        assert hook.ends == [(2, tokens)]

    @pytest.mark.parametrize("vlm", [False, True], ids=["text", "vlm"])
    def test_the_optimizer_gets_the_vlm_module_patterns(self, monkeypatch, vlm):
        import kempnerforge.training.entry as entry

        class _Built(Exception):
            pass

        seen: dict = {}

        def build_optimizer(_model, _config, module_patterns=None):
            seen["module_patterns"] = module_patterns
            raise _Built

        _stub_entry(monkeypatch, TinyTextModel())
        monkeypatch.setattr(entry, "build_optimizer", build_optimizer)
        config = _vlm_config() if vlm else make_config()
        with pytest.raises(_Built):
            entry.run_training(config)
        expected = config.vlm.module_patterns if config.vlm is not None else None
        assert seen["module_patterns"] == expected
        assert (expected is not None) is vlm


def _tiny_phases() -> DataConfig:
    """Data phases that turn source 'tiny' off from step 0 and weight it again from step 50."""
    return DataConfig(
        phases=[
            TrainingPhase(start_step=0, dataset_weights={"tiny": 0.0}),
            TrainingPhase(start_step=50, dataset_weights={"tiny": 0.5}),
        ]
    )


def _web_and_tiny(tiny_samples: int) -> DataPipeline:
    """A mixture a builder split for this rank itself: 'web' of 50 samples, 'tiny' of
    ``tiny_samples``, sampled with the step-0 weight 0 of ``_tiny_phases`` on 'tiny'."""
    from torch.utils.data import TensorDataset

    from kempnerforge.data.dataset import MixtureDataset
    from kempnerforge.data.sampler import MixtureSampler

    names = ["web", "tiny"]
    sources = [TensorDataset(torch.arange(50)), TensorDataset(torch.arange(tiny_samples))]
    mixture = MixtureDataset(sources, names)
    sampler = MixtureSampler(
        mixture.cumulative_sizes, [1.0, 0.0], num_replicas=1, rank=0, names=names
    )
    return DataPipeline(
        mixture_dataset=mixture, mixture_sampler=sampler, mixture_weights={"web": 1.0, "tiny": 1.0}
    )


def _fail_the_data_on_the_last_rank(
    rank: int, world: int, port: int, case: str, ckpt_dir: str, out_dir: str
) -> None:
    """Run ``run_training`` on one gloo rank, with a ``data_fn`` that fails on the last rank.

    ``"raises"``: the last rank's ``data_fn`` raises. ``"refuses_a_phase"``: each rank's
    ``data_fn`` returns ``_web_and_tiny``, with 'tiny' empty on the last rank only, so only that
    rank's sampler refuses the data phase at step 50. ``"agreement_times_out"``: the last rank's
    ``data_fn`` raises at once, and every other rank's returns only once the last rank has
    written its outcome, so the last rank's wait in the agreement runs past the manager group's
    ``AGREEMENT_TIMEOUT_S`` before any other rank enters it. The checkpoint manager and the
    restore are real, so the ranks share a real gloo group of the manager's. Writes how
    ``run_training`` ended on this rank, a line for the error and one for each of its notes.
    """
    with gloo_group(rank, world, port, timeout=timedelta(seconds=DATA_PG_TIMEOUT_S)):
        try:
            import kempnerforge.training.entry as entry

            config = make_config()
            config.checkpoint.dir = ckpt_dir
            config.distributed.nccl_timeout_sec = (
                AGREEMENT_TIMEOUT_S if case == "agreement_times_out" else DATA_PG_TIMEOUT_S
            )
            runtime = dataclasses.replace(_runtime(), rank=rank, local_rank=rank, world_size=world)
            last = rank == world - 1
            if case == "refuses_a_phase":
                config.data = _tiny_phases()

            def data_fn(cfg, runtime, *, tokens_per_image=None):
                mark(out_dir, rank)
                if case == "refuses_a_phase":
                    return _web_and_tiny(0 if last else 4)
                if last:
                    raise RuntimeError(f"data_fn failed on rank {rank}")
                if case == "agreement_times_out":
                    wait_for_outcome(out_dir, world - 1)
                return DataPipeline()

            with pytest.MonkeyPatch.context() as patch:
                _stub_entry(patch, TinyTextModel(), real_checkpoints=True)
                patch.setattr(entry, "setup_distributed", lambda _config: runtime)
                entry.run_training(config, data_fn=data_fn)
            outcome = "returned"
        except BaseException as e:
            outcome = "\n".join([f"{type(e).__name__}: {e}", *getattr(e, "__notes__", ())])
        write_outcome(out_dir, rank, outcome)


@pytest.mark.timeout(360)
class TestADataPipelineErrorFailsEveryRank:
    """Two gloo ranks run ``run_training``, and only the last rank's data fails.

    The ranks get 240 s to reach the data build, ``DATA_BUILD_DEADLINE_S`` in it, twice
    ``AGREEMENT_TIMEOUT_S`` more when the agreement times out, and 60 s to exit; the 360 s
    timeout covers all three and the 5 s grace period for stopping the ranks.
    """

    @pytest.mark.parametrize(
        ("case", "own_error"),
        [
            ("raises", "RuntimeError: data_fn failed on rank 1"),
            ("refuses_a_phase", "ValueError: Data phase at step 50: Sub-dataset 'tiny' has no"),
        ],
    )
    def test_every_rank_raises_well_inside_the_process_group_timeout(
        self, tmp_path, case, own_error
    ):
        """The rank whose data is fine raises an error naming the rank that failed, which
        raises its own error, within half the process-group timeout."""
        outcomes = run_to_outcomes(
            _fail_the_data_on_the_last_rank,
            2,
            (case, str(tmp_path / "ckpt")),
            tmp_path / "outcomes",
            part="the data pipeline build",
            part_s=DATA_BUILD_DEADLINE_S,
        )
        assert outcomes[0] == "RuntimeError: Data pipeline build failed on ranks [1]"
        assert outcomes[1].startswith(own_error), outcomes[1]

    def test_the_failed_rank_raises_its_own_error_when_the_agreement_times_out(self, tmp_path):
        """The last rank's ``data_fn`` raises at once, and the other rank enters the agreement
        only once the last rank's wait in it has timed out. The last rank still raises its own
        error, with the agreement's failure in a note, and the other rank's error notes the
        agreement that failed."""
        outcomes = run_to_outcomes(
            _fail_the_data_on_the_last_rank,
            2,
            ("agreement_times_out", str(tmp_path / "ckpt")),
            tmp_path / "outcomes",
            part="the data pipeline build",
            part_s=DATA_BUILD_DEADLINE_S + 2 * AGREEMENT_TIMEOUT_S,
        )
        assert outcomes[1].startswith(
            "RuntimeError: data_fn failed on rank 1\n"
            "Data pipeline build could not be agreed across ranks: "
        ), outcomes[1]
        assert outcomes[0].endswith(
            "\nData pipeline build succeeded on this rank but could not be agreed across ranks"
        ), outcomes[0]


def _run_through_nans(
    monkeypatch, ckpt_dir: Path, nan_steps: set[int], shutdown_after: int | None = None
) -> list[int]:
    """The steps a ``run_training`` of up to 10 steps runs, resuming what ``ckpt_dir`` holds.

    The step body reports a NaN loss in the steps ``nan_steps`` and three in a row stop the
    run. With ``shutdown_after``, a shutdown is requested after that many steps.
    """
    import kempnerforge.training.entry as entry

    _stub_entry(monkeypatch, TinyTextModel(), real_checkpoints=True)
    monkeypatch.setattr(entry, "ShutdownHandler", lambda **_kw: FakeShutdownHandler(shutdown_after))
    config = make_config(max_steps=10, nan_max_consecutive=3)
    config.checkpoint.dir = str(ckpt_dir)
    config.checkpoint.interval = 100
    ran: list[int] = []
    body = _nan_on(nan_steps)

    def step_fn(session: TrainingSession, step: int):
        ran.append(step)
        return body(session, step)

    entry.run_training(config, step_fn=step_fn)
    return ran


class TestNanCountAcrossResume:
    """A run resumed from its emergency checkpoint stops where the uninterrupted run stops.

    Each run goes through ``run_training`` with the real checkpoint manager and restore. The
    split run saves through a shutdown after ``shutdown_after`` steps, then resumes.
    """

    @pytest.mark.parametrize(
        ("nan_steps", "shutdown_after", "saved_count", "last_step"),
        [
            (set(range(3, 10)), 2, None, 5),
            (set(range(10)), 2, 2, 2),
            ({1, 2} | set(range(5, 10)), 4, None, 7),
        ],
        ids=["saved-before-a-nan-run", "saved-in-a-nan-run", "saved-after-a-nan-run"],
    )
    def test_the_resumed_run_stops_at_the_uninterrupted_runs_step(
        self, monkeypatch, tmp_path, nan_steps, shutdown_after, saved_count, last_step
    ):
        """Only a save in a run of NaN steps holds a count, the NaN steps it follows."""
        full = _run_through_nans(monkeypatch, tmp_path / "full", nan_steps)
        split = tmp_path / "split"
        first = _run_through_nans(monkeypatch, split, nan_steps, shutdown_after)
        state_path = split / f"step_{shutdown_after}" / "train_state.pt"
        saved = torch.load(state_path, weights_only=False)
        resumed = _run_through_nans(monkeypatch, split, nan_steps)
        assert full == list(range(last_step + 1))
        assert first == list(range(shutdown_after))
        assert first + resumed == full
        assert saved.get("consecutive_nans") == saved_count

    def test_a_checkpoint_without_the_count_resumes_counting_from_zero(self, monkeypatch, tmp_path):
        """A checkpoint saved before the count was saved resumes as it always has."""
        nan_steps = set(range(10))
        _run_through_nans(monkeypatch, tmp_path, nan_steps, shutdown_after=2)
        state_path = tmp_path / "step_2" / "train_state.pt"
        state = torch.load(state_path, weights_only=False)
        assert state.pop("consecutive_nans") == 2
        torch.save(state, state_path)
        assert _run_through_nans(monkeypatch, tmp_path, nan_steps) == [2, 3, 4]


class TestResumeFromStepZero:
    """A run resumed from the step-0 checkpoint of a ``dyn_ckpt_window`` leaves it as it was.

    Both runs go through ``run_training`` on one CPU process, with the real distributed
    setup, model, checkpoint manager and restore. The first run saves step 0, trains one
    step and saves step 1; the second resumes from step 0, as after a kill between the two
    saves (#319).
    """

    @staticmethod
    def _train(monkeypatch, ckpt_dir: Path) -> None:
        import kempnerforge.training.entry as entry

        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(entry, "ShutdownHandler", lambda **_kw: FakeShutdownHandler())
        config = make_config(max_steps=1)
        config.checkpoint.dir = str(ckpt_dir)
        config.checkpoint.dyn_ckpt_window = DynamicCheckpointWindow(start=0, stop=0)
        entry.run_training(config)

    def test_the_resumed_run_leaves_the_step_0_checkpoint_untouched(
        self, monkeypatch, caplog, tmp_path
    ):
        """No file of step_0 is written or replaced, and DCP warns of no overwrite. Every
        file's time is set back first, so a rewrite shows even on coarse timestamps. Step 1
        is moved out of the directory rather than removed, since NFS can refuse to remove a
        directory whose files were written a moment before."""
        import logging
        import os
        import warnings

        ckpt = tmp_path / "ckpt"
        self._train(monkeypatch, ckpt)
        assert sorted(p.name for p in ckpt.glob("step_*")) == ["step_0", "step_1"]
        (ckpt / "step_1").rename(tmp_path / "first_run_step_1")
        (ckpt / "latest").unlink()
        (ckpt / "latest").symlink_to("step_0")
        step_0 = ckpt / "step_0"
        stamp = 1_000_000_000 * 10**9
        for path in step_0.iterdir():
            os.utime(path, ns=(stamp, stamp))
        before = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns) for p in step_0.iterdir()}
        assert {"__0_0.distcp", ".metadata", "train_state.pt"} <= set(before)

        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        with (
            caplog.at_level(logging.INFO, logger="kempnerforge"),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            self._train(monkeypatch, ckpt)

        after = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns) for p in step_0.iterdir()}
        assert after == before
        assert not [w for w in caught if "Detected an existing checkpoint" in str(w.message)]
        messages = [r.getMessage() for r in caplog.records]
        assert "Resumed from step 0, 0 tokens seen" in messages
        assert sum(m.startswith("Not saving step 0 again") for m in messages) == 1
        assert (ckpt / "latest").resolve() == (ckpt / "step_1").resolve()


class TestBuildPhaseHelpers:
    def test_checkpoint_manager_has_no_pp_scoping_without_pipeline(self, tmp_path):
        from kempnerforge.training.entry import build_checkpoint_manager

        config = make_config()
        config.checkpoint.dir = str(tmp_path / "ckpt")
        model = TinyTextModel()
        mgr = build_checkpoint_manager(
            config, _runtime(), model, torch.optim.SGD(model.parameters(), lr=0.1), None
        )
        assert mgr._process_group is None
        assert mgr._pp_rank is None

    def test_checkpoint_manager_records_the_weight_decay_scope(self, tmp_path):
        from kempnerforge.training.entry import build_checkpoint_manager

        config = make_config()
        config.checkpoint.dir = str(tmp_path / "ckpt")
        config.optimizer.weight_decay_scope = "all"
        model = TinyTextModel()
        build_checkpoint_manager(
            config, _runtime(), model, torch.optim.SGD(model.parameters(), lr=0.1), None
        ).save(step=0)
        meta = json.loads((tmp_path / "ckpt" / "step_0" / "metadata.json").read_text())
        assert meta["weight_decay_scope"] == "all"

    def test_checkpoint_manager_records_the_lr_multipliers(self, tmp_path):
        from kempnerforge.training.entry import build_checkpoint_manager

        config = _vlm_config()
        config.checkpoint.dir = str(tmp_path / "ckpt")
        config.optimizer.lr_multipliers = {"adapter": 2.0}
        model = TinyTextModel()
        build_checkpoint_manager(
            config, _runtime(), model, torch.optim.SGD(model.parameters(), lr=0.1), None
        ).save(step=0)
        meta = json.loads((tmp_path / "ckpt" / "step_0" / "metadata.json").read_text())
        assert meta["lr_multipliers"] == {"adapter": 2.0}
        assert meta["lr_module_patterns"] == {"adapter": ["adapter", "adapter.*"]}

    def test_restore_checkpoint_starts_from_scratch(self, tmp_path):
        from kempnerforge.training.entry import build_checkpoint_manager, restore_checkpoint

        config = make_config()
        config.checkpoint.dir = str(tmp_path / "empty")
        model = TinyTextModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        mgr = build_checkpoint_manager(config, _runtime(), model, optimizer, None)
        assert restore_checkpoint(config, model, None, mgr) == (0, 0)


class TestWeightDecayScopeWarmStart:
    """Starting a run under either ``weight_decay_scope`` from a checkpoint in ``load_path``."""

    @staticmethod
    def _run(checkpoint_dir, scope, seed):
        from kempnerforge.model.transformer import Transformer
        from kempnerforge.training.entry import build_checkpoint_manager
        from kempnerforge.training.optimizer import build_optimizer

        config = make_config()
        config.checkpoint.dir = str(checkpoint_dir)
        config.optimizer.weight_decay_scope = scope
        config.optimizer.fused = False
        torch.manual_seed(seed)
        model = Transformer(config.model)
        optimizer = build_optimizer(model, config.optimizer)
        manager = build_checkpoint_manager(config, _runtime(), model, optimizer, None)
        return config, model, optimizer, manager

    @pytest.mark.parametrize("scope", ["exclude_norms_and_biases", "all"])
    def test_a_converted_checkpoint_warm_starts_under_either_scope(
        self, tmp_path, monkeypatch, scope
    ):
        """hf-to-dcp writes only the model, no ``metadata.json``; it loads, the optimizer fresh."""
        from kempnerforge.model.transformer import Transformer
        from kempnerforge.training.entry import restore_checkpoint

        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
        from convert_checkpoint import _kf_to_hf_key, hf_to_dcp

        model_config = make_config().model
        torch.manual_seed(0)
        source = Transformer(model_config)
        hf_dir = tmp_path / "hf"
        hf_dir.mkdir()
        hf_state = {_kf_to_hf_key(k): v for k, v in source.state_dict().items()}
        torch.save(hf_state, hf_dir / "pytorch_model.bin")
        hf_to_dcp(str(hf_dir), str(tmp_path / "pretrained"), model_config)
        assert not (tmp_path / "pretrained" / "metadata.json").exists()

        config, model, optimizer, manager = self._run(tmp_path / "run", scope, seed=1)
        config.checkpoint.load_path = str(tmp_path / "pretrained")
        assert restore_checkpoint(config, model, None, manager) == (0, 0)
        for a, b in zip(source.parameters(), model.parameters(), strict=True):
            assert torch.equal(a, b), "the converted weights were not loaded"
        assert not optimizer.state

    def test_the_refusal_names_a_warm_start_that_works(self, tmp_path):
        """The error's way out needs ``checkpoint.resume_path`` unset, which the config refuses
        beside ``load_path``, and a ``checkpoint.dir`` with nothing to resume, and says so."""
        from kempnerforge.training.entry import restore_checkpoint

        _, model, optimizer, manager = self._run(tmp_path / "saved", "exclude_norms_and_biases", 0)
        model(torch.randint(0, VOCAB, (2, 4))).sum().backward()
        optimizer.step()
        manager.save(step=1)

        config, model, _, manager = self._run(tmp_path / "saved", "all", seed=1)
        unset = "with checkpoint.resume_path unset, and a checkpoint.dir that holds no checkpoint"
        with pytest.raises(ValueError, match=unset):
            restore_checkpoint(config, model, None, manager)

        config.checkpoint.load_path = str(tmp_path / "saved" / "step_1")
        config.checkpoint.exclude_from_loading = ["optimizer"]
        with pytest.raises(ValueError, match="but this run uses 'all'"):
            restore_checkpoint(config, model, None, manager)

        config, model, optimizer, manager = self._run(tmp_path / "new", "all", seed=1)
        config.checkpoint.load_path = str(tmp_path / "saved" / "step_1")
        config.checkpoint.exclude_from_loading = ["optimizer"]
        assert restore_checkpoint(config, model, None, manager) == (1, 0)
        assert not optimizer.state
        config.checkpoint.exclude_from_loading = ["optimizer", "train_state"]
        assert restore_checkpoint(config, model, None, manager) == (0, 0)


class TestBuildDataPipeline:
    def test_no_source_yields_an_empty_pipeline(self):
        data = build_data_pipeline(make_config(), _runtime())
        assert data.dataloader is None
        assert data.mixture_dataset is None

    def test_memory_mapped_source(self, mmap_data_dir):
        config = make_config(seq_len=16)
        config.data = DataConfig(dataset_path=mmap_data_dir, num_workers=0)
        data = build_data_pipeline(config, _runtime())
        assert data.dataloader is not None
        assert data.mixture_dataset is None

    def test_mixture_source_exposes_sampler_and_weights(self, mmap_data_dir):
        from kempnerforge.config.data import DatasetSource

        config = make_config(seq_len=16)
        config.data = DataConfig(
            datasets=[
                DatasetSource(name="a", path=mmap_data_dir, weight=1.0),
                DatasetSource(name="b", path=mmap_data_dir, weight=3.0),
            ],
            num_workers=0,
        )
        data = build_data_pipeline(config, _runtime())
        assert data.mixture_dataset is not None
        assert data.mixture_sampler is not None
        assert data.mixture_weights == {"a": 1.0, "b": 3.0}

    @staticmethod
    def _small_source_mixture(tmp_path, tiny_tokens: int = 10, **data) -> JobConfig:
        """A [[data.datasets]] source 'tiny' of ``tiny_tokens`` tokens beside 'web', at seq_len 16.

        The default leaves 'tiny' with no sample.
        """
        import numpy as np

        from kempnerforge.config.data import DatasetSource

        for name, tokens in (("tiny", tiny_tokens), ("web", 1000)):
            (tmp_path / name).mkdir()
            np.save(tmp_path / name / "shard_0.npy", np.arange(tokens, dtype=np.uint16))
        config = make_config(seq_len=16)
        config.data = DataConfig(
            datasets=[
                DatasetSource(name="tiny", path=str(tmp_path / "tiny"), weight=1.0),
                DatasetSource(name="web", path=str(tmp_path / "web"), weight=3.0),
            ],
            num_workers=0,
            **data,
        )
        return config

    def test_a_mixture_source_smaller_than_the_data_parallel_size_is_drawn(
        self, monkeypatch, tmp_path
    ):
        """A 2-sample source with its positive weight on 4 data-parallel ranks builds."""
        import kempnerforge.training.data_pipeline as dp

        config = self._small_source_mixture(tmp_path, tiny_tokens=2 * 17)
        drawn = []
        for rank in range(4):
            monkeypatch.setattr(dp, "get_dp_info", lambda _mesh, rank=rank: (rank, 4))
            sampler = dp.build_data_pipeline(config, _runtime()).mixture_sampler
            assert sampler is not None
            drawn += list(sampler)
        assert {0, 1} <= set(drawn)

    def test_an_empty_mixture_source_is_refused_by_name(self, tmp_path):
        """The source with no sample and a positive weight."""
        import kempnerforge.training.data_pipeline as dp

        config = self._small_source_mixture(tmp_path)

        with pytest.raises(ValueError, match=r"^Sub-dataset 'tiny' has no samples"):
            dp.build_data_pipeline(config, _runtime())

    @pytest.mark.parametrize("temperature", [1.0, 10.0])
    def test_an_empty_source_that_a_step_zero_phase_turns_off_builds(
        self, monkeypatch, tmp_path, temperature
    ):
        """A data phase gives the empty source weight 0 from step 0, on 3 data-parallel ranks.

        The mixture builds, and every rank yields ``len()`` samples, also when
        ``mix_temperature`` gives a zero weight a positive probability.
        """
        import kempnerforge.training.data_pipeline as dp

        config = self._small_source_mixture(
            tmp_path,
            mix_temperature=temperature,
            phases=[TrainingPhase(start_step=0, dataset_weights={"tiny": 0.0})],
        )
        for rank in range(3):
            monkeypatch.setattr(dp, "get_dp_info", lambda _mesh, rank=rank: (rank, 3))
            data = dp.build_data_pipeline(config, _runtime())
            dp.build_phase_state(config, data, 0)
            sampler = data.mixture_sampler
            assert sampler is not None
            drawn = list(sampler)
            assert len(drawn) == len(sampler) > 0

    @pytest.mark.parametrize(
        ("weights", "refusal"),
        [
            ({"tiny": 0.5}, r"Sub-dataset 'tiny' has no samples"),
            ({"web": 2.0}, r"Sub-dataset 'tiny' has no samples"),
            (
                {"tiny": 0.0, "web": 0.0},
                r"MixtureSampler\(weights=\.\.\.\): weights must sum to > 0",
            ),
        ],
        ids=["weights_the_small_source", "leaves_it_at_its_base_weight", "zeroes_every_source"],
    )
    def test_a_step_zero_phase_whose_weights_the_sampler_refuses_is_named(
        self, monkeypatch, tmp_path, weights, refusal
    ):
        """The sampler, built with a step-0 phase's weights, refuses them on 3 data-parallel
        ranks; the error names the phase, as a later phase's does."""
        import kempnerforge.training.data_pipeline as dp

        config = self._small_source_mixture(
            tmp_path, phases=[TrainingPhase(start_step=0, dataset_weights=weights)]
        )
        monkeypatch.setattr(dp, "get_dp_info", lambda _mesh: (1, 3))

        with pytest.raises(ValueError, match=rf"^Data phase at step 0: {refusal}"):
            dp.build_data_pipeline(config, _runtime())

    def test_check_phase_weights_checks_every_phase_against_the_built_mixture(self):
        """Every configured phase, one at step 0 too, is checked against the sampler a builder
        made, and a pipeline without a mixture is not checked."""
        import kempnerforge.training.data_pipeline as dp

        config = make_config()
        config.data = _tiny_phases()
        dp.check_phase_weights(config, _web_and_tiny(4))
        dp.check_phase_weights(config, DataPipeline())

        with pytest.raises(ValueError, match=r"^Data phase at step 50: Sub-dataset 'tiny' has no"):
            dp.check_phase_weights(config, _web_and_tiny(0))

        config.data = DataConfig(
            phases=[TrainingPhase(start_step=0, dataset_weights={"tiny": 0.5})]
        )
        with pytest.raises(ValueError, match=r"^Data phase at step 0: Sub-dataset 'tiny' has no"):
            dp.check_phase_weights(config, _web_and_tiny(0))

    @pytest.mark.parametrize(
        "later", [{"tiny": 0.5}, {"web": 2.0}], ids=["weights_it", "leaves_it_at_its_base_weight"]
    )
    def test_a_later_phase_that_weights_an_empty_source_fails_before_training(
        self, monkeypatch, tmp_path, later
    ):
        """The empty source has weight 0 from step 0; a phase at step 50 weights it again.

        A phase that does not list a source gives it its base weight, so either
        phase is refused when the phase state is built, before training, not when
        the phase starts.
        """
        import kempnerforge.training.data_pipeline as dp

        config = self._small_source_mixture(
            tmp_path,
            phases=[
                TrainingPhase(start_step=0, dataset_weights={"tiny": 0.0}),
                TrainingPhase(start_step=50, dataset_weights=later),
            ],
        )
        monkeypatch.setattr(dp, "get_dp_info", lambda _mesh: (1, 3))
        data = dp.build_data_pipeline(config, _runtime())

        with pytest.raises(
            ValueError,
            match=r"^Data phase at step 50: Sub-dataset 'tiny' has no samples",
        ):
            dp.build_phase_state(config, data, 0)

    def test_a_later_phase_is_checked_against_a_mixture_another_builder_made(self, tmp_path):
        """A ``data_fn`` built the mixture itself, with the weights the step-0 phase sets.

        A phase at step 50, after ``max_steps``, that weights the empty source
        again is refused when the phase state is built, on 3 data-parallel ranks.
        """
        from torch.utils.data import TensorDataset

        import kempnerforge.training.data_pipeline as dp
        from kempnerforge.data.dataset import MixtureDataset
        from kempnerforge.data.sampler import MixtureSampler

        config = self._small_source_mixture(
            tmp_path,
            phases=[
                TrainingPhase(start_step=0, dataset_weights={"tiny": 0.0}),
                TrainingPhase(start_step=50, dataset_weights={"tiny": 0.5}),
            ],
        )
        assert config.train.max_steps < 50
        mixture = MixtureDataset(
            [TensorDataset(torch.arange(0)), TensorDataset(torch.arange(58))], ["tiny", "web"]
        )
        sampler = MixtureSampler(
            mixture.cumulative_sizes, [0.0, 3.0], num_replicas=3, rank=1, names=["tiny", "web"]
        )
        data = DataPipeline(
            dp_rank=1,
            dp_size=3,
            mixture_dataset=mixture,
            mixture_sampler=sampler,
            mixture_weights={"tiny": 1.0, "web": 3.0},
        )

        with pytest.raises(
            ValueError,
            match=r"^Data phase at step 50: Sub-dataset 'tiny' has no samples",
        ):
            dp.build_phase_state(config, data, 0)

    def test_the_anneal_weights_are_checked_before_training(self, tmp_path):
        """``anneal_weights`` that zero every source fail when the phase state is built."""
        import kempnerforge.training.data_pipeline as dp

        config = self._small_source_mixture(
            tmp_path,
            tiny_tokens=2 * 17,
            anneal_start_step=50,
            anneal_weights={"tiny": 0.0, "web": 0.0},
        )
        data = dp.build_data_pipeline(config, _runtime())

        with pytest.raises(ValueError, match=r"^Data phase at step 50: .*must sum to > 0"):
            dp.build_phase_state(config, data, 0)


class TestTokenDtypeReachesTheDatasets:
    """``data.token_dtype``, a source's own ``token_dtype`` and ``eval.token_dtype``
    decide how the raw ``.bin`` shards behind each dataset are read."""

    SAMPLE = 17

    def _shard(self, directory, dtype: str, start: int, *, metadata: bool = False):
        """Write four samples of tokens as a raw .bin shard; return them sample by sample."""
        import numpy as np

        directory.mkdir()
        tokens = np.arange(start, start + 4 * self.SAMPLE, dtype=dtype)
        tokens.tofile(directory / "shard_000.bin")
        if metadata:
            (directory / "metadata.yaml").write_text(f"tokenized_info:\n  dtype: {dtype}\n")
        return [tokens[i : i + self.SAMPLE].tolist() for i in range(0, tokens.size, self.SAMPLE)]

    @staticmethod
    def _tokens(sample) -> list[int]:
        return torch.cat([sample["input_ids"], sample["labels"][-1:]]).tolist()

    def test_data_token_dtype_reads_the_single_dataset(self, tmp_path):
        expected = self._shard(tmp_path / "web", "uint16", 0)
        config = make_config(seq_len=self.SAMPLE - 1)
        config.data = DataConfig(
            dataset_path=str(tmp_path / "web"),
            file_pattern="*.bin",
            token_dtype="uint16",
            num_workers=0,
        )
        data = build_data_pipeline(config, _runtime())
        assert data.dataloader is not None
        dataset = data.dataloader.dataset
        assert [self._tokens(dataset[i]) for i in range(len(dataset))] == expected

    def test_each_mixture_source_resolves_its_own_dtype(self, tmp_path):
        """One source records its dtype, one sets it, one inherits data.token_dtype."""
        from kempnerforge.config.data import DatasetSource

        recorded = self._shard(tmp_path / "web", "uint16", 0, metadata=True)
        own = self._shard(tmp_path / "code", "uint32", 70_000)
        inherited = self._shard(tmp_path / "books", "uint16", 500)
        config = make_config(seq_len=self.SAMPLE - 1)
        config.data = DataConfig(
            datasets=[
                DatasetSource(name="web", path=str(tmp_path / "web")),
                DatasetSource(name="code", path=str(tmp_path / "code"), token_dtype="uint32"),
                DatasetSource(name="books", path=str(tmp_path / "books")),
            ],
            file_pattern="*.bin",
            token_dtype="uint16",
            num_workers=0,
        )
        data = build_data_pipeline(config, _runtime())
        mixture = data.mixture_dataset
        assert mixture is not None
        bounds = mixture.cumulative_sizes
        got = {
            name: [self._tokens(mixture[i]) for i in range(bounds[k], bounds[k + 1])]
            for k, name in enumerate(mixture.dataset_names)
        }
        assert got == {"web": recorded, "code": own, "books": inherited}

    def test_data_token_dtype_must_agree_with_a_source_metadata(self, tmp_path):
        from kempnerforge.config.data import DatasetSource

        self._shard(tmp_path / "web", "uint16", 0, metadata=True)
        config = make_config(seq_len=self.SAMPLE - 1)
        config.data = DataConfig(
            datasets=[DatasetSource(name="web", path=str(tmp_path / "web"))],
            file_pattern="*.bin",
            token_dtype="uint32",
            num_workers=0,
        )
        with pytest.raises(ValueError, match="records tokenized_info.dtype 'uint16'"):
            build_data_pipeline(config, _runtime())

    def test_eval_token_dtype_reads_the_eval_dataset(self, tmp_path):
        from kempnerforge.config.eval import EvalConfig
        from kempnerforge.training.data_pipeline import build_eval_dataloader

        expected = self._shard(tmp_path / "heldout", "uint16", 300)
        config = make_config(seq_len=self.SAMPLE - 1)
        config.eval = EvalConfig(
            enabled=True,
            dataset_path=str(tmp_path / "heldout"),
            file_pattern="*.bin",
            token_dtype="uint16",
        )
        loader = build_eval_dataloader(config, _runtime())
        assert loader is not None
        dataset = loader.dataset
        assert [self._tokens(dataset[i]) for i in range(len(dataset))] == expected


class TestBuildEvalDataloader:
    def test_disabled_by_default(self):
        from kempnerforge.training.data_pipeline import build_eval_dataloader

        assert build_eval_dataloader(make_config(), _runtime()) is None

    def test_skipped_for_vlm_configs(self, tiny_vlm_configs, mmap_data_dir):
        from kempnerforge.config.eval import EvalConfig
        from kempnerforge.training.data_pipeline import build_eval_dataloader

        mc, vision, adapter, vlm = tiny_vlm_configs
        config = JobConfig(
            model=mc,
            train=TrainConfig(batch_size=1, seq_len=64, max_steps=1),
            eval=EvalConfig(enabled=True, dataset_path=mmap_data_dir),
            vision_encoder=vision,
            adapter=adapter,
            vlm=vlm,
        )
        assert build_eval_dataloader(config, _runtime()) is None

    def test_pipeline_parallel_drops_a_partial_last_batch(self, mmap_data_dir):
        """Pipeline stages are built for one microbatch shape, so a short last batch
        cannot go through them; without PP the last batch is kept."""
        from kempnerforge.config.distributed import DistributedConfig
        from kempnerforge.config.eval import EvalConfig
        from kempnerforge.training.data_pipeline import build_eval_dataloader

        for pp, drops in ((1, False), (2, True)):
            config = dataclasses.replace(
                make_config(batch_size=3),
                eval=EvalConfig(enabled=True, dataset_path=mmap_data_dir),
                distributed=DistributedConfig(pp=pp, dp_shard=1),
            )
            loader = build_eval_dataloader(config, _runtime())
            assert loader is not None
            assert loader.drop_last is drops
            sizes = {len(batch["input_ids"]) for batch in loader}
            assert sizes == ({3} if drops else {3, len(loader.dataset) % 3})

    def test_pipeline_parallel_rejects_an_eval_set_without_a_full_batch(self, mmap_data_dir):
        """Under PP a rank with less than one full batch would have nothing to evaluate, so
        the builder fails before training starts rather than at the first eval; without PP
        the partial batch is kept."""
        from kempnerforge.config.distributed import DistributedConfig
        from kempnerforge.config.eval import EvalConfig
        from kempnerforge.training.data_pipeline import build_eval_dataloader

        def config_for(pp: int, batch_size: int) -> JobConfig:
            return dataclasses.replace(
                make_config(batch_size=batch_size),
                eval=EvalConfig(enabled=True, dataset_path=mmap_data_dir),
                distributed=DistributedConfig(pp=pp, dp_shard=1),
            )

        n_samples = len(build_eval_dataloader(config_for(1, 1), _runtime()).dataset)
        batch_size = n_samples + 1
        loader = build_eval_dataloader(config_for(1, batch_size), _runtime())
        assert [len(batch["input_ids"]) for batch in loader] == [n_samples]
        match = rf"{n_samples} samples, fewer than train\.batch_size \({batch_size}\)"
        with pytest.raises(ValueError, match=match):
            build_eval_dataloader(config_for(2, batch_size), _runtime())


class TestDpSizeReachesTokenAccounting:
    """`get_dp_info` -> DataPipeline.dp_size -> tokens_in_step.

    A builder that dropped dp_size would silently default it to 1 and
    under-report tokens_seen / tok/s / MFU by the data-parallel factor on
    every multi-GPU run, with training otherwise unaffected.
    """

    def test_builder_records_the_dp_partition(self, monkeypatch, mmap_data_dir):
        import kempnerforge.training.data_pipeline as dp

        monkeypatch.setattr(dp, "get_dp_info", lambda _mesh: (2, 8))
        config = make_config(seq_len=16)
        config.data = DataConfig(dataset_path=mmap_data_dir, num_workers=0)
        data = dp.build_data_pipeline(config, _runtime())
        assert (data.dp_rank, data.dp_size) == (2, 8)

    def test_empty_pipeline_still_records_it(self, monkeypatch):
        import kempnerforge.training.data_pipeline as dp

        monkeypatch.setattr(dp, "get_dp_info", lambda _mesh: (3, 4))
        data = dp.build_data_pipeline(make_config(), _runtime())
        assert data.dataloader is None
        assert (data.dp_rank, data.dp_size) == (3, 4)

    def test_dp_size_multiplies_tokens_seen(self):
        config = make_config(max_steps=2)
        session = make_session(config, data=DataPipeline(dp_size=8))
        _, tokens_seen = run_training_loop(session)
        per_step = config.train.batch_size * config.train.seq_len * config.train.grad_accum_steps
        assert tokens_seen == 2 * per_step * 8

    def test_packed_counts_reach_tokens_seen_without_another_accumulation_factor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import kempnerforge.training.loop as loop

        monkeypatch.setattr(loop.dist, "is_initialized", lambda: False)
        counts = iter((17, 23))

        def step_fn(_session: TrainingSession, _step: int) -> loop.StepResult:
            return loop.StepResult(loss=1.0, grad_norm=0.5, tokens=next(counts))

        session = make_session(
            make_config(max_steps=2, grad_accum_steps=3),
            data=DataPipeline(dp_size=4),
            step_fn=step_fn,
        )
        step, tokens_seen = run_training_loop(session)
        assert (step, tokens_seen) == (2, (17 + 23) * 4)
        assert session.checkpointer.saves[-1][1] == tokens_seen

    def test_packed_count_is_reduced_before_the_optimizer_steps(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import kempnerforge.training.loop as loop

        monkeypatch.setattr(loop.dist, "is_initialized", lambda: False)
        events: list[str] = []
        counted = loop._step_counts

        def recording(session: TrainingSession, result: loop.StepResult) -> tuple[int, int, int]:
            events.append("count")
            return counted(session, result)

        monkeypatch.setattr(loop, "_step_counts", recording)
        session = make_session(
            make_config(max_steps=1),
            step_fn=lambda _session, _step: loop.StepResult(loss=1.0, grad_norm=0.5, tokens=5),
        )
        stepped = session.optimizer.step

        def stepping(*args, **kwargs):
            events.append("optimizer")
            return stepped(*args, **kwargs)

        monkeypatch.setattr(session.optimizer, "step", stepping)
        step, tokens_seen = run_training_loop(session)
        assert events == ["count", "optimizer"]
        assert (step, tokens_seen) == (1, 5)

    def test_default_dp_size_is_one_not_zero(self):
        assert DataPipeline().dp_size == 1


class TestTokensCountTheBatch:
    """tokens_in_step counts the positions the model ran, not ``train.seq_len`` per row.

    A VLM row holds the image positions in the residual stream plus the text padded
    to ``vlm.max_text_len``, which can be shorter than ``train.seq_len``.
    """

    @staticmethod
    def _end_steps(monkeypatch, session) -> list[dict]:
        calls: list[dict] = []
        end_step = session.tracker.end_step
        monkeypatch.setattr(
            session.tracker, "end_step", lambda **k: (calls.append(k), end_step(**k))[1]
        )
        return calls

    @staticmethod
    def _vlm_session(grad_accum_steps: int = 1, dp_size: int = 1):
        batch = {
            "pixel_values": torch.zeros(2, 3, 4, 4),
            "input_ids": torch.zeros(2, 4, dtype=torch.long),
            "labels": torch.zeros(2, 4, dtype=torch.long),
        }
        model = TinyVlmModel()
        model.num_image_tokens = 8
        return make_session(
            make_config(max_steps=1, seq_len=64, grad_accum_steps=grad_accum_steps),
            model=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.0),
            data=DataPipeline(dataloader=[batch], dp_size=dp_size),
            step_fn=vlm_step,
        )

    def test_vlm_counts_the_image_and_text_positions(self, monkeypatch):
        session = self._vlm_session(grad_accum_steps=2, dp_size=3)
        calls = self._end_steps(monkeypatch, session)
        _, tokens_seen = run_training_loop(session)
        assert calls[0]["tokens_in_step"] == 2 * 2 * (8 + 4) * 3
        assert tokens_seen == 2 * 2 * (8 + 4) * 3

    def test_vlm_hands_the_tracker_the_row_length(self, monkeypatch):
        session = self._vlm_session()
        calls = self._end_steps(monkeypatch, session)
        run_training_loop(session)
        assert calls[0]["seq_len"] == 8 + 4

    def test_text_counts_the_rows_it_ran(self, monkeypatch):
        batch = {
            "input_ids": torch.zeros(2, 3, dtype=torch.long),
            "labels": torch.zeros(2, 3, dtype=torch.long),
        }
        session = make_session(
            make_config(max_steps=1, seq_len=4),
            data=DataPipeline(dataloader=[batch], dp_size=2),
        )
        calls = self._end_steps(monkeypatch, session)
        run_training_loop(session)
        assert calls[0]["tokens_in_step"] == 2 * 3 * 2
        assert calls[0]["seq_len"] == 3

    def test_a_step_body_without_a_count_falls_back_to_the_config(self, monkeypatch):
        from kempnerforge.training.loop import StepResult

        config = make_config(max_steps=1, grad_accum_steps=2)
        session = make_session(
            config,
            data=DataPipeline(dp_size=4),
            step_fn=lambda _s, _i: StepResult(loss=1.0, grad_norm=0.5),
        )
        calls = self._end_steps(monkeypatch, session)
        run_training_loop(session)
        tc = config.train
        assert calls[0]["tokens_in_step"] == tc.batch_size * tc.seq_len * 2 * 4
        assert calls[0]["seq_len"] is None


class TestVlmDataMetrics:
    """A VLM step counts its documents, image and text tokens, and encoder images (#444)."""

    @staticmethod
    def _padded(frames: int | None = None) -> dict[str, torch.Tensor]:
        shape = (3, 3, 4, 4) if frames is None else (3, frames, 3, 4, 4)
        return {
            "pixel_values": torch.zeros(shape),
            "input_ids": torch.zeros(3, 4, dtype=torch.long),
            "labels": torch.zeros(3, 4, dtype=torch.long),
            "text_len": torch.tensor([4, 2, 3]),
        }

    def _session(self, batch, max_steps: int = 1, grad_accum_steps: int = 1):
        from kempnerforge.config.schema import AdapterConfig, VisionEncoderConfig, VLMConfig

        model = TinyVlmModel()
        model.num_image_tokens = 8
        config = make_config(max_steps=max_steps, grad_accum_steps=grad_accum_steps)
        config.metrics.log_interval = 1
        config.vision_encoder = VisionEncoderConfig(type="random", feature_dim=8, num_tokens=8)
        config.adapter = AdapterConfig()
        config.vlm = VLMConfig(max_text_len=4)
        return make_session(
            config,
            model=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.0),
            data=DataPipeline(dataloader=[batch]),
            step_fn=vlm_step,
        )

    def test_a_padded_batch_counts_its_rows_and_real_images(self):
        from kempnerforge.training.loop import _batch_counts

        batch = self._padded()
        batch["frame_mask"] = torch.tensor([[True], [False], [True]])
        assert _batch_counts(batch, 8) == (3, 2 * 8, 4 + 2 + 3, 3)

    def test_a_padded_video_batch_counts_real_frames(self):
        from kempnerforge.training.loop import _batch_counts

        batch = self._padded(frames=4)
        batch["frame_mask"] = torch.tensor([[True] * 4, [True, True, False, False], [True] * 4])
        assert _batch_counts(batch, 4 * 5) == (3, 10 * 5, 9, 3 * 4)

    def test_a_padded_batch_without_text_len_gives_no_text_count(self):
        from kempnerforge.training.loop import _batch_counts

        batch = self._padded()
        del batch["text_len"]
        assert _batch_counts(batch, 8) == (3, 3 * 8, None, 3)

    def test_a_packed_batch_counts_each_document_even_in_a_full_row(self):
        from kempnerforge.data.vlm_dataset import pack_vlm_samples
        from kempnerforge.training.loop import _batch_counts

        samples = [
            {
                "pixel_values": torch.zeros(3, 4, 4),
                "input_ids": torch.arange(1, 7),
                "labels": torch.arange(1, 7),
                "text_len": torch.tensor(n),
            }
            for n in (3, 5, 2)
        ]
        batch = pack_vlm_samples(samples, seq_len=16, tokens_per_image=4, pad_id=0)
        assert batch["input_ids"].shape[0] == 2
        assert _batch_counts(batch, 0) == (3, 3 * 4, 3 + 5 + 2, 3)

    def test_image_tokens_are_the_adapters_output_even_outside_the_residual_stream(self):
        """Cross-Attention puts no image positions in the residual stream, yet attends to them."""
        from kempnerforge.training.loop import _batch_counts

        batch = self._padded()
        batch["frame_mask"] = torch.tensor([[True], [False], [True]])
        assert _batch_counts(batch, 0, tokens_per_image=4)[1] == 2 * 4

    def test_a_cross_attention_step_counts_the_adapters_tokens(self):
        """With no image positions in the residual stream, the adapter's output still counts."""
        import types

        batch = self._padded()
        batch["frame_mask"] = torch.tensor([[True], [False], [True]])
        session = self._session(batch)
        session.model.num_image_tokens = 0
        session.model.vision_encoder = types.SimpleNamespace(num_tokens=16)
        session.model.adapter = types.SimpleNamespace(output_num_tokens=lambda n: n // 4)
        assert vlm_step(session, 0).image_tokens == 2 * 4

    def test_a_packed_batch_without_images_runs_one_blank_image(self):
        from kempnerforge.data.vlm_dataset import pack_vlm_samples
        from kempnerforge.training.loop import _batch_counts

        sample = {
            "pixel_values": torch.zeros(0, 3, 4, 4),
            "input_ids": torch.arange(1, 7),
            "labels": torch.arange(1, 7),
            "text_len": torch.tensor(4),
        }
        batch = pack_vlm_samples([sample], seq_len=16, tokens_per_image=4, pad_id=0)
        assert _batch_counts(batch, 0) == (1, 0, 4, 1)

    def test_the_vision_flops_are_the_steps_own_before_a_freeze_stage(self, monkeypatch):
        import kempnerforge.training.loop as loop

        frozen = {"now": False}
        monkeypatch.setattr(
            loop, "vision_flops_per_image", lambda _m: 1.0 if frozen["now"] else 3.0
        )
        transitions = loop._apply_step_transitions

        def freezing(session, step):
            frozen["now"] = True
            transitions(session, step)

        monkeypatch.setattr(loop, "_apply_step_transitions", freezing)
        session = self._session(self._padded())
        calls = TestTokensCountTheBatch._end_steps(monkeypatch, session)
        run_training_loop(session)
        assert calls[0]["vision_flops"] == 3 * 3.0

    def test_the_step_adds_its_micro_steps(self):
        session = self._session(self._padded(), grad_accum_steps=2)
        result = vlm_step(session, 0)
        counts = (result.documents, result.image_tokens, result.document_text_tokens)
        assert counts == (2 * 3, 2 * 3 * 8, 2 * 9)
        assert result.encoder_images == 2 * 3

    def test_documents_seen_adds_up_from_the_resumed_count_and_is_logged_and_saved(self):
        session = self._session(self._padded(), max_steps=2)
        session.documents_seen = 10
        logged: list[dict] = []
        session.tracker.log_eval = lambda m, s: logged.append(m)  # type: ignore[method-assign]
        run_training_loop(session)
        assert session.documents_seen == 10 + 2 * 3
        data = [m for m in logged if "data/documents_seen" in m]
        assert [m["data/documents_seen"] for m in data] == [13.0, 16.0]
        assert data[-1]["data/image_tokens"] == 3 * 8.0
        assert data[-1]["data/text_tokens"] == 9.0
        assert session.checkpointer.saves[-1][2]["documents_seen"] == 16

    def test_a_text_run_counts_no_documents(self):
        session = make_session(make_config(max_steps=1))
        run_training_loop(session)
        assert session.documents_seen is None
        assert "documents_seen" not in session.checkpointer.saves[-1][2]

    def test_the_loop_hands_the_tracker_the_vision_flops_of_a_vlm_step(self, monkeypatch):
        import kempnerforge.training.loop as loop

        monkeypatch.setattr(loop, "vision_flops_per_image", lambda _model: 100.0)
        session = self._session(self._padded())
        calls = TestTokensCountTheBatch._end_steps(monkeypatch, session)
        run_training_loop(session)
        assert calls[0]["vision_flops"] == 3 * 100.0
        text = make_session(make_config(max_steps=1))
        calls = TestTokensCountTheBatch._end_steps(monkeypatch, text)
        run_training_loop(text)
        assert calls[0]["vision_flops"] is None

    def test_checkpoint_extra_saves_documents_seen_when_given(self):
        config = make_config()
        assert checkpoint_extra(config, 3, PhaseState(), 7)["documents_seen"] == 7
        assert "documents_seen" not in checkpoint_extra(config, 3, PhaseState())


class TestPhaseTemperatureReachesSampler:
    """`config.data.mix_temperature` -> PhaseState.temperature -> update_weights.

    These lines are already line-covered, so coverage would never flag a
    regression here; only an assertion on the value can. Dropping the
    propagation silently re-weights the mixture.
    """

    def _config(self, temperature: float) -> JobConfig:
        config = make_config()
        config.data = DataConfig(
            phases=[TrainingPhase(start_step=2, dataset_weights={"a": 9.0})],
            mix_temperature=temperature,
        )
        return config

    def test_build_captures_the_configured_temperature(self):
        state = build_phase_state(self._config(0.25), _mixture_pipeline(), step=0)
        assert state.temperature == 0.25

    def test_transition_passes_it_to_the_sampler(self):
        data = _mixture_pipeline()
        state = build_phase_state(self._config(0.25), data, step=0)
        assert advance_phases(state, data, 2) is True
        weights, temperature = data.mixture_sampler.calls[-1]  # type: ignore[union-attr]
        assert temperature == 0.25
        assert weights == [9.0, 3.0]

    def test_resume_replay_passes_it_too(self):
        data = _mixture_pipeline()
        build_phase_state(self._config(0.5), data, step=5)
        _, temperature = data.mixture_sampler.calls[-1]  # type: ignore[union-attr]
        assert temperature == 0.5


class FakeSubMesh:
    def __init__(self, key, coords=(0, 1)) -> None:
        self.key = key
        self.coords = coords

    def get_group(self):
        return f"group:{self.key}"

    def get_local_rank(self) -> int:
        return self.coords[0]

    def size(self) -> int:
        return self.coords[1]


class FakeMesh:
    """Enough DeviceMesh surface for the build phases to run on CPU.

    ``coords`` maps a dimension name to its (local rank, size); any other
    dimension or slice reports (0, 1).
    """

    def __init__(self, dims=("pp", "dp_shard"), coords=None) -> None:
        self.mesh_dim_names = dims
        self.coords = coords or {}
        self.sliced: list = []

    def __getitem__(self, key):
        self.sliced.append(key)
        return FakeSubMesh(key, self.coords.get(key, (0, 1)))

    def get_local_rank(self, name) -> int:
        return self.coords.get(name, (0, 1))[0]


class FakeStageModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.inited = False
        self.emptied_to = None

    def init_weights_and_freqs(self) -> None:
        self.inited = True

    def to_empty(self, *, device):  # type: ignore[override]
        self.emptied_to = device
        return self


def _pp_runtime(mesh=None) -> RuntimeContext:
    return dataclasses.replace(_runtime(), device_mesh=mesh or FakeMesh())


def _stub_pp(monkeypatch, stage: FakeStageModule, calls: dict):
    """Neutralize every parallelism call build_model makes on the PP path."""
    import kempnerforge.distributed.pipeline_parallel as pp
    import kempnerforge.training.entry as entry

    monkeypatch.setattr(pp, "build_stage_module", lambda cfg, r, s, **k: stage)
    monkeypatch.setattr(pp, "get_pp_rank", lambda _m: 1)
    monkeypatch.setattr(pp, "get_pp_size", lambda _m: 2)
    monkeypatch.setattr(pp, "build_pipeline_stage", lambda *a, **k: "STAGE")

    def _sched(**k):
        calls["schedule_kwargs"] = k
        return "SCHED"

    monkeypatch.setattr(pp, "build_pipeline_schedule", _sched)
    for name in ("apply_tensor_parallel", "apply_float8", "apply_ac", "apply_fsdp2"):
        monkeypatch.setattr(entry, name, lambda *a, _n=name, **k: calls.setdefault(_n, True))
    return entry


class TestBuildModel:
    def test_non_pp_delegates_and_returns_no_pipeline(self, monkeypatch):
        import kempnerforge.training.entry as entry

        seen: dict = {}

        def fake_build(model_config, device, mesh, **kw):
            seen.update(kw)
            seen["device"] = device
            seen["mesh"] = mesh
            return "MODEL"

        monkeypatch.setattr(entry, "build_parallel_model", fake_build)
        config = make_config()
        model, pipeline = entry.build_model(config, _runtime(), lambda a, b: a)

        assert (model, pipeline) == ("MODEL", None)
        assert seen["param_dtype"] == config.train.param_dtype
        assert seen["compile_model"] is config.train.compile_model
        assert seen["fp8"] is config.train.is_fp8
        assert seen["frames_per_clip"] == 1
        assert seen["mesh"] is None

    def test_non_pp_threads_frames_per_clip_from_video_config(self, monkeypatch):
        import kempnerforge.training.entry as entry
        from kempnerforge.config.video import VideoConfig

        seen: dict = {}
        monkeypatch.setattr(
            entry, "build_parallel_model", lambda *a, **k: seen.update(k) or "MODEL"
        )
        config = make_config()
        config.video = VideoConfig(max_frames=6, min_frames=1, frame_size=16)
        entry.build_model(config, _runtime(), lambda a, b: a)
        assert seen["frames_per_clip"] == 6

    def test_non_pp_keeps_one_frame_per_clip_under_an_image_cap(self, monkeypatch):
        """The cap sizes rows, not the clip the prefix route checks, so eval takes one image."""
        import kempnerforge.training.entry as entry

        seen: dict = {}
        monkeypatch.setattr(
            entry, "build_parallel_model", lambda *a, **k: seen.update(k) or "MODEL"
        )
        config = _vlm_config()
        config.data = DataConfig(hf_max_images=3, num_workers=0)
        entry.build_model(config, _runtime(), lambda a, b: a)
        assert seen["frames_per_clip"] == 1

    def test_non_pp_sizes_the_model_for_the_tiled_views(self, monkeypatch):
        """A 2 × 2 grid without the whole image is four views per sample."""
        import kempnerforge.training.entry as entry

        seen: dict = {}
        monkeypatch.setattr(
            entry, "build_parallel_model", lambda *a, **k: seen.update(k) or "MODEL"
        )
        config = _vlm_config(tile_grid=2, tile_global=False)
        entry.build_model(config, _runtime(), lambda a, b: a)
        assert seen["frames_per_clip"] == 4

    def test_pp_builds_a_bundle_from_the_mesh(self, monkeypatch):
        stage, calls = FakeStageModule(), {}
        entry = _stub_pp(monkeypatch, stage, calls)
        config = make_config()
        config.distributed.pp = 2

        model, pipeline = entry.build_model(config, _pp_runtime(), "LOSS")

        assert pipeline is not None
        assert (pipeline.rank, pipeline.size) == (1, 2)
        assert pipeline.schedule == "SCHED"
        assert calls["schedule_kwargs"]["n_microbatches"] == config.train.grad_accum_steps
        assert calls["schedule_kwargs"]["loss_fn"] == "LOSS"
        assert model is stage

    def test_pp_without_tp_skips_meta_init(self, monkeypatch):
        stage, calls = FakeStageModule(), {}
        entry = _stub_pp(monkeypatch, stage, calls)
        config = make_config()
        config.distributed.pp = 2
        entry.build_model(config, _pp_runtime(FakeMesh(("pp", "dp_shard"))), "LOSS")
        assert "apply_tensor_parallel" not in calls
        assert stage.inited is False

    def test_pp_with_tp_takes_the_meta_device_path(self, monkeypatch):
        stage, calls = FakeStageModule(), {}
        entry = _stub_pp(monkeypatch, stage, calls)
        config = make_config()
        config.distributed.pp = 2
        entry.build_model(config, _pp_runtime(FakeMesh(("pp", "tp"))), "LOSS")
        assert calls.get("apply_tensor_parallel") is True
        assert stage.inited is True
        assert stage.emptied_to is not None

    def test_pp_with_tp_converts_to_float8_before_tensor_parallelism(self, monkeypatch):
        """A stage under TP takes Float8 first, sized by the TP degree, as the other builds do."""
        stage, calls = FakeStageModule(), {}
        entry = _stub_pp(monkeypatch, stage, calls)
        order: list = []
        for name in ("apply_float8", "apply_tensor_parallel"):
            monkeypatch.setattr(entry, name, lambda *a, _n=name, **k: order.append((_n, k)))
        config = make_config()
        config.distributed.pp = 2
        config.train.compute_precision = "fp8"
        mesh = FakeMesh(("pp", "tp"), coords={"tp": (0, 2)})
        entry.build_model(config, _pp_runtime(mesh), "LOSS")
        assert order == [("apply_float8", {"tp": 2}), ("apply_tensor_parallel", {})]

    @pytest.mark.parametrize(
        ("fp32_master_weights", "dtype"), [(False, torch.bfloat16), (True, torch.float32)]
    )
    def test_parameters_are_stored_in_the_master_dtype(
        self, fp32_master_weights: bool, dtype: torch.dtype
    ) -> None:
        import kempnerforge.training.entry as entry

        config = make_config(fp32_master_weights=fp32_master_weights)
        model, _ = entry.build_model(config, _runtime(), lambda a, b: a)
        assert {p.dtype for p in model.parameters()} == {dtype}

    @pytest.mark.parametrize("dims", [("pp", "dp_shard"), ("pp", "tp")])
    @pytest.mark.parametrize(
        ("fp32_master_weights", "dtype"), [(False, torch.bfloat16), (True, torch.float32)]
    )
    def test_pp_stage_is_stored_in_the_master_dtype(
        self, monkeypatch, dims: tuple[str, str], fp32_master_weights: bool, dtype: torch.dtype
    ) -> None:
        stage, calls = FakeStageModule(), {}
        entry = _stub_pp(monkeypatch, stage, calls)
        config = make_config(fp32_master_weights=fp32_master_weights)
        config.distributed.pp = 2
        entry.build_model(config, _pp_runtime(FakeMesh(dims)), "LOSS")
        assert {p.dtype for p in stage.parameters()} == {dtype}

    @pytest.mark.parametrize("dims", [("pp", "dp_shard"), ("pp", "tp")])
    def test_pp_stage_keeps_its_parameters_gathered_after_forward(
        self, monkeypatch, dims: tuple[str, str]
    ) -> None:
        """A stage runs every microbatch of a step, so it stays gathered after each forward."""
        import inspect

        from kempnerforge.distributed.parallel import apply_fsdp2

        stage, calls = FakeStageModule(), {}
        entry = _stub_pp(monkeypatch, stage, calls)
        signature = inspect.signature(apply_fsdp2)
        wraps: list[dict[str, Any]] = []

        def record(*args: Any, **kwargs: Any) -> None:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            wraps.append(bound.arguments)

        monkeypatch.setattr(entry, "apply_fsdp2", record)
        config = make_config()
        config.distributed.pp = 2
        entry.build_model(config, _pp_runtime(FakeMesh(dims)), "LOSS")
        assert [(w["model"], w["reshard_after_forward"]) for w in wraps] == [(stage, False)]

    @pytest.mark.parametrize("dims", [("pp", "dp_shard"), ("pp", "tp")])
    def test_pp_agrees_on_the_stage_build_on_the_runtime_device(self, monkeypatch, dims) -> None:
        """Every rank reports its stage build once, with the flags on its own device."""
        stage, calls = FakeStageModule(), {}
        entry = _stub_pp(monkeypatch, stage, calls)
        agreed: list = []
        monkeypatch.setattr(entry, "agree_across_ranks", lambda *a, **k: agreed.append((a, k)))
        config = make_config()
        config.distributed.pp = 2
        runtime = _pp_runtime(FakeMesh(dims))
        entry.build_model(config, runtime, "LOSS")
        assert agreed == [((None, "Pipeline stage build"), {"device": runtime.device})]

    @pytest.mark.parametrize("dims", [("pp", "dp_shard"), ("pp", "tp")])
    @pytest.mark.parametrize(
        ("step", "precision", "failure"),
        [
            ("apply_float8", "fp8", ValueError("Float8 converted 0 of 7 Linear layers")),
            ("apply_fsdp2", "bf16", RuntimeError("CUDA out of memory")),
        ],
        ids=["fp8-refusal", "bf16-runtime-error"],
    )
    def test_pp_takes_a_failed_stage_build_to_the_agreement(
        self, monkeypatch, dims, step, precision, failure
    ) -> None:
        """A stage whose build raises, an FP8 refusal or any other error, still reaches the
        agreement, with its error, which the agreement raises before any pipeline stage is
        made of it."""
        import kempnerforge.distributed.pipeline_parallel as pp

        stage, calls = FakeStageModule(), {}
        entry = _stub_pp(monkeypatch, stage, calls)
        agreed: list = []

        def refuse(*args: Any, **kwargs: Any) -> None:
            raise failure

        def agree(error: BaseException | None, what: str, **kwargs: Any) -> None:
            agreed.append(error)
            if error is not None:
                raise error

        monkeypatch.setattr(entry, step, refuse)
        monkeypatch.setattr(entry, "agree_across_ranks", agree)
        monkeypatch.setattr(
            pp, "build_pipeline_stage", lambda *a, **k: calls.setdefault("pipeline_stage", True)
        )
        config = make_config()
        config.distributed.pp = 2
        config.train.compute_precision = precision
        with pytest.raises(type(failure)) as raised:
            entry.build_model(config, _pp_runtime(FakeMesh(dims)), "LOSS")
        assert raised.value is failure
        assert agreed == [failure]
        assert "pipeline_stage" not in calls

    @pytest.mark.parametrize(
        ("dims", "initialized"), [(("pp", "dp_shard"), False), (("pp", "tp"), True)]
    )
    def test_pp_initializes_a_tp_stage_only_after_the_agreement(
        self, monkeypatch, dims, initialized
    ) -> None:
        """A stage built on the meta device under TP gets its weights after every rank has
        agreed on the build, since on a CUDA mesh DTensor's first random op broadcasts over the
        default process group, which a rank whose build raised would not join. A stage without
        TP is built with its weights."""
        stage, calls = FakeStageModule(), {}
        entry = _stub_pp(monkeypatch, stage, calls)
        order: list = []
        monkeypatch.setattr(entry, "agree_across_ranks", lambda *a, **k: order.append("agree"))
        monkeypatch.setattr(stage, "init_weights_and_freqs", lambda: order.append("init"))
        config = make_config()
        config.distributed.pp = 2
        entry.build_model(config, _pp_runtime(FakeMesh(dims)), "LOSS")
        assert order == (["agree", "init"] if initialized else ["agree"])

    def test_non_pp_build_runs_no_agreement(self, monkeypatch) -> None:
        """Only a pipeline build adds the agreement's collective."""
        import kempnerforge.training.entry as entry

        agreed: list = []
        monkeypatch.setattr(entry, "build_parallel_model", lambda *a, **k: "MODEL")
        monkeypatch.setattr(entry, "agree_across_ranks", lambda *a, **k: agreed.append(a))
        assert entry.build_model(make_config(), _runtime(), "LOSS") == ("MODEL", None)
        assert agreed == []

    def test_pp_without_a_mesh_raises_rather_than_asserting(self, monkeypatch):
        stage, calls = FakeStageModule(), {}
        entry = _stub_pp(monkeypatch, stage, calls)
        config = make_config()
        config.distributed.pp = 2
        with pytest.raises(RuntimeError, match="requires a device mesh"):
            entry.build_model(config, _runtime(), "LOSS")


class TestBuildCheckpointManager:
    def test_records_the_data_pipelines_partition(self, tmp_path):
        """The manager records the (dp_rank, dp_size) the data pipeline reads."""
        from kempnerforge.training.data_pipeline import build_data_pipeline
        from kempnerforge.training.entry import build_checkpoint_manager

        config = make_config()
        config.checkpoint.dir = str(tmp_path / "c")
        model = TinyTextModel()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)

        single = build_checkpoint_manager(config, _runtime(), model, opt, None)
        assert single._dp_info == (0, 1)

        mesh = FakeMesh(
            ("dp_replicate", "dp_shard", "tp"),
            coords={"dp_replicate": (1, 2), "dp_shard": (3, 4), "tp": (1, 2)},
        )
        runtime = dataclasses.replace(_runtime(), device_mesh=mesh)
        mgr = build_checkpoint_manager(config, runtime, model, opt, None)
        assert mgr._dp_info == (7, 8)
        assert {"dp_replicate", "dp_shard"} <= set(mesh.sliced)
        data = build_data_pipeline(config, runtime)
        assert (data.dp_rank, data.dp_size) == mgr._dp_info


class FakeResumeManager:
    """CheckpointManager surface restore_checkpoint actually uses."""

    def __init__(self, step=7, tokens=1234, extra=None, saved_step=7) -> None:
        self._ret = (step, tokens, extra or {})
        self._saved_step = saved_step
        self.load_kwargs: dict = {}
        self.peeked: list = []
        self.accepted_global_batch: int | None = None

    def peek_saved_step(self, path=None):
        self.peeked.append(path)
        return self._saved_step

    def load(self, **kw):
        self.load_kwargs = kw
        return self._ret

    def reseed_dropped_rng_state(self, seed: int, step: int) -> bool:
        return False

    def agree(self, error, what=""):
        if error is not None:
            raise error


def _entry_warnings(call):
    """Run ``call`` and return its result and the warnings the training entry logged."""
    import logging

    import kempnerforge.training.entry as entry

    records: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _Capture(level=logging.WARNING)
    entry.logger.addHandler(handler)
    try:
        result = call()
    finally:
        entry.logger.removeHandler(handler)
    return result, [r.getMessage() for r in records]


def _vlm_config(**vlm_kw) -> JobConfig:
    from kempnerforge.config.adapter import AdapterConfig
    from kempnerforge.config.vision import VisionEncoderConfig
    from kempnerforge.config.vlm import VLMConfig

    return JobConfig(
        model=ModelConfig(dim=64, n_layers=2, n_heads=4, vocab_size=256, max_seq_len=64),
        train=TrainConfig(batch_size=1, seq_len=64, max_steps=2),
        vision_encoder=VisionEncoderConfig(type="random", feature_dim=96, num_tokens=8),
        adapter=AdapterConfig(),
        vlm=VLMConfig(max_text_len=32, **vlm_kw),
    )


class TestRestoreCheckpoint:
    @pytest.mark.parametrize(("pp", "expected"), [(1, None), (2, 2), (4, 4)])
    def test_resolution_gets_the_pipeline_degree(self, monkeypatch, pp, expected):
        """The step_N scan needs the stage count to see a stage that never saved."""
        import kempnerforge.training.entry as entry

        seen: list = []
        monkeypatch.setattr(
            entry, "resolve_resume_path", lambda _d, num_stages=None: seen.append(num_stages)
        )
        config = make_config()
        config.distributed.pp = pp
        mgr = FakeResumeManager(step=0, tokens=0)
        assert entry.restore_checkpoint(config, TinyTextModel(), None, mgr) == (0, 0)
        assert seen == [expected]

    def test_no_checkpoint_and_no_load_path_starts_from_scratch(self, monkeypatch):
        import kempnerforge.training.entry as entry

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: None)
        mgr = FakeResumeManager()
        assert entry.restore_checkpoint(make_config(), TinyTextModel(), None, mgr) == (0, 0)
        assert mgr.load_kwargs == {}

    def test_resume_returns_the_managers_step_and_tokens(self, monkeypatch, tmp_path):
        import kempnerforge.training.entry as entry

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: tmp_path / "step_7")
        mgr = FakeResumeManager(step=7, tokens=999)
        assert entry.restore_checkpoint(make_config(), TinyTextModel(), "SCHED", mgr) == (7, 999)
        assert mgr.load_kwargs["scheduler"] == "SCHED"
        assert mgr.load_kwargs["vlm_freeze_expected"] is None

    def test_load_path_alone_triggers_a_resume(self, monkeypatch):
        import kempnerforge.training.entry as entry

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: None)
        config = make_config()
        config.checkpoint.load_path = "/somewhere/step_3"
        mgr = FakeResumeManager(step=3, tokens=30)
        assert entry.restore_checkpoint(config, TinyTextModel(), None, mgr) == (3, 30)
        assert mgr.load_kwargs["path"] is None

    def test_metrics_run_ids_are_restored_onto_the_config(self, monkeypatch, tmp_path):
        """An auto-resume continues the saved runs, so it adds no warm-start tags."""
        import kempnerforge.training.entry as entry

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: tmp_path / "s")
        config = make_config()
        config.metrics.enable_mlflow = True
        mgr = FakeResumeManager(extra={"wandb_run_id": "W1", "mlflow_run_id": "M1"})
        entry.restore_checkpoint(config, TinyTextModel(), None, mgr)
        assert config.metrics.wandb_run_id == "W1"
        assert config.metrics.mlflow_run_id == "M1"
        assert config.metrics.mlflow_tags == {}

    @pytest.mark.parametrize("load_path", [False, True], ids=["resume", "warm_start"])
    def test_the_load_compares_the_runs_plugins_list(self, monkeypatch, tmp_path, load_path):
        """restore_checkpoint hands the manager a copy of the run's plugins list to compare
        before it reads any state."""
        import kempnerforge.training.entry as entry

        resume = None if load_path else tmp_path / "step_7"
        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: resume)
        config = make_config()
        config.plugins = ["pkg.big"]
        config.checkpoint.load_path = str(tmp_path / "step_7") if load_path else None
        mgr = FakeResumeManager()
        entry.restore_checkpoint(config, TinyTextModel(), None, mgr)
        assert mgr.load_kwargs["plugins_expected"] == ["pkg.big"]
        assert mgr.load_kwargs["plugins_expected"] is not config.plugins

    def test_absent_run_ids_do_not_clobber_existing_ones(self, monkeypatch, tmp_path):
        import kempnerforge.training.entry as entry

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: tmp_path / "s")
        config = make_config()
        config.metrics.wandb_run_id = "KEEP"
        entry.restore_checkpoint(config, TinyTextModel(), None, FakeResumeManager(extra={}))
        assert config.metrics.wandb_run_id == "KEEP"

    @staticmethod
    def _warm_start(monkeypatch, tmp_path, extra, *, metadata=None, rank=0, link=None, **metrics):
        """Warm-start a config with MLflow on, and ``metrics`` set, from ``tmp_path/step_5``
        (a ``load_path`` with nothing in ``checkpoint.dir``); return the config and the source.

        ``metadata`` is the source's ``metadata.json``: a dict to write as JSON, or raw text.
        ``link`` names a symlink to the source, made under ``tmp_path`` and used as ``load_path``.
        """
        import kempnerforge.training.entry as entry

        source = tmp_path / "step_5"
        source.mkdir()
        if metadata is not None:
            text = metadata if isinstance(metadata, str) else json.dumps(metadata)
            (source / "metadata.json").write_text(text)
        load_path = source
        if link is not None:
            load_path = tmp_path / link
            load_path.symlink_to(source.name)
        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: None)
        if rank:
            monkeypatch.setattr(entry.dist, "is_initialized", lambda: True)
            monkeypatch.setattr(entry.dist, "get_rank", lambda: rank)
            monkeypatch.setattr(entry.dist, "broadcast_object_list", lambda lst, src=0: None)
        config = make_config()
        config.checkpoint.load_path = str(load_path)
        config.metrics.enable_mlflow = True
        for name, value in metrics.items():
            setattr(config.metrics, name, value)
        manager = FakeResumeManager(step=5, extra=extra)
        entry.restore_checkpoint(config, TinyTextModel(), None, manager)
        return config, source

    def test_a_warm_start_opens_new_tracking_runs(self, monkeypatch, tmp_path):
        """A load_path warm start is a new run (#511): the ids of the runs that saved its
        checkpoint stay unused, and its MLflow run is tagged with the checkpoint and that run."""
        extra = {"wandb_run_id": "W1", "mlflow_run_id": "M1"}
        config, source = self._warm_start(monkeypatch, tmp_path, extra, enable_wandb=True)
        assert (config.metrics.wandb_run_id, config.metrics.mlflow_run_id) == ("", "")
        assert config.metrics.mlflow_tags == {
            "kempnerforge.warm_start.checkpoint": str(source.resolve()),
            "kempnerforge.warm_start.source_run_id": "M1",
        }

    def test_a_warm_start_keeps_the_run_ids_its_config_sets(self, monkeypatch, tmp_path):
        """Naming a run in the config is how a warm start continues one on purpose."""
        extra = {"wandb_run_id": "W1", "mlflow_run_id": "M1"}
        config, _ = self._warm_start(
            monkeypatch, tmp_path, extra, wandb_run_id="MINE-W", mlflow_run_id="MINE-M"
        )
        assert (config.metrics.wandb_run_id, config.metrics.mlflow_run_id) == ("MINE-W", "MINE-M")

    def test_a_warm_start_names_the_run_its_checkpoint_sidecar_records(self, monkeypatch, tmp_path):
        """The sidecar names the source run even when train_state.pt is not loaded."""
        metadata = {"step": 5, "tracking": [{"backend": "mlflow", "run_id": "FROM-SIDECAR"}]}
        config, _ = self._warm_start(monkeypatch, tmp_path, {}, metadata=metadata)
        tag = config.metrics.mlflow_tags["kempnerforge.warm_start.source_run_id"]
        assert tag == "FROM-SIDECAR"

    @pytest.mark.parametrize(
        "tracking",
        [
            [{"backend": "mlflow", "run_id": "FROM-SIDECAR"}],
            [
                {"backend": "wandb", "run_id": "W-SIDECAR"},
                {"backend": "mlflow", "run_id": "FROM-SIDECAR"},
            ],
        ],
        ids=["over-the-train-state", "after-a-wandb-record"],
    )
    def test_the_sidecars_mlflow_record_names_the_source_run(self, monkeypatch, tmp_path, tracking):
        """The sidecar's ``mlflow`` record wins over the train state's id and any other record."""
        extra = {"mlflow_run_id": "M1"}
        metadata = {"step": 5, "tracking": tracking}
        config, _ = self._warm_start(monkeypatch, tmp_path, extra, metadata=metadata)
        tag = config.metrics.mlflow_tags["kempnerforge.warm_start.source_run_id"]
        assert tag == "FROM-SIDECAR"

    def test_the_checkpoint_tag_is_the_directory_a_symlinked_load_path_names(
        self, monkeypatch, tmp_path
    ):
        """A load_path through ``latest`` is tagged with the step directory it points at."""
        config, source = self._warm_start(monkeypatch, tmp_path, {}, link="latest")
        assert config.checkpoint.load_path == str(tmp_path / "latest")
        tag = config.metrics.mlflow_tags["kempnerforge.warm_start.checkpoint"]
        assert tag == str(source.resolve())

    @pytest.mark.parametrize(
        "metadata",
        [
            "{not json",
            "[]",
            '{"tracking": "mlflow"}',
            '{"tracking": [5]}',
            '{"tracking": [{"backend": "mlflow", "run_id": " "}]}',
        ],
        ids=["malformed", "not-an-object", "not-a-list", "entry-not-an-object", "blank-run-id"],
    )
    def test_an_unusable_sidecar_falls_back_to_the_train_state(
        self, monkeypatch, tmp_path, metadata
    ):
        """Reading the sidecar never raises: only rank 0 reads it, after the load's collectives."""
        extra = {"mlflow_run_id": "M1"}
        config, _ = self._warm_start(monkeypatch, tmp_path, extra, metadata=metadata)
        assert config.metrics.mlflow_tags["kempnerforge.warm_start.source_run_id"] == "M1"

    def test_a_warm_start_without_a_source_run_tags_only_the_checkpoint(
        self, monkeypatch, tmp_path
    ):
        config, source = self._warm_start(monkeypatch, tmp_path, {}, metadata={"step": 5})
        assert config.metrics.mlflow_tags == {
            "kempnerforge.warm_start.checkpoint": str(source.resolve())
        }

    def test_a_configured_tag_wins_over_a_warm_start_tag(self, monkeypatch, tmp_path):
        tags = {"kempnerforge.warm_start.source_run_id": "mine", "team": "vlm"}
        config, _ = self._warm_start(
            monkeypatch, tmp_path, {"mlflow_run_id": "M1"}, mlflow_tags=tags
        )
        assert config.metrics.mlflow_tags["kempnerforge.warm_start.source_run_id"] == "mine"
        assert config.metrics.mlflow_tags["team"] == "vlm"

    def test_a_warm_start_without_mlflow_adds_no_tags(self, monkeypatch, tmp_path):
        extra = {"wandb_run_id": "W1", "mlflow_run_id": "M1"}
        config, _ = self._warm_start(monkeypatch, tmp_path, extra, enable_mlflow=False)
        assert config.metrics.mlflow_tags == {}
        assert (config.metrics.wandb_run_id, config.metrics.mlflow_run_id) == ("", "")

    def test_only_rank_zero_tags_a_warm_start(self, monkeypatch, tmp_path):
        config, _ = self._warm_start(monkeypatch, tmp_path, {"mlflow_run_id": "M1"}, rank=1)
        assert config.metrics.mlflow_tags == {}
        assert config.metrics.mlflow_run_id == ""

    @pytest.mark.parametrize(
        ("metrics", "named"),
        [
            ({"enable_wandb": True}, ["mlflow_run_id=M1", "wandb_run_id=W1"]),
            ({"enable_wandb": True, "mlflow_run_id": "MINE"}, ["wandb_run_id=W1"]),
            ({"enable_mlflow": False}, []),
        ],
        ids=["both-backends", "mlflow-run-named-in-config", "no-backend"],
    )
    def test_a_warm_start_says_which_saved_runs_it_does_not_continue(
        self, monkeypatch, tmp_path, metrics, named
    ):
        import kempnerforge.training.entry as entry

        seen: list[str] = []
        monkeypatch.setattr(entry.logger, "info", lambda msg, *a, **k: seen.append(str(msg)))
        extra = {"wandb_run_id": "W1", "mlflow_run_id": "M1"}
        self._warm_start(monkeypatch, tmp_path, extra, **metrics)
        lines = [m for m in seen if m.startswith("Warm start from")]
        assert len(lines) == (1 if named else 0)
        for item in ("mlflow_run_id=M1", "wandb_run_id=W1"):
            assert any(item in line for line in lines) == (item in named)

    def test_a_weights_only_warm_start_names_the_mlflow_run_its_sidecar_records(
        self, monkeypatch, tmp_path
    ):
        """A load that skips train_state.pt has no ``extra``, so the sidecar names the run."""
        import kempnerforge.training.entry as entry

        seen: list[str] = []
        monkeypatch.setattr(entry.logger, "info", lambda msg, *a, **k: seen.append(str(msg)))
        metadata = {"step": 5, "tracking": [{"backend": "mlflow", "run_id": "FROM-SIDECAR"}]}
        self._warm_start(monkeypatch, tmp_path, {}, metadata=metadata)
        (line,) = [m for m in seen if m.startswith("Warm start from")]
        assert "mlflow_run_id=FROM-SIDECAR" in line

    def test_vlm_resume_expects_the_freeze_at_the_step_load_settles_on(self, monkeypatch, tmp_path):
        """No rank reads the saved step on its own before load: load calls the expectation
        with the step of the checkpoint it settles on, as rank 0 read it."""
        import kempnerforge.training.entry as entry
        from kempnerforge.training.freeze import freeze_meta_at_step

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: tmp_path / "s")
        config = _vlm_config()
        mgr = FakeResumeManager(saved_step=11)
        entry.restore_checkpoint(config, TinyTextModel(), None, mgr)
        assert mgr.peeked == []
        expected = mgr.load_kwargs["vlm_freeze_expected"]
        assert expected(11) == freeze_meta_at_step(11, config.vlm)
        assert expected(0) == freeze_meta_at_step(0, config.vlm)

    def test_vlm_resume_takes_parameter_patterns(self, monkeypatch, tmp_path):
        """A resume compares and reapplies a freeze that names parameter patterns."""
        import kempnerforge.training.entry as entry
        from kempnerforge.config.vlm import FreezeSpec, FreezeStage
        from kempnerforge.training.freeze import freeze_meta_at_step

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: tmp_path / "s")
        applied: list = []
        monkeypatch.setattr(
            entry,
            "apply_freeze_specs",
            lambda m, specs, pat: applied.append([(s.module, s.frozen) for s in specs]),
        )
        config = _vlm_config(
            freeze=[FreezeSpec("transformer"), FreezeSpec("transformer.layers.1.*", False)],
            freeze_schedule=(FreezeStage(start_step=5, specs=(FreezeSpec("adapter.*", True),)),),
        )
        mgr = FakeResumeManager(step=9, saved_step=9)
        entry.restore_checkpoint(config, TinyTextModel(), None, mgr)
        expected = mgr.load_kwargs["vlm_freeze_expected"](9)
        assert expected == freeze_meta_at_step(9, config.vlm)
        assert {"module": "adapter.*", "frozen": True} in expected
        assert applied == [
            [("transformer", True), ("transformer.layers.1.*", False), ("adapter.*", True)]
        ]

    def test_a_pattern_freeze_saves_and_resumes_with_its_masks(self, tiny_vlm_configs, tmp_path):
        """A freeze that names parameter patterns saves, and a resume restores the weights,
        the AdamW moments and every parameter's requires_grad as the save had them."""
        from kempnerforge.checkpoint.manager import CheckpointManager
        from kempnerforge.config.vlm import FreezeSpec, FreezeStage, VLMConfig
        from kempnerforge.model.vlm import build_vlm_wrapper
        from kempnerforge.training.entry import restore_checkpoint
        from kempnerforge.training.freeze import apply_freeze_specs, effective_freeze

        mc, vision, adapter, _ = tiny_vlm_configs
        vlm = VLMConfig(
            max_text_len=32,
            freeze=[FreezeSpec("transformer"), FreezeSpec("transformer.layers.1.*", False)],
            freeze_schedule=(
                FreezeStage(start_step=2, specs=(FreezeSpec("transformer.layers.0.*", True),)),
            ),
        )
        config = JobConfig(
            model=mc,
            train=TrainConfig(batch_size=1, seq_len=64, max_steps=4),
            vision_encoder=vision,
            adapter=adapter,
            vlm=vlm,
            checkpoint=CheckpointConfig(dir=str(tmp_path / "ckpt")),
        )

        def build(seed: int) -> tuple[nn.Module, torch.optim.Optimizer]:
            torch.manual_seed(seed)
            model = build_vlm_wrapper(mc, vision, adapter, vlm)
            apply_freeze_specs(model, vlm.freeze, vlm.module_patterns)
            trainable = [p for p in model.parameters() if p.requires_grad]
            return model, torch.optim.AdamW(trainable, lr=1e-2)

        model, optimizer = build(seed=0)
        specs = effective_freeze(3, vlm.freeze, vlm.freeze_schedule)
        apply_freeze_specs(model, specs, vlm.module_patterns)
        sum(p.sum() for p in model.parameters() if p.requires_grad).backward()
        optimizer.step()
        masks = {name: p.requires_grad for name, p in model.named_parameters()}
        assert all(v for k, v in masks.items() if k.startswith("transformer.layers.1."))
        assert not any(v for k, v in masks.items() if k.startswith("transformer.layers.0."))
        CheckpointManager(config.checkpoint, model, optimizer).save(
            step=3, extra=checkpoint_extra(config, 3, PhaseState())
        )

        resumed, resumed_optimizer = build(seed=1)
        manager = CheckpointManager(config.checkpoint, resumed, resumed_optimizer)
        assert restore_checkpoint(config, resumed, None, manager)[0] == 3
        assert {name: p.requires_grad for name, p in resumed.named_parameters()} == masks
        pairs = zip(model.named_parameters(), resumed.parameters(), strict=True)
        for (name, p), q in pairs:
            assert torch.equal(p, q), name
            if p.requires_grad:
                for moment in ("exp_avg", "exp_avg_sq"):
                    resumed_moment = resumed_optimizer.state[q][moment]
                    assert torch.equal(optimizer.state[p][moment], resumed_moment), name

    def test_freeze_schedule_is_reapplied_at_the_resumed_step(self, monkeypatch, tmp_path):
        import kempnerforge.training.entry as entry
        from kempnerforge.config.vlm import FreezeSpec, FreezeStage

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: tmp_path / "s")
        applied: list = []
        monkeypatch.setattr(
            entry, "apply_freeze_specs", lambda m, specs, pat: applied.append(list(specs))
        )
        config = _vlm_config(
            freeze_schedule=(
                FreezeStage(start_step=5, specs=(FreezeSpec("vision_encoder", False),)),
            )
        )
        entry.restore_checkpoint(config, TinyTextModel(), None, FakeResumeManager(step=9))
        assert applied and applied[0][0].module == "vision_encoder"

    @pytest.mark.parametrize(
        ("resume_found", "load_path", "exclude", "want_exclude"),
        [
            (False, "/somewhere/converted", ["optimizer"], ["optimizer"]),
            (False, "/somewhere/converted", ["model"], ["model"]),
            (False, "/somewhere/converted", ["model", "optimizer"], ["model", "optimizer"]),
            (False, "/somewhere/converted", [], None),
            (
                False,
                "/somewhere/converted",
                ["optimizer", "train_state"],
                ["optimizer", "train_state"],
            ),
            (True, None, ["optimizer"], None),
            (True, "/somewhere/converted", ["optimizer", "train_state"], None),
            (True, None, [], None),
            (True, "/somewhere/converted", ["optimizer"], None),
            (True, "/somewhere/converted", ["model", "optimizer"], None),
            (True, "/somewhere/converted", [], None),
        ],
    )
    def test_exclude_from_loading_truth_table(
        self, monkeypatch, tmp_path, resume_found, load_path, exclude, want_exclude
    ):
        import kempnerforge.training.entry as entry

        resume = tmp_path / "step_7" if resume_found else None
        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: resume)
        config = make_config()
        config.checkpoint.load_path = load_path
        config.checkpoint.exclude_from_loading = exclude
        mgr = FakeResumeManager(step=7 if resume_found else 0, tokens=0)
        entry.restore_checkpoint(config, TinyTextModel(), None, mgr)
        assert mgr.load_kwargs["path"] == (str(resume) if resume_found else None)
        assert mgr.load_kwargs["exclude_keys"] == want_exclude
        assert mgr.load_kwargs["exact_resume"] is resume_found

    def test_resume_with_stale_load_path_restores_full_state(self, monkeypatch, tmp_path):
        """A requeued run keeps its warm-start config; the resume must still
        load the optimizer, or momentum silently resets mid-run."""
        import kempnerforge.training.entry as entry

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: tmp_path / "step_7")
        config = make_config()
        config.checkpoint.load_path = "/somewhere/converted"
        config.checkpoint.exclude_from_loading = ["optimizer"]
        mgr = FakeResumeManager(step=7, tokens=999)
        assert entry.restore_checkpoint(config, TinyTextModel(), None, mgr) == (7, 999)
        assert mgr.load_kwargs["path"] == str(tmp_path / "step_7")
        assert mgr.load_kwargs["exclude_keys"] is None

    def test_exclude_alone_does_not_trigger_a_load(self, monkeypatch):
        import kempnerforge.training.entry as entry

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: None)
        config = make_config()
        config.checkpoint.exclude_from_loading = ["optimizer"]
        mgr = FakeResumeManager()
        assert entry.restore_checkpoint(config, TinyTextModel(), None, mgr) == (0, 0)
        assert mgr.load_kwargs == {}

    def test_rank_zero_resolves_with_the_pipeline_degree(self, monkeypatch, tmp_path):
        """The distributed resolution also gets the stage count."""
        import kempnerforge.training.entry as entry

        seen: list = []
        chosen = tmp_path / "step_7"

        def resolve(_d, num_stages=None):
            seen.append(num_stages)
            return chosen

        monkeypatch.setattr(entry, "resolve_resume_path", resolve)
        monkeypatch.setattr(entry.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(entry.dist, "get_rank", lambda: 0)
        monkeypatch.setattr(entry.dist, "broadcast_object_list", lambda lst, src=0: None)
        config = make_config()
        config.distributed.pp = 2
        entry.restore_checkpoint(config, TinyTextModel(), None, FakeResumeManager())
        assert seen == [2]

    @pytest.mark.parametrize("rank", [0, 1])
    def test_only_rank_zero_resolves_the_resume_path(self, monkeypatch, tmp_path, rank):
        """Every rank must resume from the same checkpoint.

        Resolution stats ``.metadata`` to test durability, and on shared
        storage those stats can disagree briefly across ranks. A rank that
        disagrees resumes from a different step, or hangs in the collective
        load when it skips one the other ranks take. Only rank 0 looks, and
        its answer is broadcast.
        """
        import kempnerforge.training.entry as entry

        looked: list = []
        chosen = tmp_path / "step_7"
        monkeypatch.setattr(
            entry, "resolve_resume_path", lambda d, _n=None: looked.append(d) or chosen
        )
        monkeypatch.setattr(entry.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(entry.dist, "get_rank", lambda: rank)
        monkeypatch.setattr(
            entry.dist,
            "broadcast_object_list",
            lambda lst, src=0: lst.__setitem__(0, {"path": str(chosen), "error": None}),
        )

        mgr = FakeResumeManager(step=7, tokens=1234)
        assert entry.restore_checkpoint(make_config(), TinyTextModel(), None, mgr) == (7, 1234)
        assert mgr.load_kwargs["path"] == str(chosen)
        assert len(looked) == (1 if rank == 0 else 0), "non-zero ranks must not stat the tree"

    def test_rank_zero_shares_an_error_it_hits_while_resolving(self, monkeypatch):
        """Rank 0 broadcasts its error before raising it, and another rank raises one naming it."""
        import kempnerforge.training.entry as entry

        def resolve(_d, _n=None):
            raise PermissionError(13, "Permission denied", "/runs/a")

        sent: list = []
        rank = 0
        monkeypatch.setattr(entry, "resolve_resume_path", resolve)
        monkeypatch.setattr(entry.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(entry.dist, "get_rank", lambda: rank)

        def broadcast(objects, src=0):
            if rank == 0:
                sent.append(dict(objects[0]))
            else:
                objects[0] = sent[0]

        monkeypatch.setattr(entry.dist, "broadcast_object_list", broadcast)
        with pytest.raises(PermissionError, match="Permission denied"):
            entry.restore_checkpoint(make_config(), TinyTextModel(), None, FakeResumeManager())
        assert sent == [
            {"path": None, "error": "PermissionError: [Errno 13] Permission denied: '/runs/a'"}
        ]
        rank = 1
        with pytest.raises(RuntimeError, match="Rank 0 could not find the checkpoint to resume"):
            entry.restore_checkpoint(make_config(), TinyTextModel(), None, FakeResumeManager())

    def test_warm_start_exclude_leaves_the_vlm_freeze_check_alone(self, monkeypatch):
        """Excluding state keys does not skip the freeze-metadata check: load compares the
        freeze at the step the checkpoint records."""
        import kempnerforge.training.entry as entry
        from kempnerforge.training.freeze import freeze_meta_at_step

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: None)
        config = _vlm_config()
        config.checkpoint.load_path = "/somewhere/converted"
        config.checkpoint.exclude_from_loading = ["model"]
        mgr = FakeResumeManager(step=0, tokens=0, saved_step=None)
        entry.restore_checkpoint(config, TinyTextModel(), None, mgr)
        assert mgr.peeked == []
        assert mgr.load_kwargs["vlm_freeze_expected"](0) == freeze_meta_at_step(0, config.vlm)
        assert mgr.load_kwargs["exclude_keys"] == ["model"]

    def test_weights_only_warm_start_skips_the_freeze_check(self, monkeypatch):
        import kempnerforge.training.entry as entry

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: None)
        config = _vlm_config()
        config.checkpoint.load_path = "/runs/stage1/step_50000"
        config.checkpoint.exclude_from_loading = ["optimizer", "train_state"]
        mgr = FakeResumeManager(step=0, tokens=0, saved_step=50000)
        entry.restore_checkpoint(config, TinyTextModel(), None, mgr)
        assert mgr.peeked == []
        assert mgr.load_kwargs["vlm_freeze_expected"] is None
        assert mgr.load_kwargs["exclude_keys"] == ["optimizer", "train_state"]

    @pytest.mark.parametrize("wrapped", [False, True], ids=["plain_state_dict", "model_wrapper"])
    def test_mot_warm_start_runs_only_when_no_checkpoint_supplied_the_model(
        self, monkeypatch, tmp_path, wrapped
    ):
        import kempnerforge.training.entry as entry
        from kempnerforge.config.adapter import AdapterConfig
        from kempnerforge.config.vision import VisionEncoderConfig
        from kempnerforge.config.vlm import MoTConfig

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: tmp_path / "s")
        source = {"w": 1}
        monkeypatch.setattr(torch, "load", lambda *a, **k: {"model": source} if wrapped else source)
        copied: list = []
        monkeypatch.setattr(
            entry, "mot_warm_start_from_text_stack", lambda m, src: copied.append(src)
        )
        config = JobConfig(
            model=ModelConfig(dim=64, n_layers=2, n_heads=4, vocab_size=256, max_seq_len=64),
            train=TrainConfig(batch_size=1, seq_len=64, max_steps=2),
            vision_encoder=VisionEncoderConfig(type="random", feature_dim=96, num_tokens=8),
            adapter=AdapterConfig(),
            vlm=MoTConfig(
                max_text_len=32, mot_warm_start_from_text=True, mot_warm_start_path="/x.pt"
            ),
        )
        for step in (0, 4):
            entry.restore_checkpoint(config, TinyTextModel(), None, FakeResumeManager(step=step))
            assert copied == [], f"a resume at step {step} supplied the model"

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: None)
        config.checkpoint.load_path = str(tmp_path / "stage1")
        config.checkpoint.exclude_from_loading = ["optimizer", "train_state"]
        entry.restore_checkpoint(config, TinyTextModel(), None, FakeResumeManager(step=0))
        assert copied == []

        config.checkpoint.exclude_from_loading = ["model"]
        entry.restore_checkpoint(config, TinyTextModel(), None, FakeResumeManager(step=0))
        assert copied == [{"w": 1}]
        entry.restore_checkpoint(config, TinyTextModel(), None, FakeResumeManager(step=4))
        assert copied == [{"w": 1}] * 2, "a step-4 train state without the model needs the copy"

        copied.clear()
        config.checkpoint.load_path = None
        config.checkpoint.exclude_from_loading = []
        assert entry.restore_checkpoint(config, TinyTextModel(), None, FakeResumeManager()) == (
            0,
            0,
        )
        assert copied == [{"w": 1}]

    def test_a_resume_that_overrides_load_path_warns_naming_both(self, monkeypatch, tmp_path):
        """A rollback through ``load_path`` into a ``dir`` that has checkpoints resumes instead."""
        import kempnerforge.training.entry as entry

        resume = tmp_path / "run" / "step_7"
        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: resume)
        config = make_config()
        config.checkpoint.dir = str(tmp_path / "run")
        config.checkpoint.load_path = str(tmp_path / "run" / "step_3")
        mgr = FakeResumeManager(step=7, tokens=70)

        restored, warnings = _entry_warnings(
            lambda: entry.restore_checkpoint(config, TinyTextModel(), None, mgr)
        )

        assert restored == (7, 70)
        assert mgr.load_kwargs["path"] == str(resume)
        assert len(warnings) == 1, warnings
        for named in (
            f"checkpoint.load_path={tmp_path / 'run' / 'step_3'} is not used",
            f"checkpoint.dir={tmp_path / 'run'} already has a checkpoint",
            f"resuming {resume} takes precedence",
            "set checkpoint.dir to a new, empty directory",
        ):
            assert named in warnings[0], warnings[0]
        assert "exclude_from_loading" not in warnings[0]

    def test_the_warning_says_exclude_from_loading_is_not_applied(self, monkeypatch, tmp_path):
        """A weights-only warm start that a resume overrides restores full state, and says so."""
        import kempnerforge.training.entry as entry

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: tmp_path / "step_7")
        config = make_config()
        config.checkpoint.load_path = "/somewhere/converted"
        config.checkpoint.exclude_from_loading = ["optimizer"]
        mgr = FakeResumeManager(step=7, tokens=70)

        _, warnings = _entry_warnings(
            lambda: entry.restore_checkpoint(config, TinyTextModel(), None, mgr)
        )

        assert mgr.load_kwargs["exclude_keys"] is None
        assert len(warnings) == 1, warnings
        dropped = "checkpoint.exclude_from_loading=['optimizer'] is not applied either"
        assert dropped in warnings[0], warnings[0]

    @pytest.mark.parametrize(
        ("resume_found", "load_path"),
        [(True, None), (False, "/somewhere/converted")],
        ids=["resume_alone", "warm_start_alone"],
    )
    def test_no_warning_unless_a_resume_overrides_load_path(
        self, monkeypatch, tmp_path, resume_found, load_path
    ):
        import kempnerforge.training.entry as entry

        resume = tmp_path / "step_7" if resume_found else None
        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: resume)
        config = make_config()
        config.checkpoint.load_path = load_path

        _, warnings = _entry_warnings(
            lambda: entry.restore_checkpoint(config, TinyTextModel(), None, FakeResumeManager())
        )

        assert warnings == []

    @pytest.mark.parametrize("rank", [0, 1])
    def test_only_rank_zero_warns_that_load_path_is_not_used(self, monkeypatch, tmp_path, rank):
        import kempnerforge.training.entry as entry

        chosen = tmp_path / "step_7"
        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: chosen)
        monkeypatch.setattr(entry.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(entry.dist, "get_rank", lambda: rank)
        monkeypatch.setattr(
            entry.dist,
            "broadcast_object_list",
            lambda lst, src=0: lst.__setitem__(0, {"path": str(chosen), "error": None}),
        )
        config = make_config()
        config.checkpoint.load_path = "/somewhere/step_3"

        _, warnings = _entry_warnings(
            lambda: entry.restore_checkpoint(config, TinyTextModel(), None, FakeResumeManager())
        )

        assert len(warnings) == (1 if rank == 0 else 0), warnings

    @pytest.mark.parametrize("form", ["absolute", "relative", "latest"])
    def test_no_warning_when_load_path_is_the_resumed_checkpoint(self, monkeypatch, tmp_path, form):
        """``load_path`` naming the checkpoint the resume picks asks for what happens anyway."""
        import kempnerforge.training.entry as entry

        resume = tmp_path / "run" / "step_7"
        resume.mkdir(parents=True)
        (tmp_path / "run" / "latest").symlink_to(resume)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: resume)
        config = make_config()
        config.checkpoint.dir = str(tmp_path / "run")
        config.checkpoint.load_path = {
            "absolute": str(resume),
            "relative": "run/step_7",
            "latest": str(tmp_path / "run" / "latest"),
        }[form]

        _, warnings = _entry_warnings(
            lambda: entry.restore_checkpoint(config, TinyTextModel(), None, FakeResumeManager())
        )

        assert warnings == []

    def test_no_warning_when_a_relative_resume_path_is_load_path(self, monkeypatch, tmp_path):
        """A relative ``checkpoint.dir`` gives a relative resume path, compared by its target."""
        from pathlib import Path

        import kempnerforge.training.entry as entry

        (tmp_path / "run" / "step_7").mkdir(parents=True)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            entry, "resolve_resume_path", lambda _d, _n=None: Path("run") / "step_7"
        )
        config = make_config()
        config.checkpoint.dir = "run"
        config.checkpoint.load_path = str(tmp_path / "run" / "step_7")

        _, warnings = _entry_warnings(
            lambda: entry.restore_checkpoint(config, TinyTextModel(), None, FakeResumeManager())
        )

        assert warnings == []

    def test_the_resumed_checkpoint_with_exclusions_still_warns(self, monkeypatch, tmp_path):
        """The resume restores full state, so the exclusions ``load_path`` asked for are dropped."""
        import kempnerforge.training.entry as entry

        resume = tmp_path / "step_7"
        resume.mkdir()
        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: resume)
        config = make_config()
        config.checkpoint.load_path = str(resume)
        config.checkpoint.exclude_from_loading = ["optimizer"]

        _, warnings = _entry_warnings(
            lambda: entry.restore_checkpoint(config, TinyTextModel(), None, FakeResumeManager())
        )

        assert len(warnings) == 1, warnings
        assert "is not applied either" in warnings[0], warnings[0]

    @pytest.mark.parametrize("form", ["relative", "symlink"])
    def test_a_relative_or_linked_load_path_to_another_checkpoint_warns(
        self, monkeypatch, tmp_path, form
    ):
        import kempnerforge.training.entry as entry

        resume = tmp_path / "run" / "step_7"
        other = tmp_path / "run" / "step_3"
        resume.mkdir(parents=True)
        other.mkdir()
        (tmp_path / "rollback").symlink_to(other)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: resume)
        config = make_config()
        config.checkpoint.dir = str(tmp_path / "run")
        config.checkpoint.load_path = "run/step_3" if form == "relative" else "rollback"

        _, warnings = _entry_warnings(
            lambda: entry.restore_checkpoint(config, TinyTextModel(), None, FakeResumeManager())
        )

        assert len(warnings) == 1, warnings

    def test_a_looping_load_path_still_resumes_and_warns(self, monkeypatch, tmp_path):
        """Comparing the paths must not raise: only rank 0 does it, and the others would hang."""
        import kempnerforge.training.entry as entry

        (tmp_path / "a").symlink_to(tmp_path / "b")
        (tmp_path / "b").symlink_to(tmp_path / "a")
        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: tmp_path / "step_7")
        config = make_config()
        config.checkpoint.load_path = str(tmp_path / "a")
        mgr = FakeResumeManager(step=7, tokens=70)

        restored, warnings = _entry_warnings(
            lambda: entry.restore_checkpoint(config, TinyTextModel(), None, mgr)
        )

        assert restored == (7, 70)
        assert len(warnings) == 1, warnings

    def test_a_bare_number_load_path_still_resumes_and_warns(self, monkeypatch, tmp_path):
        """``--checkpoint.load_path=5000`` arrives as an int, and comparing it must not raise."""
        import kempnerforge.training.entry as entry
        from kempnerforge.config.loader import load_config

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: tmp_path / "step_7")
        config = make_config()
        cli = load_config(cli_args=["--checkpoint.load_path=5000"])
        config.checkpoint.load_path = cli.checkpoint.load_path
        mgr = FakeResumeManager(step=7, tokens=70)

        restored, warnings = _entry_warnings(
            lambda: entry.restore_checkpoint(config, TinyTextModel(), None, mgr)
        )

        assert restored == (7, 70)
        assert len(warnings) == 1, warnings
        assert "checkpoint.load_path=5000 is not used" in warnings[0], warnings[0]

    def test_the_warning_is_logged_even_when_the_load_then_fails(self, monkeypatch, tmp_path):
        """It comes before the load, so a run that stops on a bad resume still says why."""
        import kempnerforge.training.entry as entry

        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: tmp_path / "step_7")
        config = make_config()
        config.checkpoint.load_path = "/somewhere/step_3"

        class FailingResumeManager(FakeResumeManager):
            def load(self, **kw):
                raise FileNotFoundError("step_7 has no train_state.pt")

        def restore() -> None:
            with pytest.raises(FileNotFoundError, match="no train_state.pt"):
                entry.restore_checkpoint(config, TinyTextModel(), None, FailingResumeManager())

        _, warnings = _entry_warnings(restore)

        assert len(warnings) == 1, warnings


class TestRestoreFromSavedCheckpoints:
    """``restore_checkpoint`` with a real ``CheckpointManager`` and ``resolve_resume_path``."""

    @staticmethod
    def _run(ckpt_dir, seed, load_path=None, exclude=()):
        """A fresh run in ``ckpt_dir``: its config, model, optimizer and checkpoint manager."""
        from kempnerforge.training.entry import build_checkpoint_manager

        config = make_config()
        config.checkpoint.dir = str(ckpt_dir)
        config.checkpoint.load_path = load_path
        config.checkpoint.exclude_from_loading = list(exclude)
        torch.manual_seed(seed)
        model = TinyTextModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        mgr = build_checkpoint_manager(config, _runtime(), model, optimizer, None)
        return config, model, optimizer, mgr

    def _saved(self, ckpt_dir, seed, step):
        """Save step ``step`` of a run that has taken an optimizer step; return its weights."""
        _, model, optimizer, mgr = self._run(ckpt_dir, seed)
        model(torch.tensor([[1, 2, 3]])).sum().backward()
        optimizer.step()
        mgr.save(step=step, tokens_seen=step * 10)
        return [p.detach().clone() for p in model.parameters()]

    @staticmethod
    def _same(weights, model):
        """Whether ``model`` holds exactly ``weights``."""
        return all(torch.equal(w, p) for w, p in zip(weights, model.parameters(), strict=True))

    def test_an_interrupted_first_save_starts_over(self, tmp_path):
        """Shards written, ``train_state.pt`` not yet: nothing to resume, so start from scratch."""
        from kempnerforge.training.entry import restore_checkpoint

        run = tmp_path / "run"
        saved = self._saved(run, seed=0, step=4)
        for name in ("train_state.pt", "metadata.json"):
            (run / "step_4" / name).unlink()
        (run / "latest").unlink()

        config, model, optimizer, mgr = self._run(run, seed=1)
        initial = [p.detach().clone() for p in model.parameters()]

        assert restore_checkpoint(config, model, None, mgr) == (0, 0)
        assert self._same(initial, model), "the run did not keep its own initial weights"
        assert not self._same(saved, model), "fixture: the saved weights should differ"
        assert not optimizer.state, "the run should start with a fresh optimizer"

    def test_an_interrupted_first_save_of_a_warm_start_warm_starts_again(self, tmp_path):
        """With ``load_path`` set, the run goes back to the warm start it began from."""
        from kempnerforge.training.entry import restore_checkpoint

        pretrained = self._saved(tmp_path / "pretrained", seed=2, step=100)
        run = tmp_path / "run"
        self._saved(run, seed=0, step=4)
        (run / "step_4" / "train_state.pt").unlink()
        (run / "latest").unlink()

        config, model, optimizer, mgr = self._run(
            run, seed=1, load_path=str(tmp_path / "pretrained" / "step_100"), exclude=["optimizer"]
        )

        assert restore_checkpoint(config, model, None, mgr) == (100, 1000)
        assert self._same(pretrained, model), "the run did not load its warm start"
        assert not optimizer.state, "the warm start excludes the optimizer"

    def test_latest_without_its_train_state_is_refused(self, tmp_path):
        """A committed checkpoint that lost ``train_state.pt`` stops the run before it loads."""
        from kempnerforge.training.entry import restore_checkpoint

        run = tmp_path / "run"
        self._saved(run, seed=0, step=4)
        (run / "step_4" / "train_state.pt").unlink()

        config, model, optimizer, mgr = self._run(run, seed=1)
        initial = [p.detach().clone() for p in model.parameters()]

        with pytest.raises(FileNotFoundError, match="holds optimizer state but no train_state.pt"):
            restore_checkpoint(config, model, None, mgr)
        assert self._same(initial, model), "the refused load changed the weights"
        assert not optimizer.state, "the refused load filled the optimizer"

    @pytest.mark.parametrize("warm_start", [False, True], ids=["no_load_path", "load_path"])
    def test_a_latest_that_lost_its_shards_resumes_the_save_before_it(self, tmp_path, warm_start):
        """A requeued run resumes its last complete save, ``load_path`` set or not."""
        from kempnerforge.training.entry import restore_checkpoint

        load_path = None
        if warm_start:
            self._saved(tmp_path / "pretrained", seed=2, step=100)
            load_path = str(tmp_path / "pretrained" / "step_100")
        run = tmp_path / "run"
        complete = self._saved(run, seed=0, step=4)
        self._saved(run, seed=3, step=8)
        (run / "step_8" / ".metadata").unlink()

        config, model, _, mgr = self._run(run, seed=1, load_path=load_path)

        assert restore_checkpoint(config, model, None, mgr) == (4, 40)
        assert self._same(complete, model), "the run did not resume its last complete save"

    def test_load_path_into_a_dir_with_a_checkpoint_resumes_it_and_warns(self, tmp_path):
        """The newest checkpoint in ``dir`` wins over ``load_path``, and the log names both."""
        from kempnerforge.training.entry import restore_checkpoint

        newest = self._saved(tmp_path / "run", seed=0, step=111)
        requested = self._saved(tmp_path / "other", seed=2, step=999)
        load_path = str(tmp_path / "other" / "step_999")
        config, model, _, mgr = self._run(tmp_path / "run", seed=1, load_path=load_path)

        restored, warnings = _entry_warnings(lambda: restore_checkpoint(config, model, None, mgr))

        assert restored == (111, 1110)
        assert self._same(newest, model), "the run did not resume its own newest checkpoint"
        assert not self._same(requested, model), "fixture: the two checkpoints should differ"
        assert len(warnings) == 1, warnings
        assert f"checkpoint.load_path={load_path} is not used" in warnings[0], warnings[0]
        assert f"resuming {tmp_path / 'run' / 'step_111'}" in warnings[0], warnings[0]


class FakeDataset:
    has_text_only_rows = False

    def __init__(self, n=8, **kw) -> None:
        self.n = n
        self.kwargs = kw

    def __len__(self) -> int:
        return self.n


def _stub_loaders(monkeypatch, seen: dict):
    """Record what the builders construct without touching torch DataLoader."""
    import kempnerforge.training.data_pipeline as dp

    def mk(name):
        def _f(*a, **k):
            seen[name] = {"args": a, "kwargs": k}
            return f"{name}_OBJ"

        return _f

    monkeypatch.setattr(dp, "StatefulDataLoader", mk("stateful"))
    monkeypatch.setattr(dp, "StreamingDataLoader", mk("streaming"))
    monkeypatch.setattr(dp, "TorchDataLoader", mk("torch_loader"))
    monkeypatch.setattr(dp, "DistributedSampler", mk("sampler"))
    monkeypatch.setattr(dp, "MixtureSampler", mk("mixture_sampler"))
    return dp


class TestHfSourceBuilder:
    def test_eager_path_builds_sampler_and_stateful_loader(self, monkeypatch):
        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        monkeypatch.setattr(dp, "HuggingFaceDataset", lambda **k: FakeDataset(**k))

        config = make_config()
        config.data = DataConfig(hf_dataset_name="ds", tokenizer_path="tok", num_workers=0)
        data = dp.build_data_pipeline(config, _runtime())

        assert data.dataloader == "stateful_OBJ"
        assert seen["sampler"]["kwargs"]["num_replicas"] == data.dp_size
        assert seen["sampler"]["kwargs"]["shuffle"] is True

    def test_streaming_path_shards_by_dp_rank_and_skips_the_sampler(self, monkeypatch):
        """The stream is split by data-parallel rank and wrapped in the resumable loader."""
        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        monkeypatch.setattr(dp, "get_dp_info", lambda _m: (2, 4))
        made: dict = {}
        monkeypatch.setattr(
            dp, "StreamingHuggingFaceDataset", lambda **k: made.update(k) or FakeDataset()
        )

        config = make_config()
        config.data = DataConfig(
            hf_dataset_name="ds", tokenizer_path="tok", hf_streaming=True, num_workers=0
        )
        data = dp.build_data_pipeline(config, _runtime())

        assert data.dataloader == "streaming_OBJ"
        assert seen["streaming"]["kwargs"]["batch_size"] == config.train.batch_size
        assert "sampler" not in seen
        assert (made["rank"], made["world_size"]) == (2, 4)

    def test_missing_tokenizer_is_rejected(self):
        import kempnerforge.training.data_pipeline as dp

        config = make_config()
        config.data = DataConfig(hf_dataset_name="ds", num_workers=0)
        with pytest.raises(ValueError, match="tokenizer_path is required"):
            dp.build_data_pipeline(config, _runtime())

    def test_empty_name_raises_rather_than_asserting(self):
        from kempnerforge.training.data_pipeline import _build_hf_pipeline

        config = make_config()
        config.data = DataConfig(tokenizer_path="tok", num_workers=0)
        with pytest.raises(ValueError, match="hf_dataset_name is required"):
            _build_hf_pipeline(config, 0, 1)


class TestEosResolution:
    def test_none_when_packing_disabled(self):
        from kempnerforge.training.data_pipeline import _resolve_eos_token_id

        config = make_config()
        config.data = DataConfig(dataset_path="/x", pack_sequences=False)
        assert _resolve_eos_token_id(config) is None

    def test_none_when_no_mmap_source(self):
        from kempnerforge.training.data_pipeline import _resolve_eos_token_id

        config = make_config()
        config.data = DataConfig(hf_dataset_name="ds", pack_sequences=True, tokenizer_path="t")
        assert _resolve_eos_token_id(config) is None

    def test_packing_without_a_tokenizer_is_rejected(self):
        from kempnerforge.training.data_pipeline import _resolve_eos_token_id

        config = make_config()
        config.data = DataConfig(dataset_path="/x", pack_sequences=True)
        with pytest.raises(ValueError, match="tokenizer_path is required when pack_sequences"):
            _resolve_eos_token_id(config)

    def test_eos_reaches_the_mmap_dataset(self, monkeypatch, mmap_data_dir):
        import kempnerforge.training.data_pipeline as dp

        seen: dict = {}
        monkeypatch.setattr(dp, "_resolve_eos_token_id", lambda _c: 4242)
        monkeypatch.setattr(dp, "MemoryMappedDataset", lambda **k: seen.update(k) or FakeDataset())
        _stub_loaders(monkeypatch, {})
        config = make_config(seq_len=16)
        config.data = DataConfig(dataset_path=mmap_data_dir, num_workers=0)
        dp.build_data_pipeline(config, _runtime())
        assert seen["eos_token_id"] == 4242
        assert seen["seq_len"] == config.train.seq_len + 1


class TestVlmSourceBuilders:
    def _vlm_data_config(self, video=False, **vlm_kw) -> JobConfig:
        config = _vlm_config(**vlm_kw)
        config.data = DataConfig(hf_dataset_name="coco", tokenizer_path="tok", num_workers=0)
        if video:
            from kempnerforge.config.video import VideoConfig

            config.video = VideoConfig(max_frames=2, min_frames=1, frame_size=16)
        return config

    def _stub_vlm_modules(self, monkeypatch, seen: dict):
        import kempnerforge.data.video_dataset as vid
        import kempnerforge.data.vlm_dataset as vlmd

        monkeypatch.setattr(vlmd, "build_tokenizer", lambda p: "TOK")
        monkeypatch.setattr(vlmd, "resolve_pad_id", lambda tok: 7)
        monkeypatch.setattr(
            vlmd, "HuggingFaceVLMDataset", lambda **k: FakeDataset(**seen.setdefault("dataset", k))
        )
        monkeypatch.setattr(vlmd, "VLMCollator", lambda **k: seen.setdefault("image_collator", k))
        monkeypatch.setattr(
            vlmd, "PackedVLMCollator", lambda **k: seen.setdefault("packed_collator", k)
        )
        monkeypatch.setattr(vid, "build_video_dataset", lambda *a: FakeDataset())
        monkeypatch.setattr(vid, "VideoCollator", lambda **k: seen.setdefault("video_collator", k))

    def test_image_path_uses_the_vlm_collator_with_resolved_pad_id(self, monkeypatch):
        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        self._stub_vlm_modules(monkeypatch, seen)
        data = dp.build_data_pipeline(self._vlm_data_config(), _runtime())
        assert data.dataloader == "stateful_OBJ"
        assert seen["image_collator"]["pad_id"] == 7
        assert seen["image_collator"]["frame_mask"] is False
        assert "video_collator" not in seen

    def test_image_path_passes_the_image_cap_to_the_dataset(self, monkeypatch):
        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        self._stub_vlm_modules(monkeypatch, seen)
        config = self._vlm_data_config()
        config.data.hf_max_images = 2
        dp.build_data_pipeline(config, _runtime(), tokens_per_image=16)
        assert seen["dataset"]["max_images"] == 2
        assert seen["packed_collator"]["max_docs_per_row"] == 1 and "image_collator" not in seen

    def test_a_dataset_with_text_only_rows_masks_every_batch(self, monkeypatch):
        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        self._stub_vlm_modules(monkeypatch, seen)
        monkeypatch.setattr(FakeDataset, "has_text_only_rows", True)
        dp.build_data_pipeline(self._vlm_data_config(), _runtime())
        assert seen["image_collator"]["frame_mask"] is True

    def test_an_image_cap_above_one_without_packing_uses_fixed_rows(self, monkeypatch):
        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        self._stub_vlm_modules(monkeypatch, seen)
        config = self._vlm_data_config()
        config.data.hf_max_images = 3
        config.train.seq_len = 128
        dp.build_data_pipeline(config, _runtime(), tokens_per_image=16)
        assert seen["packed_collator"] == {
            "pad_id": 7,
            "seq_len": config.train.seq_len,
            "tokens_per_image": 16,
            "max_docs_per_row": 1,
        }
        assert "image_collator" not in seen
        with pytest.raises(ValueError, match="data.hf_max_images on a VLM run needs the built"):
            dp.build_data_pipeline(config, _runtime())

    @pytest.mark.parametrize("pack", [False, True])
    def test_laid_out_rows_must_fit_the_image_cap_and_the_text(self, monkeypatch, pack):
        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        self._stub_vlm_modules(monkeypatch, seen)
        config = self._vlm_data_config()
        config.data.hf_max_images = 3
        config.data.pack_sequences = pack
        too_many = (config.train.seq_len - config.vlm.max_text_len) // 3 + 1
        with pytest.raises(ValueError, match="cannot hold one document"):
            dp.build_data_pipeline(config, _runtime(), tokens_per_image=too_many)
        assert "dataset" not in seen

    def test_text_only_rows_are_refused_with_flash_attention_on_cuda(self, monkeypatch):
        """Their frame mask reaches SDPA under flex as well; CPU's flash kernel takes it."""
        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        self._stub_vlm_modules(monkeypatch, seen)
        config = self._vlm_data_config()
        config.model.sdpa_backend = "flash"
        cuda = dataclasses.replace(_runtime(), device=torch.device("cuda", 0))
        dp.build_data_pipeline(config, cuda)
        monkeypatch.setattr(FakeDataset, "has_text_only_rows", True)
        for backend in ("sdpa", "flex"):
            config.model.attention_backend = backend
            with pytest.raises(ValueError, match="sdpa_backend='flash'"):
                dp.build_data_pipeline(config, cuda)
            dp.build_data_pipeline(config, _runtime())
        config.model.sdpa_backend = "auto"
        dp.build_data_pipeline(config, cuda)

    @pytest.mark.parametrize(
        ("built", "named", "refused"),
        [
            ("cross_attention", "joint_decoder", True),
            ("joint_decoder", "cross_attention", False),
            ("mot", "joint_decoder", False),
            ("moma", "mot", True),
        ],
    )
    def test_the_text_only_refusal_follows_the_strategy_and_the_attention_built(
        self, monkeypatch, built, named, refused
    ):
        from kempnerforge.config.vlm import VLMConfig

        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        self._stub_vlm_modules(monkeypatch, seen)
        monkeypatch.setattr(FakeDataset, "has_text_only_rows", True)
        config = self._vlm_data_config()
        config.model.sdpa_backend = "flash"
        config.vlm = VLMConfig.for_arch(built, max_text_len=config.vlm.max_text_len)
        config.vlm.arch = named
        cuda = dataclasses.replace(_runtime(), device=torch.device("cuda", 0))
        if refused:
            with pytest.raises(ValueError, match="sdpa_backend='flash'"):
                dp.build_data_pipeline(config, cuda)
        else:
            dp.build_data_pipeline(config, cuda)

    def test_packed_image_path_takes_the_model_token_count(self, monkeypatch):
        import kempnerforge.data.vlm_dataset as vlmd

        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        self._stub_vlm_modules(monkeypatch, seen)
        monkeypatch.setattr(vlmd, "PackedVLMCollator", lambda **k: seen.setdefault("packed", k))
        config = self._vlm_data_config()
        config.data.pack_sequences = True
        data = dp.build_data_pipeline(config, _runtime(), tokens_per_image=12)
        assert data.dataloader == "stateful_OBJ"
        assert seen["packed"] == {
            "pad_id": 7,
            "seq_len": config.train.seq_len,
            "tokens_per_image": 12,
            "max_docs_per_row": 0,
        }
        assert "image_collator" not in seen
        with pytest.raises(ValueError, match="built model's tokens per image"):
            dp.build_data_pipeline(config, _runtime())
        with pytest.raises(ValueError, match="cannot hold one document"):
            dp.build_data_pipeline(config, _runtime(), tokens_per_image=config.train.seq_len)

    def test_packed_fit_check_runs_before_the_dataset_loads(self, monkeypatch):
        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        self._stub_vlm_modules(monkeypatch, seen)
        config = self._vlm_data_config()
        config.data.pack_sequences = True
        with pytest.raises(ValueError, match="cannot hold one document"):
            dp.build_data_pipeline(config, _runtime(), tokens_per_image=config.train.seq_len)
        with pytest.raises(ValueError, match="built model's tokens per image"):
            dp.build_data_pipeline(config, _runtime())
        assert "dataset" not in seen

    def test_packed_tiled_image_budget_counts_every_view(self, monkeypatch):
        import kempnerforge.data.vlm_dataset as vlmd

        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        self._stub_vlm_modules(monkeypatch, seen)
        monkeypatch.setattr(vlmd, "PackedVLMCollator", lambda **k: seen.setdefault("packed", k))
        config = self._vlm_data_config(tile_grid=2, tile_global=False)
        config.data.pack_sequences = True
        config.train.seq_len = 4 * 12 + config.vlm.max_text_len - 1
        with pytest.raises(ValueError, match="48 image tokens"):
            dp.build_data_pipeline(config, _runtime(), tokens_per_image=12)
        config.train.seq_len += 1
        dp.build_data_pipeline(config, _runtime(), tokens_per_image=12)
        assert seen["packed"]["tokens_per_image"] == 12
        assert seen["dataset"]["tile_grid"] == 2
        assert seen["dataset"]["tile_global"] is False

    def test_tiled_documents_with_several_images_count_every_view_of_every_image(self, monkeypatch):
        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        self._stub_vlm_modules(monkeypatch, seen)
        config = self._vlm_data_config(tile_grid=2, tile_global=False)
        config.data.hf_max_images = 2
        config.train.seq_len = 2 * 4 * 12 + config.vlm.max_text_len - 1
        with pytest.raises(ValueError, match="96 image tokens"):
            dp.build_data_pipeline(config, _runtime(), tokens_per_image=12)
        config.train.seq_len += 1
        dp.build_data_pipeline(config, _runtime(), tokens_per_image=12)
        assert seen["packed_collator"]["max_docs_per_row"] == 1
        assert seen["dataset"]["max_images"] == 2 and seen["dataset"]["tile_grid"] == 2

    def test_image_path_hands_the_tiling_to_the_dataset(self, monkeypatch):
        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        self._stub_vlm_modules(monkeypatch, seen)
        dp.build_data_pipeline(self._vlm_data_config(tile_grid=2, tile_global=False), _runtime())
        assert seen["dataset"]["tile_grid"] == 2
        assert seen["dataset"]["tile_global"] is False

    def test_packing_with_an_image_cap_packs_capped_documents(self, monkeypatch):
        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        self._stub_vlm_modules(monkeypatch, seen)
        config = self._vlm_data_config()
        config.data.pack_sequences = True
        config.data.hf_max_images = 2
        dp.build_data_pipeline(config, _runtime(), tokens_per_image=16)
        assert seen["dataset"]["max_images"] == 2
        assert seen["packed_collator"]["max_docs_per_row"] == 0
        assert seen["packed_collator"]["tokens_per_image"] == 16

    def test_video_path_uses_the_video_collator(self, monkeypatch):
        seen: dict = {}
        dp = _stub_loaders(monkeypatch, seen)
        self._stub_vlm_modules(monkeypatch, seen)
        data = dp.build_data_pipeline(self._vlm_data_config(video=True), _runtime())
        assert data.dataloader == "stateful_OBJ"
        assert seen["video_collator"]["pad_id"] == 7
        assert "image_collator" not in seen

    def test_video_without_a_tokenizer_is_rejected(self):
        import kempnerforge.training.data_pipeline as dp

        config = self._vlm_data_config(video=True)
        config.data = DataConfig(num_workers=0)
        with pytest.raises(ValueError, match="Video training requires data.tokenizer_path"):
            dp.build_data_pipeline(config, _runtime())

    def test_image_vlm_without_a_dataset_is_rejected(self):
        import kempnerforge.training.data_pipeline as dp

        config = self._vlm_data_config()
        config.data = DataConfig(num_workers=0)
        with pytest.raises(ValueError, match="VLM training requires"):
            dp.build_data_pipeline(config, _runtime())


def _unreachable_eval_set(self, *, dataset_name: str, **kwargs: Any) -> None:
    """``HuggingFaceDataset.__init__`` for an eval set the Hub cannot serve offline."""
    raise ConnectionError(f"Couldn't reach '{dataset_name}' on the Hub (OfflineModeIsEnabled)")


def _three_eval_rows(self, *, seq_len: int, **kwargs: Any) -> None:
    """``HuggingFaceDataset.__init__`` packing three rows of ``seq_len + 1`` tokens, counting up."""
    import numpy as np

    self._packed_sequences = list(np.arange(3 * (seq_len + 1)).reshape(3, seq_len + 1))


def _build_hf_eval_set(rank: int, world: int, port: int, builds: bool, out_dir: str) -> None:
    """Build the loader of a Hugging Face eval set on each gloo rank; record its rows or the error.

    The set packs three rows when ``builds`` and cannot be reached otherwise. A rank that raises
    stays in the group: a rank's exit ends a gloo collective its peers wait in at once, while NCCL
    leaves them waiting, so a rank left waiting here fails the test's deadline as under NCCL.
    """
    from kempnerforge.config.eval import EvalConfig
    from kempnerforge.data.dataset import HuggingFaceDataset
    from kempnerforge.training.data_pipeline import build_eval_dataloader

    with gloo_group(rank, world, port, timeout=timedelta(seconds=EVAL_SET_PG_TIMEOUT_S)):
        try:
            with pytest.MonkeyPatch.context() as patch:
                init = _three_eval_rows if builds else _unreachable_eval_set
                patch.setattr(HuggingFaceDataset, "__init__", init)
                config = make_config()
                config.eval = EvalConfig(enabled=True, hf_dataset_name=EVAL_SET)
                runtime = dataclasses.replace(
                    _runtime(), rank=rank, local_rank=rank, world_size=world
                )
                mark(out_dir, rank)
                dataset = build_eval_dataloader(config, runtime).dataset
            outcome = str([dataset[i]["input_ids"].tolist() for i in range(len(dataset))])
        except Exception as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


class TestEvalDataloaderBuilder:
    def test_mmap_eval_source(self, monkeypatch, mmap_data_dir):
        import kempnerforge.training.data_pipeline as dp
        from kempnerforge.config.eval import EvalConfig

        seen: dict = {}
        _stub_loaders(monkeypatch, seen)
        monkeypatch.setattr(dp, "MemoryMappedDataset", lambda **k: FakeDataset(**k))
        config = make_config(seq_len=16)
        config.eval = EvalConfig(enabled=True, dataset_path=mmap_data_dir)
        assert dp.build_eval_dataloader(config, _runtime()) == "torch_loader_OBJ"
        assert seen["sampler"]["kwargs"]["shuffle"] is False

    def test_hf_eval_skips_the_broadcast_when_not_distributed(self, monkeypatch):
        import numpy as np

        import kempnerforge.training.data_pipeline as dp
        from kempnerforge.config.eval import EvalConfig

        seen: dict = {}
        _stub_loaders(monkeypatch, seen)

        class FakeHF:
            def __init__(self, **k) -> None:
                self._packed_sequences = [np.zeros(17, dtype=np.int64) for _ in range(3)]

        monkeypatch.setattr(dp, "HuggingFaceDataset", FakeHF)
        monkeypatch.setattr(dp.dist, "is_initialized", lambda: False)

        def _boom(*a, **k):
            raise AssertionError("broadcast must not run single-process")

        monkeypatch.setattr(dp.dist, "broadcast", _boom)

        config = make_config(seq_len=16)
        config.eval = EvalConfig(enabled=True, hf_dataset_name="wikitext")
        assert dp.build_eval_dataloader(config, _runtime()) == "torch_loader_OBJ"

    def test_hf_eval_raises_its_build_error_when_not_distributed(self, monkeypatch):
        import kempnerforge.training.data_pipeline as dp
        from kempnerforge.config.eval import EvalConfig

        monkeypatch.setattr(dp.HuggingFaceDataset, "__init__", _unreachable_eval_set)
        monkeypatch.setattr(dp.dist, "is_initialized", lambda: False)
        config = make_config()
        config.eval = EvalConfig(enabled=True, hf_dataset_name=EVAL_SET)
        with pytest.raises(ConnectionError, match="Couldn't reach") as raised:
            dp.build_eval_dataloader(config, _runtime())
        assert not hasattr(raised.value, "__notes__")

    def test_rank_zero_raises_its_own_build_error_when_it_cannot_send_it(self, monkeypatch):
        """A failed send of rank 0's outcome leaves rank 0 raising its build error, noting the
        failure, so the cause of the run's end stays on rank 0."""
        import kempnerforge.training.data_pipeline as dp
        from kempnerforge.config.eval import EvalConfig

        def lost_peer(objects, src):
            raise RuntimeError("Connection closed by peer")

        monkeypatch.setattr(dp.HuggingFaceDataset, "__init__", _unreachable_eval_set)
        monkeypatch.setattr(dp.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dp.dist, "get_rank", lambda: 0)
        monkeypatch.setattr(dp.dist, "broadcast_object_list", lost_peer)
        config = make_config()
        config.eval = EvalConfig(enabled=True, hf_dataset_name=EVAL_SET)
        with pytest.raises(ConnectionError, match="Couldn't reach") as raised:
            dp.build_eval_dataloader(config, _runtime())
        assert raised.value.__notes__ == [
            "Rank 0 could not send this error to the other ranks: "
            "RuntimeError: Connection closed by peer"
        ]

    @pytest.mark.parametrize("rank", [0, 1])
    def test_a_rank_without_a_build_error_raises_a_failed_send_naming_the_eval_set(
        self, monkeypatch, rank
    ):
        """A failed broadcast of rank 0's outcome raises on a rank without a build error, rank 0
        after it built the set included, with a note naming the eval set, so a bare collective
        error still says which step of the run it ended."""
        import kempnerforge.training.data_pipeline as dp
        from kempnerforge.config.eval import EvalConfig

        def lost_peer(objects, src):
            raise RuntimeError("Connection closed by peer")

        monkeypatch.setattr(dp.HuggingFaceDataset, "__init__", _three_eval_rows)
        monkeypatch.setattr(dp.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dp.dist, "get_rank", lambda: rank)
        monkeypatch.setattr(dp.dist, "broadcast_object_list", lost_peer)
        config = make_config()
        config.eval = EvalConfig(enabled=True, hf_dataset_name=EVAL_SET)
        with pytest.raises(RuntimeError, match="Connection closed by peer") as raised:
            dp.build_eval_dataloader(config, _runtime())
        assert raised.value.__notes__ == [
            f"Rank 0's outcome for the eval set from {EVAL_SET} (validation) could not be broadcast"
        ]

    def test_rank_zero_sends_a_build_error_it_cannot_format(self, monkeypatch):
        """Rank 0 sends a build error whose summary cannot be formatted, a malformed
        ``SyntaxError`` here, by its type's name and then raises it, so no other rank is left
        waiting for an outcome that rank 0 never sends."""
        import kempnerforge.training.data_pipeline as dp
        from kempnerforge.config.eval import EvalConfig

        class Unprintable:
            def __str__(self) -> str:
                raise RuntimeError("no message")

        malformed = SyntaxError(Unprintable(), ("eval.py", 1, 1, "eval set\n"))
        sent: list = []

        def raise_malformed(self, **kwargs: Any) -> None:
            raise malformed

        def record(objects, src):
            sent.extend(objects)

        monkeypatch.setattr(dp.HuggingFaceDataset, "__init__", raise_malformed)
        monkeypatch.setattr(dp.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dp.dist, "get_rank", lambda: 0)
        monkeypatch.setattr(dp.dist, "broadcast_object_list", record)
        config = make_config()
        config.eval = EvalConfig(enabled=True, hf_dataset_name=EVAL_SET)
        with pytest.raises(SyntaxError) as raised:
            dp.build_eval_dataloader(config, _runtime())
        assert raised.value is malformed
        assert sent == [(0, "<unprintable SyntaxError>")]

    def test_no_source_configured_returns_none(self):
        import kempnerforge.training.data_pipeline as dp
        from kempnerforge.config.eval import EvalConfig

        config = make_config()
        config.eval = EvalConfig(enabled=False)
        assert dp.build_eval_dataloader(config, _runtime()) is None

    def test_broadcast_tensor_dataset_yields_shifted_pairs(self):
        from kempnerforge.training.data_pipeline import _EvalTensorDataset

        ds = _EvalTensorDataset(torch.arange(10).reshape(2, 5))
        assert len(ds) == 2
        item = ds[0]
        assert item["input_ids"].tolist() == [0, 1, 2, 3]
        assert item["labels"].tolist() == [1, 2, 3, 4]


def _eval_set_outcomes(tmp_path: Path, builds: bool) -> dict[int, str]:
    """How building the Hugging Face eval set's loader ended on each of two gloo ranks.

    The ranks get 240 s to start, ``EVAL_SET_DEADLINE_S`` to build and 60 s to exit, so a rank
    left waiting fails the test within the deadline; each test's 360 s timeout covers all three.
    """
    return run_to_outcomes(
        _build_hf_eval_set,
        2,
        (builds,),
        tmp_path / "outcomes",
        part="build_eval_dataloader()",
        part_s=EVAL_SET_DEADLINE_S,
    )


class TestHuggingFaceEvalSetAcrossRanks:
    @pytest.mark.timeout(360)
    def test_every_rank_gets_the_rows_rank_zero_built(self, tmp_path):
        rows = "[[0, 1, 2, 3], [5, 6, 7, 8], [10, 11, 12, 13]]"
        assert _eval_set_outcomes(tmp_path, builds=True) == {0: rows, 1: rows}

    @pytest.mark.timeout(360)
    def test_an_error_building_it_on_rank_zero_raises_on_every_rank(self, tmp_path):
        """Rank 0 raises its own error, and the other rank one naming it, at once, instead of
        waiting for rows that rank 0 never sends."""
        assert _eval_set_outcomes(tmp_path, builds=False) == {
            0: UNREACHABLE,
            1: f"RuntimeError: Rank 0 could not build the eval set from {EVAL_SET} "
            f"(validation): {UNREACHABLE}",
        }


class FakeSchedule:
    def __init__(self, loss=2.0) -> None:
        self.loss = loss
        self.calls: list = []

    def step(self, *args, target=None, losses=None, **kwargs):
        self.calls.append({"args": args, "target": target, "kwargs": kwargs})
        if losses is not None:
            losses.append(torch.tensor(self.loss))


class TestPipelineStep:
    def _session(self, monkeypatch, rank, size, sched):
        import kempnerforge.training.loop as loop
        from kempnerforge.training.runtime import PipelineBundle

        monkeypatch.setattr(loop, "pp_group", lambda _r: "PPGROUP")
        recorded: dict = {}

        def fake_broadcast(tensor, group_src=None, group=None):
            recorded["group_src"] = group_src
            recorded["group"] = group
            recorded["broadcast_numel"] = tensor.numel()

        def fake_all_reduce(tensor, op=None, group=None):
            recorded["all_reduce_group"] = group

        monkeypatch.setattr(loop.dist, "broadcast", fake_broadcast)
        monkeypatch.setattr(loop.dist, "all_reduce", fake_all_reduce)
        config = make_config()
        config.distributed.pp = size
        session = make_session(
            config, pipeline=PipelineBundle(rank=rank, size=size, schedule=sched)
        )
        return session, recorded

    def test_first_stage_feeds_input_and_target(self, monkeypatch):
        sched = FakeSchedule()
        session, rec = self._session(monkeypatch, rank=0, size=2, sched=sched)
        result = session.step_fn(session, 0)
        assert sched.calls[0]["args"], "first stage must pass the input batch"
        assert sched.calls[0]["target"] is not None
        assert isinstance(result.loss, float)
        assert rec["group"] == "PPGROUP"
        assert rec["group_src"] == 1

    def test_every_stage_sums_the_grad_norm_and_only_the_loss_is_broadcast(self, monkeypatch):
        """Each stage clips with the whole model's norm, so the broadcast carries the loss alone."""
        sched = FakeSchedule()
        session, rec = self._session(monkeypatch, rank=0, size=2, sched=sched)
        session.step_fn(session, 0)
        assert rec["all_reduce_group"] == "PPGROUP"
        assert rec["broadcast_numel"] == 1

    def test_last_stage_passes_target_only(self, monkeypatch):
        sched = FakeSchedule()
        session, _ = self._session(monkeypatch, rank=1, size=2, sched=sched)
        session.step_fn(session, 0)
        assert sched.calls[0]["args"] == ()
        assert sched.calls[0]["target"] is not None

    def test_middle_stage_passes_neither(self, monkeypatch):
        sched = FakeSchedule()
        session, _ = self._session(monkeypatch, rank=1, size=3, sched=sched)
        session.step_fn(session, 0)
        assert sched.calls[0]["args"] == ()
        assert sched.calls[0]["target"] is None

    def test_selected_without_a_bundle_raises(self):
        from kempnerforge.training.loop import pipeline_step

        session = make_session(make_config())
        with pytest.raises(RuntimeError, match="requires TrainingSession.pipeline"):
            pipeline_step(session, 0)


class TestPipelineStepPacked:
    """``doc_ids``, and ``attention_group_ids`` with them, reach the schedule as kwargs, on
    every rank.

    Two reasons they cannot be positional. A schedule hands positional args to
    stage 0 only, so later stages would never see them; and a positional arg
    becomes an inter-stage activation, which ``PipelineStage`` marks as
    requiring grad without checking dtype -- so an integer tensor fails as soon
    as a backward pass exists. Shape-level coverage misses both: the pipeline
    still runs, it just attends across document boundaries.
    """

    GROUPS = ((0, 0, -1, -1, 1, 1, -1, -1),) * 2
    """Each document's first two tokens see each other."""

    def _packed_session(
        self, monkeypatch, rank, size, sched, *, packed=True, groups=False, **replaced
    ):
        import kempnerforge.training.loop as loop
        from kempnerforge.training.runtime import PipelineBundle

        monkeypatch.setattr(loop, "pp_group", lambda _r: "PPGROUP")
        monkeypatch.setattr(loop.dist, "broadcast", lambda *a, **k: None)
        monkeypatch.setattr(loop.dist, "all_reduce", lambda *a, **k: None)

        batch = {
            "input_ids": torch.zeros(2, 8, dtype=torch.long),
            "labels": torch.zeros(2, 8, dtype=torch.long),
        }
        if packed:
            batch["doc_ids"] = torch.tensor([[0] * 4 + [1] * 4] * 2)
        if groups:
            batch["attention_group_ids"] = torch.tensor(self.GROUPS)
        batch.update(replaced)

        config = make_config()
        config.distributed.pp = size
        return make_session(
            config,
            data=DataPipeline(dataloader=[batch] * 4),
            pipeline=PipelineBundle(rank=rank, size=size, schedule=sched),
        )

    @pytest.mark.parametrize("rank,size,label", [(0, 2, "first"), (1, 2, "last"), (1, 3, "middle")])
    def test_doc_ids_arrive_as_a_kwarg(self, monkeypatch, rank, size, label):
        sched = FakeSchedule()
        session = self._packed_session(monkeypatch, rank, size, sched)
        session.step_fn(session, 0)

        call = sched.calls[0]
        assert "doc_ids" in call["kwargs"], f"{label} stage received no doc_ids"
        assert not any(
            isinstance(a, torch.Tensor)
            and a.dtype == torch.long
            and a.dim() == 2
            and torch.equal(a, call["kwargs"]["doc_ids"])
            for a in call["args"][1:]
        ), f"{label} stage passed doc_ids positionally"

    @pytest.mark.parametrize("rank,size,label", [(0, 2, "first"), (1, 2, "last"), (1, 3, "middle")])
    def test_group_ids_arrive_as_a_kwarg(self, monkeypatch, rank, size, label):
        """A batch's ``attention_group_ids`` reach every stage as ``doc_ids`` do."""
        sched = FakeSchedule()
        session = self._packed_session(monkeypatch, rank, size, sched, groups=True)
        session.step_fn(session, 0)

        call = sched.calls[0]
        assert set(call["kwargs"]) == {"doc_ids", "attention_group_ids"}, f"{label} stage"
        assert torch.equal(call["kwargs"]["attention_group_ids"], torch.tensor(self.GROUPS))
        assert len(call["args"]) == int(rank == 0), f"{label} stage passed ids positionally"

    @pytest.mark.parametrize(
        ("replaced", "match"),
        [
            (
                {"attention_group_ids": torch.tensor(GROUPS, dtype=torch.int32)},
                r"attention_group_ids.dtype must be torch.long, got torch.int32",
            ),
            (
                {"doc_ids": torch.tensor([[0] * 4 + [1] * 3] * 2)},
                r"doc_ids must have shape \(batch, seq_len\) = \(2, 8\), got \(2, 7\)",
            ),
            (
                {"attention_group_ids": torch.tensor(((0, 0, -1, -1, 1, 1, -1),) * 2)},
                r"attention_group_ids must have shape \(batch, seq_len\) = \(2, 8\), got \(2, 7\)",
            ),
        ],
        ids=["int32-group-ids", "short-doc-ids", "short-group-ids"],
    )
    @pytest.mark.parametrize("rank,size,label", [(0, 2, "first"), (1, 2, "last"), (1, 3, "middle")])
    def test_malformed_ids_are_refused_before_the_schedule(
        self, monkeypatch, rank, size, label, replaced, match
    ):
        """Every stage refuses ids a stage's forward would refuse, before the schedule runs.

        A stage after the first reaches its forward only once the previous stage's activations
        arrive, so ids refused there alone fail the first stage and leave the others waiting
        in their receive. ``TestPipelineStepRefusesMalformedIds`` runs the real stages.
        """
        sched = FakeSchedule()
        session = self._packed_session(monkeypatch, rank, size, sched, groups=True, **replaced)
        with pytest.raises(ValueError, match=match):
            session.step_fn(session, 0)
        assert sched.calls == [], f"{label} stage reached the schedule"

    def test_unpacked_batch_sends_no_doc_ids(self, monkeypatch):
        """An unpacked run must not grow a kwarg it never had."""
        sched = FakeSchedule()
        session = self._packed_session(monkeypatch, 0, 2, sched, packed=False)
        session.step_fn(session, 0)
        assert sched.calls[0]["kwargs"] == {}


class TinyVlmModel(nn.Module):
    """(pixel_values, input_ids, labels) -> (logits, labels) as VLMWrapper does."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(DIM, VOCAB)
        self.embed = nn.Embedding(VOCAB, DIM)
        self.seen_frame_mask: list = []
        self.seen_packed: list = []

    def forward(self, pixel_values, input_ids, labels, frame_mask=None, **packed):
        self.seen_frame_mask.append(frame_mask)
        self.seen_packed.append(packed)
        return self.proj(self.embed(input_ids)), labels


class TracedOnceVlmModel(TinyVlmModel):
    """``TinyVlmModel`` without the frame-mask record, so a compiled forward is traced once."""

    def forward(self, pixel_values, input_ids, labels, frame_mask=None):
        return self.proj(self.embed(input_ids)), labels


class TestVlmStep:
    def _batch(self, with_mask=False):
        b = {
            "pixel_values": torch.zeros(2, 3, 4, 4),
            "input_ids": torch.zeros(2, 4, dtype=torch.long),
            "labels": torch.zeros(2, 4, dtype=torch.long),
        }
        if with_mask:
            b["frame_mask"] = torch.ones(2, 2, dtype=torch.bool)
        return b

    def _session(self, batches):
        config = make_config()
        model = TinyVlmModel()
        session = make_session(config, model=model, data=DataPipeline(dataloader=batches))
        session.step_fn = __import__("kempnerforge.training.loop", fromlist=["vlm_step"]).vlm_step
        return session, model

    def test_counts_unmasked_text_tokens(self):
        session, _ = self._session([self._batch()])
        result = session.step_fn(session, 0)
        assert result.text_tokens == 8

    def test_ignore_index_positions_are_excluded(self):
        batch = self._batch()
        batch["labels"][:, :2] = -100
        session, _ = self._session([batch])
        result = session.step_fn(session, 0)
        assert result.text_tokens == 4

    def test_frame_mask_is_threaded_when_present(self):
        session, model = self._session([self._batch(with_mask=True)])
        session.step_fn(session, 0)
        assert model.seen_frame_mask[0] is not None

    def test_packed_keys_are_threaded_when_present(self):
        batch = self._batch()
        batch["doc_ids"] = torch.zeros(2, 4, dtype=torch.long)
        batch["image_rows"] = torch.tensor([0, 1])
        batch["image_starts"] = torch.tensor([0, 0])
        batch["position_ids"] = torch.zeros(2, 4, dtype=torch.long)
        batch["image_tokens"] = torch.tensor(2)
        session, model = self._session([batch])
        session.step_fn(session, 0)
        packed = model.seen_packed[0]
        assert set(packed) == {
            "doc_ids",
            "position_ids",
            "image_rows",
            "image_starts",
            "image_tokens",
        }
        assert packed["image_tokens"] == 2
        assert packed["doc_ids"].shape == (2, 4)

    def test_reports_the_positions_every_batch_ran(self):
        """A padded row counts its text and image positions; a packed row holds both."""
        session, model = self._session([self._batch()])
        model.num_image_tokens = 3
        assert session.step_fn(session, 0).tokens == 2 * (4 + 3)
        batch = self._batch()
        batch["doc_ids"] = torch.zeros(2, 4, dtype=torch.long)
        batch["image_rows"] = torch.tensor([0, 1])
        batch["image_starts"] = torch.tensor([0, 0])
        batch["image_tokens"] = torch.tensor(2)
        session, model = self._session([batch])
        model.num_image_tokens = 3
        assert session.step_fn(session, 0).tokens == 2 * 4

    def test_packed_rows_are_marked_dynamic_for_compile(self, monkeypatch):
        import torch._dynamo

        marked: list = []
        monkeypatch.setattr(torch._dynamo, "maybe_mark_dynamic", lambda t, d: marked.append(d))
        batch = self._batch()
        batch["doc_ids"] = torch.zeros(2, 4, dtype=torch.long)
        batch["image_rows"] = torch.tensor([0, 1])
        batch["image_starts"] = torch.tensor([0, 0])
        batch["image_tokens"] = torch.tensor(2)
        session, _ = self._session([batch])
        session.step_fn(session, 0)
        assert marked == []
        session.config.train.compile_model = True
        session.step_fn(session, 0)
        assert marked == [0] * 6

    def test_unpacked_batches_pass_no_packed_keys(self):
        session, model = self._session([self._batch()])
        session.step_fn(session, 0)
        assert model.seen_packed[0] == {}

    def test_frame_mask_is_none_for_image_batches(self):
        session, model = self._session([self._batch()])
        session.step_fn(session, 0)
        assert model.seen_frame_mask[0] is None

    def test_synthetic_fallback_is_refused(self):
        session, _ = self._session(None)
        with pytest.raises(RuntimeError, match="requires a real dataloader"):
            session.step_fn(session, 0)


@pytest.fixture
def restore_matmul_precision() -> Iterator[None]:
    """Restore torch's fp32 matmul precision, both the legacy value and the per-backend ones."""
    backends = (torch.backends.cuda.matmul, torch.backends.mkldnn.matmul)
    legacy = torch.get_float32_matmul_precision()
    saved = [backend.fp32_precision for backend in backends]
    yield
    torch.set_float32_matmul_precision(legacy)
    for backend, value in zip(backends, saved, strict=True):
        backend.fp32_precision = value


class TestSetupDistributed:
    def test_validates_against_world_size_then_builds_the_context(self, monkeypatch):
        import kempnerforge.training.runtime as rt

        calls: list = []
        monkeypatch.setattr(rt, "get_world_info", lambda: (3, 1, 8))
        monkeypatch.setattr(
            rt, "init_distributed", lambda cfg, seed: calls.append("init") or "MESH"
        )
        monkeypatch.setattr(rt, "log_job_info", lambda: None)
        config = make_config()
        monkeypatch.setattr(type(config), "validate", lambda self, ws: calls.append(ws))

        ctx = rt.setup_distributed(config)

        assert (ctx.rank, ctx.local_rank, ctx.world_size) == (3, 1, 8)
        assert ctx.device_mesh == "MESH"
        assert calls == [8, "init"]

    def test_a_config_error_stops_before_the_process_group(self, monkeypatch):
        import kempnerforge.training.runtime as rt

        inits: list = []
        monkeypatch.setattr(rt, "get_world_info", lambda: (0, 0, 4))
        monkeypatch.setattr(rt, "init_distributed", lambda cfg, seed: inits.append(seed))
        monkeypatch.setattr(rt, "log_job_info", lambda: None)

        with pytest.raises(ValueError, match=r"train\.seq_len \(128\) exceeds model\.max_seq_len"):
            rt.setup_distributed(make_config(seq_len=128))
        assert inits == []

    @pytest.mark.parametrize("cuda", [False, True])
    def test_a_flash_run_with_masks_is_refused_on_cuda_before_the_process_group(
        self, monkeypatch, cuda
    ):
        import kempnerforge.training.runtime as rt

        inits: list = []
        monkeypatch.setattr(rt, "get_world_info", lambda: (0, 0, 1))
        monkeypatch.setattr(rt, "init_distributed", lambda cfg, seed: inits.append(seed))
        monkeypatch.setattr(rt, "log_job_info", lambda: None)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        config = make_config()
        config.model.sdpa_backend = "flash"
        config.data.pack_sequences = True
        config.data.dataset_path = "/some/data"
        if cuda:
            with pytest.raises(ValueError, match="sdpa_backend='flash'"):
                rt.setup_distributed(config)
            assert inits == []
        else:
            rt.setup_distributed(config)
            assert len(inits) == 1

    def test_seed_is_threaded_into_init(self, monkeypatch):
        import kempnerforge.training.runtime as rt

        seen: dict = {}
        monkeypatch.setattr(rt, "get_world_info", lambda: (0, 0, 1))
        monkeypatch.setattr(rt, "log_job_info", lambda: None)
        monkeypatch.setattr(
            rt, "init_distributed", lambda cfg, seed: seen.update(seed=seed) or None
        )
        config = make_config()
        config.train.seed = 4242
        rt.setup_distributed(config)
        assert seen["seed"] == 4242

    @pytest.mark.usefixtures("restore_matmul_precision")
    @pytest.mark.parametrize(("tf32", "expected"), [(True, "high"), (False, "highest")])
    def test_tf32_sets_the_matmul_precision(
        self, monkeypatch: pytest.MonkeyPatch, tf32: bool, expected: str
    ) -> None:
        import kempnerforge.training.runtime as rt

        monkeypatch.setattr(rt, "get_world_info", lambda: (0, 0, 1))
        monkeypatch.setattr(rt, "init_distributed", lambda cfg, seed: None)
        monkeypatch.setattr(rt, "log_job_info", lambda: None)
        torch.set_float32_matmul_precision("highest")
        rt.setup_distributed(make_config(tf32=tf32))
        assert torch.get_float32_matmul_precision() == expected

    @pytest.mark.usefixtures("restore_matmul_precision")
    def test_tf32_off_leaves_an_existing_setting_alone(self) -> None:
        from kempnerforge.training.runtime import apply_matmul_precision

        torch.set_float32_matmul_precision("medium")
        apply_matmul_precision(TrainConfig())
        assert torch.get_float32_matmul_precision() == "medium"


class TestEvalScriptSetup:
    def test_a_config_error_stops_before_the_process_group(self, monkeypatch):
        root = Path(__file__).resolve().parents[2]
        monkeypatch.syspath_prepend(str(root / "scripts"))
        import eval as eval_script

        inits: list = []
        monkeypatch.setattr(eval_script, "get_world_info", lambda: (0, 0, 4))
        monkeypatch.setattr(eval_script, "init_distributed", lambda cfg, seed: inits.append(seed))
        debug = str(root / "configs" / "train" / "debug.toml")
        monkeypatch.setattr("sys.argv", ["eval.py", debug, "--train.seq_len=1024"])

        with pytest.raises(ValueError, match=r"train\.seq_len \(1024\) exceeds model\.max_seq_len"):
            eval_script.main()
        assert inits == []


class TestPpGroup:
    def test_derives_the_group_from_the_mesh(self):
        from kempnerforge.training.runtime import pp_group

        mesh = FakeMesh(("pp", "dp_shard"))
        assert pp_group(dataclasses.replace(_runtime(), device_mesh=mesh)) == "group:pp"

    def test_without_a_mesh_raises_rather_than_asserting(self):
        from kempnerforge.training.runtime import pp_group

        with pytest.raises(RuntimeError, match="requires a device mesh"):
            pp_group(_runtime())


class TinyMoEModel(nn.Module):
    """Text model exposing the MoE hooks the loop reaches through inner_transformer."""

    def __init__(self, aux=0.5, z=0.25, counts=None) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, DIM)
        self.out = nn.Linear(DIM, VOCAB)
        self._aux, self._z = aux, z
        self._counts = counts if counts is not None else {"0": torch.tensor([2.0, 6.0])}
        self.moe_steps: list = []

    def forward(self, input_ids, doc_ids=None):
        return self.out(self.embed(input_ids))

    def set_moe_step(self, step, max_steps) -> None:
        self.moe_steps.append((step, max_steps))

    def get_moe_aux_loss(self):
        return torch.tensor(self._aux)

    def get_moe_router_z_loss(self):
        return torch.tensor(self._z)

    def get_expert_counts(self):
        return self._counts


class TinyMoTMoEModel(TinyMoEModel):
    """``TinyMoEModel`` with MoT's per-modality routers: no flat counts, counts per modality."""

    def __init__(self, mot_counts) -> None:
        super().__init__(counts={})
        self._mot_counts = mot_counts

    def get_mot_expert_counts(self):
        return self._mot_counts


def _moe_config(z_weight=0.0, aux_weight=0.1, **kw):
    config = make_config(**kw)
    config.model.moe.num_experts = 4
    config.model.moe.aux_loss_weight = aux_weight
    config.model.moe.router_z_loss_weight = z_weight
    return config


class TestMoELossComposition:
    def test_aux_loss_is_added_with_its_weight(self):
        model = TinyMoEModel(aux=0.5, z=0.25)
        plain = make_session(make_config(), model=TinyTextModel())
        base = plain.step_fn(plain, 0).loss

        session = make_session(_moe_config(aux_weight=2.0), model=model)
        torch.manual_seed(0)
        loss = session.step_fn(session, 0).loss
        assert loss != base
        assert session.model.moe_steps == [(0, session.config.train.max_steps)]

    def test_z_loss_only_applies_when_its_weight_is_positive(self):
        torch.manual_seed(0)
        off = make_session(_moe_config(z_weight=0.0), model=TinyMoEModel())
        loss_off = off.step_fn(off, 0).loss
        torch.manual_seed(0)
        on = make_session(_moe_config(z_weight=4.0), model=TinyMoEModel())
        loss_on = on.step_fn(on, 0).loss
        assert loss_on == pytest.approx(loss_off + 4.0 * 0.25, abs=1e-4)

    def test_set_moe_step_receives_the_live_step(self):
        session = make_session(_moe_config(), model=TinyMoEModel())
        session.step_fn(session, 7)
        assert session.model.moe_steps == [(7, session.config.train.max_steps)]


def _sigmoid_moe_session(**train_kwargs):
    """A session around a real sigmoid-router MoE ``Transformer`` on CPU."""
    from kempnerforge.model.transformer import Transformer

    config = _moe_config(**train_kwargs)
    config.model.moe.router = "sigmoid_topk"
    torch.manual_seed(0)
    model = Transformer(config.model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=0.05)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _s: 1.0)
    return make_session(config, model=model, optimizer=optimizer, scheduler=scheduler)


class TestRouterBalancing:
    """The loop balances the sigmoid routers once per optimizer step (#571)."""

    def test_routers_balance_once_per_optimizer_step(self, monkeypatch):
        from kempnerforge.model.router import SigmoidTopKRouter
        from kempnerforge.model.transformer import Transformer

        session = _sigmoid_moe_session(max_steps=3, grad_accum_steps=2)
        balance, calls, events = Transformer.balance_routers, [], []

        def counted(model):
            events.append("balance")
            calls.append([int(r.pending_counts.sum()) for r in routers])
            balance(model)

        def logged(name, step):
            def run(*args, **kwargs):
                events.append(name)
                return step(*args, **kwargs)

            return run

        monkeypatch.setattr(Transformer, "balance_routers", counted)
        monkeypatch.setattr(session.optimizer, "step", logged("optimizer", session.optimizer.step))
        monkeypatch.setattr(session.scheduler, "step", logged("scheduler", session.scheduler.step))
        routers = [m for m in session.model.modules() if isinstance(m, SigmoidTopKRouter)]
        emas = [router.expert_ema.clone() for router in routers]
        run_training_loop(session)
        tc = session.config.train
        per_step = 2 * tc.batch_size * tc.seq_len * session.config.model.moe.top_k
        assert calls == [[per_step] * len(routers)] * 3
        assert events == ["optimizer", "balance", "scheduler"] * 3
        assert all(not router.pending_counts.any() for router in routers)
        assert all(not torch.equal(r.expert_ema, e) for r, e in zip(routers, emas, strict=True))

    def test_a_step_skipped_for_a_nan_loss_drops_its_counts(self, monkeypatch):
        from kempnerforge.model.router import SigmoidTopKRouter

        session = _sigmoid_moe_session(max_steps=1)
        monkeypatch.setattr(session.nan_detector, "check_loss", lambda *_a, **_k: False)
        run_training_loop(session)
        for router in (m for m in session.model.modules() if isinstance(m, SigmoidTopKRouter)):
            assert not router.pending_counts.any()
            assert torch.equal(router.expert_ema, torch.full((4,), 0.25))


class TestMoEMetrics:
    def _run_one_step(self, model, config):
        session = make_session(config, model=model)
        logged: list = []
        session.tracker.log_eval = lambda m, s: logged.append((m, s))  # type: ignore[method-assign]
        run_training_loop(session)
        return logged

    def _moe_metrics(self, model):
        logged = self._run_one_step(model, _moe_config(max_steps=1))
        return [m for m, _ in logged if "moe/aux_loss" in m][0]

    def test_expert_balance_covers_mot_routers(self):
        """MoT counts arrive per layer and modality; the image loads are 0.25 and 0.75."""
        mot = {1: {"image": torch.tensor([1.0, 3.0]), "text": torch.tensor([4.0, 4.0])}}
        moe = self._moe_metrics(TinyMoTMoEModel(mot))
        assert moe["moe/expert_balance"] == pytest.approx(1 / 3)
        assert moe["moe/expert_balance/image"] == pytest.approx(1 / 3)
        assert moe["moe/expert_balance/text"] == pytest.approx(1.0)

    def test_expert_balance_normalizes_each_router(self):
        """Balanced routers read 1.0 whatever tokens each saw; raw counts would read 0.25."""
        mot = {
            1: {"image": torch.tensor([2.0, 2.0]), "text": torch.tensor([8.0, 8.0])},
            3: {"image": torch.tensor([2.0, 2.0]), "text": torch.tensor([8.0, 8.0])},
        }
        moe = self._moe_metrics(TinyMoTMoEModel(mot))
        assert moe["moe/expert_balance"] == pytest.approx(1.0)

    def test_expert_balance_skips_a_router_that_saw_no_tokens(self):
        mot = {1: {"image": torch.tensor([0.0, 0.0]), "text": torch.tensor([3.0, 1.0])}}
        moe = self._moe_metrics(TinyMoTMoEModel(mot))
        assert moe["moe/expert_balance"] == pytest.approx(1 / 3)
        assert "moe/expert_balance/image" not in moe

    def test_a_model_without_mot_counts_has_no_mot_routers(self):
        """A custom MoE model need not implement ``get_mot_expert_counts``."""
        assert not hasattr(TinyMoEModel(), "get_mot_expert_counts")
        moe = self._moe_metrics(TinyMoEModel(counts={"0": torch.tensor([2.0, 8.0])}))
        assert moe["moe/expert_balance"] == pytest.approx(0.25)
        assert not any(key.startswith("moe/expert_balance/") for key in moe)

    def test_expert_balance_is_min_over_max(self):
        model = TinyMoEModel(counts={"0": torch.tensor([2.0, 8.0])})
        logged = self._run_one_step(model, _moe_config(max_steps=1))
        moe = [m for m, _ in logged if "moe/aux_loss" in m][0]
        assert moe["moe/expert_balance"] == pytest.approx(0.25)
        assert moe["moe/aux_loss"] == pytest.approx(0.5)
        assert moe["moe/router_z_loss"] == pytest.approx(0.25)

    def test_balance_is_omitted_when_there_are_no_counts(self):
        logged = self._run_one_step(TinyMoEModel(counts={}), _moe_config(max_steps=1))
        moe = [m for m, _ in logged if "moe/aux_loss" in m][0]
        assert "moe/expert_balance" not in moe


class TestModuleLearningRateMetrics:
    """Each module of ``optimizer.lr_multipliers`` logs its rate as ``lr/<module>``."""

    @staticmethod
    def _session(name="adamw", **multipliers):
        from kempnerforge.config.optimizer import OptimizerConfig
        from kempnerforge.training.optimizer import build_optimizer

        model = TinyTextModel()
        config = OptimizerConfig(name=name, lr=0.05, fused=False, lr_multipliers=multipliers)
        optimizer = build_optimizer(model, config, module_patterns={"out": ["out.*"]})
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0 / (s + 1))
        session = make_session(
            make_config(max_steps=2), model=model, optimizer=optimizer, scheduler=scheduler
        )
        logged: list = []
        session.tracker.log_eval = lambda m, s: logged.append((m, s))  # type: ignore[method-assign]
        return session, logged

    @staticmethod
    def _logged_names(name="adamw", **multipliers) -> set[str]:
        """Every metric name the loop sends a logging backend in a two-step run."""
        session, _ = TestModuleLearningRateMetrics._session(name, **multipliers)
        session.tracker = _make_tracker(session.config)
        session.tracker.metrics_config.log_interval = 1
        names: set[str] = set()

        class Recorder:
            def log(self, metrics, step):
                names.update(metrics)

        session.tracker._backends.append(Recorder())
        run_training_loop(session)
        return names

    @pytest.mark.parametrize("name", ["adamw", "muon"])
    @pytest.mark.parametrize("log_interval", [1, 3])
    def test_the_loop_logs_the_module_rates_the_update_used(self, name, log_interval):
        """Module rates describe the same update as the scalar training rate."""
        session, logged = self._session(name, out=2.0)
        session.config.train.max_steps = 4
        session.tracker.metrics_config.log_interval = log_interval
        run_training_loop(session)
        rates = [(m, s) for m, s in logged if any(k.startswith("lr/") for k in m)]
        expected = []
        for step in range(1, 5):
            if step == 1 or step % log_interval == 0:
                metrics = {"lr/out": pytest.approx(0.1 / step)}
                if name == "muon":
                    metrics["lr_adamw/out"] = pytest.approx(0.1 / step)
                expected.append((metrics, step))
        assert rates == expected

    def test_no_module_logs_no_rate(self):
        session, logged = self._session()
        session.tracker.metrics_config.log_interval = 1
        run_training_loop(session)
        assert not any(
            key.startswith(("lr/", "lr_adamw/")) for metrics, _ in logged for key in metrics
        )

    def test_no_logged_name_nests_under_another(self):
        """A file-based store keeps each name as a path, so ``a/b`` cannot sit beside ``a``."""
        names = self._logged_names("muon", out=2.0)
        assert {"train/lr", "lr/out", "lr_adamw/out"} <= names
        assert not [(a, b) for a in names for b in names if b.startswith(f"{a}/")]

    def test_a_file_store_keeps_every_name(self, tmp_path, monkeypatch):
        mlflow = pytest.importorskip("mlflow")
        from mlflow.entities import Metric

        names = sorted(self._logged_names("muon", out=2.0))
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
        client = mlflow.MlflowClient(tracking_uri=(tmp_path / "mlruns").as_uri())
        run = client.create_run(client.create_experiment("names"))
        client.log_batch(run.info.run_id, metrics=[Metric(n, 1.0, 0, 1) for n in names])
        history = client.get_run(run.info.run_id).data.metrics
        assert sorted(history) == names


class TestStageChangeWarmStart:
    """A second stage warm-starts from the first without its optimizer, with other groups.

    Both stages list the same ``optimizer.lr_multipliers``; the frozen module or the
    weight-decay scope changes, and with it the param groups the scheduler state belongs to.
    """

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_encoder = nn.Linear(DIM, DIM)
            self.adapter = nn.Linear(DIM, DIM)
            self.transformer = nn.Linear(DIM, DIM)

    @staticmethod
    def _step(session, _step):
        from kempnerforge.training.loop import StepResult

        model = session.model
        loss = model.transformer(model.adapter(model.vision_encoder(torch.ones(2, DIM))))
        loss = loss.square().mean()
        loss.backward()
        return StepResult(loss=loss.item(), grad_norm=0.0, text_tokens=1)

    @classmethod
    def _stage(cls, monkeypatch, frozen, scope, max_steps, **checkpoint):
        """Run one stage through ``run_training`` and return the rates logged at each step."""
        import kempnerforge.training.entry as entry
        from kempnerforge.config.vlm import FreezeSpec
        from kempnerforge.metrics.tracker import MetricsTracker
        from kempnerforge.training.freeze import apply_freeze_specs

        config = _vlm_config(freeze=[FreezeSpec(frozen, True)])
        config.train.max_steps = max_steps
        config.optimizer.lr = 2e-4
        config.optimizer.fused = False
        config.optimizer.weight_decay_scope = scope
        config.optimizer.lr_multipliers = {"vision_encoder": 0.03, "adapter": 5.0}
        config.scheduler.warmup_steps = 5
        config.scheduler.decay_steps = 55
        config.scheduler.min_lr_ratio = 0.1
        config.checkpoint = CheckpointConfig(interval=1000, **checkpoint)
        config.metrics.log_interval = 1
        torch.manual_seed(0)
        model = cls._Model()
        assert config.vlm is not None
        apply_freeze_specs(model, config.vlm.freeze, config.vlm.module_patterns)
        monkeypatch.setattr(entry, "setup_distributed", lambda _config: _runtime())
        monkeypatch.setattr(entry, "ShutdownHandler", lambda **_kw: FakeShutdownHandler())
        monkeypatch.setattr(entry, "build_model", lambda *_a, **_k: (model, None))
        monkeypatch.setattr(entry, "build_profiler", lambda *_a, **_k: None)
        monkeypatch.setattr(entry, "build_data_pipeline", lambda *_a, **_k: DataPipeline())
        monkeypatch.setattr(entry, "build_eval_dataloader", lambda *_a, **_k: None)
        monkeypatch.setattr(entry, "destroy_distributed", lambda: None)
        rates: dict[int, dict[str, float]] = {}
        end_step = MetricsTracker.end_step

        def record_end_step(self, **kwargs):
            rates.setdefault(kwargs["step"], {})["train/lr"] = kwargs["lr"]
            return end_step(self, **kwargs)

        def record_log_eval(self, metrics, step):
            rates.setdefault(step, {}).update(
                {name: rate for name, rate in metrics.items() if name.startswith("lr")}
            )

        monkeypatch.setattr(MetricsTracker, "end_step", record_end_step)
        monkeypatch.setattr(MetricsTracker, "log_eval", record_log_eval)
        entry.run_training(config, step_fn=cls._step)
        return rates

    @staticmethod
    def _factor(step: int) -> float:
        return 0.1 + 0.45 * (1 + math.cos(math.pi * (step - 5) / 55))

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            (
                ("transformer", "exclude_norms_and_biases"),
                ("vision_encoder", "exclude_norms_and_biases"),
            ),
            (("vision_encoder", "all"), ("vision_encoder", "exclude_norms_and_biases")),
        ],
        ids=["frozen-module-swapped", "scope-changed"],
    )
    def test_each_group_continues_at_its_module_rate(self, tmp_path, monkeypatch, first, second):
        first_rates = self._stage(monkeypatch, *first, 10, dir=str(tmp_path / "first"))
        assert first_rates[10]["lr/adapter"] == pytest.approx(1e-3 * self._factor(9))
        rates = self._stage(
            monkeypatch,
            *second,
            12,
            dir=str(tmp_path / "second"),
            load_path=str(tmp_path / "first" / "step_10"),
            exclude_from_loading=["optimizer"],
        )
        assert sorted(rates) == [11, 12]
        assert rates[11] == {
            "train/lr": pytest.approx(2e-4 * self._factor(10), rel=1e-6),
            "lr/adapter": pytest.approx(1e-3 * self._factor(10), rel=1e-6),
        }
        assert rates[12] == {
            "train/lr": pytest.approx(2e-4 * self._factor(11), rel=1e-6),
            "lr/adapter": pytest.approx(1e-3 * self._factor(11), rel=1e-6),
        }


class TestPerDatasetMetrics:
    def _mixture_session(self, max_steps=1):
        data = _mixture_pipeline()
        batch = {
            "input_ids": torch.zeros(4, 4, dtype=torch.long),
            "labels": torch.zeros(4, 4, dtype=torch.long),
            "dataset_idx": torch.tensor([0, 0, 1, 1]),
        }
        data.dataloader = [batch]
        config = make_config(max_steps=max_steps, batch_size=4)
        session = make_session(config, data=data, phases=PhaseState())
        logged: list = []
        session.tracker.log_eval = lambda m, s: logged.append(m)  # type: ignore[method-assign]
        return session, logged

    def test_step_reports_per_dataset_losses_and_tokens(self):
        session, _ = self._mixture_session()
        result = session.step_fn(session, 0)
        assert result.dataset_tokens.tolist() == [2 * 4, 2 * 4]
        assert result.dataset_losses.shape == (2, 2)
        assert result.dataset_losses[1].tolist() == [2 * 4, 2 * 4]

    def test_loop_logs_the_mean_and_the_token_totals(self):
        session, logged = self._mixture_session()
        run_training_loop(session)
        ds = [m for m in logged if any(k.startswith("loss/") for k in m)][0]
        assert set(ds) == {"loss/a", "loss/b", "data/a/tokens", "data/b/tokens"}
        assert ds["data/a/tokens"] == 8.0

    def test_a_source_absent_from_the_batch_is_omitted(self):
        session, logged = self._mixture_session()
        session.batches.pipeline.dataloader = [
            {
                "input_ids": torch.zeros(4, 4, dtype=torch.long),
                "labels": torch.zeros(4, 4, dtype=torch.long),
                "dataset_idx": torch.tensor([0, 0, 0, 0]),
            }
        ]
        run_training_loop(session)
        ds = [m for m in logged if any(k.startswith("loss/") for k in m)][0]
        assert set(ds) == {"loss/a", "data/a/tokens"}

    def test_a_step_body_without_losses_logs_the_token_counts(self):
        """A custom step body may report a source's tokens without its loss."""
        from kempnerforge.training.loop import StepResult

        session, logged = self._mixture_session()

        def tokens_only(session, step):
            return StepResult(loss=1.0, grad_norm=0.0, dataset_tokens=torch.tensor([3, 0]))

        session.step_fn = tokens_only
        run_training_loop(session)
        ds = [m for m in logged if any(k.startswith("data/a/") for k in m)][0]
        assert ds == {"data/a/tokens": 3.0}

    @staticmethod
    def _random_batch(sources: list[int], seed: int) -> dict[str, torch.Tensor]:
        """Four rows of four tokens from ``sources``; row 0's first label is -100."""
        generator = torch.Generator().manual_seed(seed)
        labels = torch.randint(0, VOCAB, (4, 4), generator=generator)
        labels[0, 0] = -100
        return {
            "input_ids": torch.randint(0, VOCAB, (4, 4), generator=generator),
            "labels": labels,
            "dataset_idx": torch.tensor(sources),
        }

    def _logits_and_metrics(self, monkeypatch, batches, **train):
        """Run one step over ``batches``; return each micro-step's logits and the metrics."""
        torch.manual_seed(0)
        data = _mixture_pipeline()
        data.dataloader = batches
        config = make_config(max_steps=1, batch_size=4, grad_accum_steps=len(batches), **train)
        session = make_session(config, data=data, phases=PhaseState())
        logits: list[torch.Tensor] = []
        session.model.out.register_forward_hook(lambda _m, _i, out: logits.append(out.detach()))
        logged: list[dict] = []
        monkeypatch.setattr(session.tracker, "log_eval", lambda m, s: logged.append(dict(m)))
        run_training_loop(session)
        return logits, [m for m in logged if any(k.startswith("loss/") for k in m)][0]

    def test_the_loss_is_weighted_by_token_over_the_micro_steps(self, monkeypatch):
        """One row of ``a`` in the first micro-step and three in the second weigh by their
        labeled tokens; a -100 label counts toward the positions but not the loss."""
        batches = [self._random_batch([0, 1, 1, 1], 1), self._random_batch([0, 0, 0, 1], 2)]
        logits, ds = self._logits_and_metrics(monkeypatch, batches)
        total = count = 0.0
        for out, batch in zip(logits, batches, strict=True):
            rows = batch["dataset_idx"] == 0
            labels = batch["labels"][rows].reshape(-1)
            total += F.cross_entropy(
                out[rows].reshape(-1, VOCAB), labels, ignore_index=-100, reduction="sum"
            ).item()
            count += int((labels != -100).sum())
        assert count == (1 + 3) * 4 - 2
        assert ds["loss/a"] == pytest.approx(total / count, rel=1e-6)
        assert ds["data/a/tokens"] == (1 + 3) * 4

    def test_the_step_before_a_logged_one_counts_its_sources(self):
        """``text_step`` gets the steps done so far, so step 9 is logged step 10, which the
        default ``log_interval`` of 10 logs: it counts both the tokens and the loss."""
        session, _ = self._mixture_session()
        result = session.step_fn(session, 9)
        assert result.dataset_tokens is not None
        assert result.dataset_losses is not None

    def test_a_step_that_is_not_logged_counts_no_source(self, monkeypatch):
        """``text_step`` gets the steps done so far, so step 4 is logged step 5, not logged:
        it runs no source cross-entropy and counts no source tokens."""
        session, _ = self._mixture_session()
        calls: list[int] = []
        cross_entropy = F.cross_entropy
        monkeypatch.setattr(
            F, "cross_entropy", lambda *a, **k: calls.append(1) or cross_entropy(*a, **k)
        )
        result = session.step_fn(session, 4)
        assert len(calls) == 1
        assert result.dataset_losses is None
        assert result.dataset_tokens is None

    def test_bf16_logits_give_an_fp32_source_loss(self):
        """Per-token losses are taken in fp32, so bf16 logits do not round them to bf16."""
        from kempnerforge.training.loop import _source_cross_entropy

        generator = torch.Generator().manual_seed(0)
        logits = (4 * torch.randn(8, 512, 256, generator=generator)).to(torch.bfloat16)
        labels = torch.randint(0, 256, (8, 512), generator=generator)
        sources = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
        sums = _source_cross_entropy(logits, labels, sources, 2, chunk=1000)
        for source in (0, 1):
            rows = sources == source
            exact = F.cross_entropy(
                logits[rows].double().reshape(-1, 256), labels[rows].reshape(-1)
            ).item()
            assert sums[1, source] == rows.sum() * 512
            assert (sums[0, source] / sums[1, source]).item() == pytest.approx(exact, rel=1e-6)

    def test_the_loss_leaves_out_the_z_loss_of_the_training_loss(self, monkeypatch):
        from kempnerforge.training.loss import z_loss

        batch = self._random_batch([0, 0, 1, 1], 3)
        torch.manual_seed(0)
        data = _mixture_pipeline()
        data.dataloader = [batch]
        session = make_session(
            make_config(max_steps=1, batch_size=4), data=data, phases=PhaseState()
        )
        base = session.loss_fn
        session.loss_fn = lambda logits, labels: base(logits, labels) + z_loss(logits, 1.0)
        logits: list[torch.Tensor] = []
        session.model.out.register_forward_hook(lambda _m, _i, out: logits.append(out.detach()))
        logged: list[dict] = []
        monkeypatch.setattr(session.tracker, "log_eval", lambda m, s: logged.append(dict(m)))
        run_training_loop(session)
        rows = batch["dataset_idx"] == 0
        plain = F.cross_entropy(
            logits[0][rows].reshape(-1, VOCAB), batch["labels"][rows].reshape(-1)
        )
        ds = [m for m in logged if "loss/a" in m][0]
        assert ds["loss/a"] == pytest.approx(plain.item(), rel=1e-6)

    def test_chunking_does_not_change_the_loss(self, monkeypatch):
        batches = [self._random_batch([0, 1, 0, 1], 4)]
        _, small = self._logits_and_metrics(monkeypatch, batches, ce_chunk_size=3)
        _, whole = self._logits_and_metrics(monkeypatch, batches, ce_chunk_size=1000)
        assert small["loss/a"] == pytest.approx(whole["loss/a"], rel=1e-6)
        assert small["loss/b"] == pytest.approx(whole["loss/b"], rel=1e-6)

    def test_the_source_loss_runs_at_most_1024_tokens_at_a_time(self, monkeypatch):
        """At a 128k vocabulary a 4096-token chunk's fp32 logits and log-softmax are about
        4 GB, so the chunk is capped at 1024 tokens; a smaller ``ce_chunk_size`` is kept."""
        import kempnerforge.training.loop as loop

        chunks: list[int] = []
        source_ce = loop._source_cross_entropy

        def record(logits, labels, sources, n_sources, chunk):
            chunks.append(chunk)
            return source_ce(logits, labels, sources, n_sources, chunk)

        monkeypatch.setattr(loop, "_source_cross_entropy", record)
        batches = [self._random_batch([0, 1, 0, 1], 4)]
        for size in (0, 4096, 3):
            self._logits_and_metrics(monkeypatch, batches, ce_chunk_size=size)
        assert chunks == [1024, 1024, 3]


class TestLoopPeriodicWork:
    def test_nccl_failure_fails_the_run_without_a_final_save(self, monkeypatch):
        """The pending save is drained, then the run raises so the job does not end as done."""
        import kempnerforge.training.loop as loop

        monkeypatch.setattr(loop, "check_nccl_health", lambda: False)
        config = make_config(max_steps=6)
        config.train.nccl_health_check_interval = 1
        session = make_session(config)
        with pytest.raises(RuntimeError, match="NCCL health check failed at step 1"):
            run_training_loop(session)
        ckpt = session.checkpointer
        assert isinstance(ckpt, FakeCheckpointManager)
        assert ckpt.saves == []
        assert ckpt.waits == 1

    def test_healthy_nccl_does_not_stop_the_run(self, monkeypatch):
        import kempnerforge.training.loop as loop

        monkeypatch.setattr(loop, "check_nccl_health", lambda: True)
        config = make_config(max_steps=3)
        config.train.nccl_health_check_interval = 1
        step, _ = run_training_loop(make_session(config))
        assert step == 3

    def test_eval_runs_on_its_interval_and_feeds_the_hook(self, monkeypatch):
        import kempnerforge.training.loop as loop
        from kempnerforge.config.eval import EvalConfig

        monkeypatch.setattr(loop, "run_eval", lambda *a, **k: {"eval/loss": 1.5})
        config = make_config(max_steps=4)
        config.eval = EvalConfig(enabled=True, interval=2, steps=1, dataset_path="/x")
        hook = RecordingHook()
        session = make_session(config, eval_dataloader=["BATCH"], hooks=HookRunner([hook]))
        evals: list = []
        session.hooks.on_eval_end = lambda m, s: evals.append(s)  # type: ignore[method-assign]
        run_training_loop(session)
        assert evals == [2, 4]

    def test_eval_is_skipped_without_a_dataloader(self, monkeypatch):
        import kempnerforge.training.loop as loop
        from kempnerforge.config.eval import EvalConfig

        def _boom(*a, **k):
            raise AssertionError("run_eval must not be called without a loader")

        monkeypatch.setattr(loop, "run_eval", _boom)
        config = make_config(max_steps=2)
        config.eval = EvalConfig(enabled=True, interval=1, steps=1, dataset_path="/x")
        run_training_loop(make_session(config, eval_dataloader=None))

    def test_eval_runs_at_the_optimizers_evaluation_point(self, monkeypatch):
        """A schedule-free run evaluates its averaged weights x and trains on at y, bit for bit."""
        import kempnerforge.training.loop as loop
        from kempnerforge.config.eval import EvalConfig
        from kempnerforge.training.optimizer import ScheduleFreeAdamW

        def build():
            torch.manual_seed(0)
            model = TinyTextModel()
            return model, ScheduleFreeAdamW(model.parameters(), lr=0.05)

        seen: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []

        def recording_eval(model, *args, **kwargs):
            params = list(model.parameters())
            x = [optimizer.state[p]["x"] for p in params]
            seen.append(([p.detach().clone() for p in params], [t.clone() for t in x]))
            return {}

        monkeypatch.setattr(loop, "run_eval", recording_eval)
        config = make_config(max_steps=4)
        config.eval = EvalConfig(enabled=True, interval=2, steps=1, dataset_path="/x")
        model, optimizer = build()
        run_training_loop(
            make_session(config, model=model, optimizer=optimizer, eval_dataloader=["BATCH"])
        )
        assert len(seen) == 2
        for at_eval, x in seen:
            assert all(torch.equal(a, b) for a, b in zip(at_eval, x, strict=True))

        plain, plain_opt = build()
        run_training_loop(
            make_session(config, model=plain, optimizer=plain_opt, eval_dataloader=None)
        )
        for a, b in zip(model.parameters(), plain.parameters(), strict=True):
            assert torch.equal(a, b), "evaluating at x changed the training run"

    def test_profiler_is_started_stepped_and_stopped(self):
        class CountingProfiler:
            def __init__(self) -> None:
                self.started = self.stopped = self.steps = 0

            def start(self) -> None:
                self.started += 1

            def stop(self) -> None:
                self.stopped += 1

            def step(self) -> None:
                self.steps += 1

        prof = CountingProfiler()
        session = make_session(
            make_config(max_steps=3),
            profiler=prof,
            runtime=dataclasses.replace(_runtime(), rank=1),
        )
        run_training_loop(session)
        assert (prof.started, prof.steps, prof.stopped) == (1, 3, 1)

    def test_phase_transition_resets_the_batch_iterator(self):
        data = _mixture_pipeline()
        data.dataloader = [
            {
                "input_ids": torch.zeros(2, 4, dtype=torch.long),
                "labels": torch.zeros(2, 4, dtype=torch.long),
            }
        ]
        config = make_config(max_steps=3)
        config.data = DataConfig(
            phases=[TrainingPhase(start_step=2, dataset_weights={"a": 5.0}, lr_scale=0.5)]
        )
        phases = build_phase_state(config, data, step=0)
        session = make_session(config, data=data, phases=phases)
        run_training_loop(session)
        assert data.mixture_sampler.calls  # type: ignore[union-attr]
        assert phases.lr_scale == 0.5


def _head_config(max_steps: int) -> JobConfig:
    """A VLM config whose build freezes ``TinyVlmModel.proj``; a stage at step 2 unfreezes it."""
    from kempnerforge.config.vlm import DEFAULT_MODULE_PATTERNS, FreezeSpec, FreezeStage

    config = _vlm_config(
        freeze=[FreezeSpec("head")],
        freeze_schedule=(FreezeStage(start_step=2, specs=(FreezeSpec("head", False),)),),
        module_patterns={**DEFAULT_MODULE_PATTERNS, "head": ["proj.*"]},
    )
    config.train.max_steps = max_steps
    config.train.batch_size, config.train.seq_len = 2, 4
    config.checkpoint.interval = 1000
    config.optimizer.fused = False
    return config


def _built_with_a_frozen_head(
    config: JobConfig, compiled: bool = False
) -> tuple[Any, torch.optim.Optimizer]:
    """Build the model, freeze it and compile it as the build does, and build the optimizer as
    run_training does."""
    import kempnerforge.training.entry as entry
    from kempnerforge.training.freeze import apply_freeze_specs
    from kempnerforge.training.optimizer import build_optimizer

    assert config.vlm is not None
    torch.manual_seed(0)
    model: Any = TracedOnceVlmModel() if compiled else TinyVlmModel()
    apply_freeze_specs(model, config.vlm.freeze, config.vlm.module_patterns)
    if compiled:
        model = torch.compile(model, backend="aot_eager")
    with entry._trainable_for_the_run(model, config):
        optimizer = build_optimizer(model, config.optimizer)
    return model, optimizer


_VLM_BATCH = {
    "pixel_values": torch.zeros(2, 3, 4, 4),
    "input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
    "labels": torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]]),
}


class TestUnfreezeAtAStage:
    """A module the build froze trains once a FreezeStage unfreezes it."""

    def _run(self, max_steps: int, compiled: bool = False) -> tuple[Any, list]:
        config = _head_config(max_steps)
        model, optimizer = _built_with_a_frozen_head(config, compiled)
        initial = [p.detach().clone() for p in model.proj.parameters()]
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _s: 1.0)
        session = make_session(
            config,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            data=DataPipeline(dataloader=[_VLM_BATCH]),
        )
        session.step_fn = vlm_step
        run_training_loop(session)
        return model, initial

    @pytest.mark.parametrize("compiled", [False, True])
    def test_the_module_is_untouched_until_the_stage(self, compiled):
        model, initial = self._run(max_steps=2, compiled=compiled)
        assert all(p.requires_grad for p in model.proj.parameters())
        assert all(torch.equal(p, i) for p, i in zip(model.proj.parameters(), initial, strict=True))

    @pytest.mark.parametrize("compiled", [False, True])
    def test_the_module_trains_after_the_stage(self, compiled):
        model, initial = self._run(max_steps=3, compiled=compiled)
        pairs = zip(model.proj.parameters(), initial, strict=True)
        assert all(not torch.equal(p, i) for p, i in pairs)

    def test_the_stage_refreshes_the_fsdp_dtypes_of_what_it_unfroze(self, monkeypatch):
        import kempnerforge.training.loop as loop

        refreshed: list = []
        monkeypatch.setattr(loop, "refresh_fsdp_dtypes", lambda m, params: refreshed.append(params))
        model, _ = self._run(max_steps=2)
        assert [[id(p) for p in params] for params in refreshed] == [
            [id(p) for p in model.proj.parameters()]
        ]


class TestResumePastAnUnfreezeStage:
    """A resume keeps a module that a stage unfreezes in the optimizer, with its saved state."""

    @pytest.mark.parametrize("compiled", [False, True])
    @pytest.mark.parametrize("saved_step", [1, 3])
    def test_the_resumed_optimizer_holds_the_module_and_its_state(
        self, monkeypatch, tmp_path, saved_step, compiled
    ):
        """The stage after step 2 unfreezes the head the build froze. Saved at step 3, the head
        resumes trainable with the AdamW moments it was saved with; saved at step 1, it resumes
        frozen, held by the optimizer with no state."""
        import kempnerforge.training.entry as entry
        from kempnerforge.checkpoint.manager import CheckpointManager
        from kempnerforge.training.loop import _apply_stage_specs

        config = _head_config(max_steps=4)
        config.checkpoint.dir = str(tmp_path / "ckpt")
        assert config.vlm is not None
        model, optimizer = _built_with_a_frozen_head(config, compiled)
        loss_fn = torch.nn.functional.cross_entropy
        for step in range(1, saved_step + 1):
            logits, labels = model(None, _VLM_BATCH["input_ids"], _VLM_BATCH["labels"])
            loss_fn(logits.reshape(-1, VOCAB), labels.reshape(-1)).backward()
            optimizer.step()
            optimizer.zero_grad()
            if step == 2:
                stage = config.vlm.freeze_schedule[0]
                _apply_stage_specs(model, stage.specs, config.vlm.module_patterns)
        CheckpointManager(config.checkpoint, model, optimizer).save(
            step=saved_step, extra=checkpoint_extra(config, saved_step, PhaseState())
        )

        resumed, resumed_optimizer = _built_with_a_frozen_head(config, compiled)
        saved = Path(config.checkpoint.dir) / f"step_{saved_step}"
        monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: saved)
        manager = CheckpointManager(config.checkpoint, resumed, resumed_optimizer)
        assert entry.restore_checkpoint(config, resumed, None, manager) == (saved_step, 0)

        held = {id(p) for group in resumed_optimizer.param_groups for p in group["params"]}
        for param, loaded in zip(model.proj.parameters(), resumed.proj.parameters(), strict=True):
            assert id(loaded) in held
            assert torch.equal(param, loaded)
            assert loaded.requires_grad is (saved_step > 2)
            if saved_step > 2:
                for key in ("exp_avg", "exp_avg_sq"):
                    saved_state = optimizer.state[param][key]
                    assert torch.equal(resumed_optimizer.state[loaded][key], saved_state)
            else:
                assert not resumed_optimizer.state.get(loaded)


class TestResumeACheckpointThatLeftTheModuleOut:
    """A checkpoint whose optimizer did not hold the module a stage unfreezes resumes that
    module with empty optimizer state and every other parameter with its saved state."""

    @pytest.mark.parametrize(
        ("saved_by", "saved_step"),
        [("main", 1), ("main", 3), ("a_run_without_the_stage", 1)],
    )
    def test_the_module_resumes_without_state_and_trains_from_its_stage(
        self, monkeypatch, tmp_path, saved_by, saved_step
    ):
        """main built its optimizer without the head the build froze, and so does a run with
        no stage that unfreezes it. Resumed into a run whose stage after step 2 unfreezes the
        head, the head is held with no state, the other parameters keep their saved moments,
        and the head trains from its stage on. The run without the stage is read through
        checkpoint.load_path into an empty checkpoint.dir."""
        import kempnerforge.training.entry as entry
        from kempnerforge.checkpoint.manager import CheckpointManager
        from kempnerforge.training.freeze import apply_freeze_specs
        from kempnerforge.training.loop import _apply_stage_specs
        from kempnerforge.training.optimizer import build_optimizer

        config = _head_config(max_steps=4)
        config.checkpoint.dir = str(tmp_path / "ckpt")
        assert config.vlm is not None
        stage = config.vlm.freeze_schedule[0]
        saving_config = _head_config(max_steps=4)
        saving_config.checkpoint.dir = config.checkpoint.dir
        assert saving_config.vlm is not None
        if saved_by == "main":
            torch.manual_seed(0)
            model = TinyVlmModel()
            apply_freeze_specs(model, config.vlm.freeze, config.vlm.module_patterns)
            optimizer = build_optimizer(model, config.optimizer)
        else:
            saving_config.vlm.freeze_schedule = ()
            model, optimizer = _built_with_a_frozen_head(saving_config)

        def train_step(m: Any, opt: torch.optim.Optimizer) -> None:
            logits, labels = m(None, _VLM_BATCH["input_ids"], _VLM_BATCH["labels"])
            torch.nn.functional.cross_entropy(
                logits.reshape(-1, VOCAB), labels.reshape(-1)
            ).backward()
            opt.step()
            opt.zero_grad()

        for step in range(1, saved_step + 1):
            train_step(model, optimizer)
            if step == 2:
                _apply_stage_specs(model, stage.specs, config.vlm.module_patterns)
        assert not any(optimizer.state.get(p) for p in model.proj.parameters())
        CheckpointManager(saving_config.checkpoint, model, optimizer).save(
            step=saved_step, extra=checkpoint_extra(saving_config, saved_step, PhaseState())
        )

        saved = Path(config.checkpoint.dir) / f"step_{saved_step}"
        if saved_by == "main":
            monkeypatch.setattr(entry, "resolve_resume_path", lambda _d, _n=None: saved)
        else:
            config.checkpoint.dir = str(tmp_path / "fresh")
            config.checkpoint.load_path = str(saved)
        resumed, resumed_optimizer = _built_with_a_frozen_head(config)
        manager = CheckpointManager(config.checkpoint, resumed, resumed_optimizer)
        assert entry.restore_checkpoint(config, resumed, None, manager) == (saved_step, 0)

        held = {id(p) for group in resumed_optimizer.param_groups for p in group["params"]}
        for p in resumed.proj.parameters():
            assert id(p) in held and p.requires_grad is (saved_step > 2)
            assert not resumed_optimizer.state.get(p)
        pairs = zip(model.named_parameters(), resumed.parameters(), strict=True)
        for (name, param), loaded in pairs:
            assert torch.equal(param, loaded), name
            for key, value in optimizer.state.get(param, {}).items():
                assert torch.equal(resumed_optimizer.state[loaded][key], value), f"{name}.{key}"

        initial = [p.detach().clone() for p in resumed.proj.parameters()]
        for step in range(saved_step + 1, 4):
            train_step(resumed, resumed_optimizer)
            if step == 2:
                _apply_stage_specs(resumed, stage.specs, config.vlm.module_patterns)
        train_step(resumed, resumed_optimizer)
        after = zip(resumed.proj.parameters(), initial, strict=True)
        assert all(not torch.equal(p, i) for p, i in after)


class TestCheckpointTiming:
    """Every save the loop makes logs ``checkpoint/save_sec`` and every drain that finds an
    async save pending logs ``checkpoint/wait_sec``; neither is part of ``step_time``, except
    a freeze stage's flush, which runs inside its step."""

    @staticmethod
    def _session(monkeypatch, config, *, async_saves: bool = True, **overrides):
        """A session whose saves take 7 s and drains 2 s; an async save stays pending."""
        import time

        clock = [0.0]
        monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
        ckpt = FakeCheckpointManager()
        save, wait = ckpt.save, ckpt.wait

        def slow_save(*args: Any, **kwargs: Any) -> None:
            clock[0] += 7.0
            save(*args, **kwargs)
            ckpt.has_pending_save = async_saves

        def slow_wait() -> None:
            clock[0] += 2.0
            wait()

        monkeypatch.setattr(ckpt, "save", slow_save)
        monkeypatch.setattr(ckpt, "wait", slow_wait)
        session = make_session(config, checkpointer=ckpt, **overrides)
        logged: list[tuple[int, dict]] = []
        monkeypatch.setattr(session.tracker, "log_eval", lambda m, s: logged.append((s, dict(m))))
        return session, logged

    @staticmethod
    def _times(logged: list[tuple[int, dict]], key: str) -> list[tuple[int, float]]:
        return [(step, metrics[key]) for step, metrics in logged if key in metrics]

    def test_scheduled_and_final_saves_and_the_final_wait(self, monkeypatch):
        config = make_config(max_steps=3)
        config.checkpoint.interval = 2
        session, logged = self._session(monkeypatch, config)
        run_training_loop(session)
        assert self._times(logged, "checkpoint/save_sec") == [(2, 7.0), (3, 7.0)]
        assert self._times(logged, "checkpoint/wait_sec") == [(3, 2.0)]

    def test_the_startup_save(self, monkeypatch):
        config = make_config(max_steps=1)
        config.checkpoint.interval = 100
        config.checkpoint.dyn_ckpt_window = DynamicCheckpointWindow(start=0, stop=8)
        session, logged = self._session(monkeypatch, config)
        run_training_loop(session)
        assert self._times(logged, "checkpoint/save_sec")[0] == (0, 7.0)

    def test_an_emergency_save(self, monkeypatch):
        config = make_config(max_steps=5)
        config.checkpoint.interval = 100
        session, logged = self._session(
            monkeypatch, config, shutdown_handler=FakeShutdownHandler(after_steps=1)
        )
        run_training_loop(session)
        assert self._times(logged, "checkpoint/save_sec") == [(1, 7.0)]

    def test_an_emergency_checkpoint_already_saved_logs_one_wait(self, monkeypatch):
        """The shutdown drains the step's save; the final wait has nothing left to log."""
        config = make_config(max_steps=5)
        config.checkpoint.interval = 1
        session, logged = self._session(
            monkeypatch, config, shutdown_handler=FakeShutdownHandler(after_steps=1)
        )
        run_training_loop(session)
        assert self._times(logged, "checkpoint/save_sec") == [(1, 7.0)]
        assert self._times(logged, "checkpoint/wait_sec") == [(1, 2.0)]

    def test_an_emergency_checkpoint_saved_synchronously_logs_no_wait(self, monkeypatch):
        """A synchronous save leaves the shutdown's drain nothing to wait for; both drains
        still run."""
        config = make_config(max_steps=5)
        config.checkpoint.interval = 1
        session, logged = self._session(
            monkeypatch,
            config,
            async_saves=False,
            shutdown_handler=FakeShutdownHandler(after_steps=1),
        )
        run_training_loop(session)
        ckpt = session.checkpointer
        assert isinstance(ckpt, FakeCheckpointManager)
        assert self._times(logged, "checkpoint/save_sec") == [(1, 7.0)]
        assert self._times(logged, "checkpoint/wait_sec") == []
        assert ckpt.waits == 2

    def test_a_run_with_nothing_pending_logs_no_final_wait(self, monkeypatch):
        """Synchronous saves leave nothing to drain, so the run's end logs no wait."""
        config = make_config(max_steps=3)
        config.checkpoint.interval = 2
        session, logged = self._session(monkeypatch, config, async_saves=False)
        run_training_loop(session)
        ckpt = session.checkpointer
        assert isinstance(ckpt, FakeCheckpointManager)
        assert self._times(logged, "checkpoint/save_sec") == [(2, 7.0), (3, 7.0)]
        assert self._times(logged, "checkpoint/wait_sec") == []
        assert ckpt.waits == 1

    def test_save_time_is_left_out_of_step_time(self, monkeypatch):
        config = make_config(max_steps=2)
        config.checkpoint.interval = 1
        session, _ = self._session(monkeypatch, config)
        session.tracker.metrics_config.log_interval = 1
        step_times: list[float] = []
        end_step = session.tracker.end_step

        def record(**kwargs: Any):
            metrics = end_step(**kwargs)
            step_times.append(metrics.step_time_sec)
            return metrics

        monkeypatch.setattr(session.tracker, "end_step", record)
        run_training_loop(session)
        assert step_times == [0.0, 0.0]


class TestDrainAFinishedSave:
    """An async save is drained, which moves ``latest`` to it, at the first step boundary
    at which no rank is still writing it, not at the next save (#490). Each save of
    ``TestCheckpointTiming``'s session stays pending, and its write running until the test
    ends it; each drain logs ``checkpoint/wait_sec`` at its step."""

    @staticmethod
    def _writes_end(session, monkeypatch, at_step: int | None) -> None:
        """Start each save's write running, and end the one in flight in the step ``at_step``."""
        ckpt = session.checkpointer
        save, step_fn = ckpt.save, session.step_fn

        def save_and_write(*args: Any, **kwargs: Any) -> None:
            save(*args, **kwargs)
            ckpt.write_ended = False

        def step_and_end(s: TrainingSession, step: int):
            if step + 1 == at_step:
                ckpt.write_ended = True
            return step_fn(s, step)

        monkeypatch.setattr(ckpt, "save", save_and_write)
        session.step_fn = step_and_end

    def test_a_write_that_ended_is_drained_at_that_steps_vote(self, monkeypatch):
        config = make_config(max_steps=3)
        config.checkpoint.interval = 2
        session, logged = TestCheckpointTiming._session(monkeypatch, config)
        session.checkpointer.write_ended = True
        run_training_loop(session)
        assert TestCheckpointTiming._times(logged, "checkpoint/wait_sec") == [(2, 2.0), (3, 2.0)]

    def test_a_write_still_running_is_drained_at_the_first_vote_after_it_ends(self, monkeypatch):
        """Step 2's write ends in step 3; step 4's never does, and the final wait drains it."""
        config = make_config(max_steps=6)
        config.checkpoint.interval = 2
        session, logged = TestCheckpointTiming._session(monkeypatch, config)
        self._writes_end(session, monkeypatch, at_step=3)
        run_training_loop(session)
        ckpt = session.checkpointer
        assert isinstance(ckpt, FakeCheckpointManager)
        assert ckpt.saved_steps == [2, 4, 6]
        assert TestCheckpointTiming._times(logged, "checkpoint/wait_sec") == [(3, 2.0), (6, 2.0)]

    def test_a_shutdown_saves_its_checkpoint_rather_than_draining(self, monkeypatch):
        """A shutdown at step 3 writes the emergency checkpoint, whose save drains step 2's."""
        config = make_config(max_steps=6)
        config.checkpoint.interval = 2
        session, logged = TestCheckpointTiming._session(
            monkeypatch, config, shutdown_handler=FakeShutdownHandler(after_steps=3)
        )
        self._writes_end(session, monkeypatch, at_step=3)
        run_training_loop(session)
        ckpt = session.checkpointer
        assert isinstance(ckpt, FakeCheckpointManager)
        assert ckpt.saved_steps == [2, 3]
        assert TestCheckpointTiming._times(logged, "checkpoint/wait_sec") == [(3, 2.0)]

    def test_the_drain_adds_no_reduction_to_the_step(self, monkeypatch):
        """Both flags ride on the one all-reduce the shutdown vote makes at every step."""
        import kempnerforge.training.loop as loop

        reductions: list[list[bool]] = []
        any_rank_each = loop.any_rank_each

        def counted(flags, group):
            reductions.append(list(flags))
            return any_rank_each(flags, group)

        monkeypatch.setattr(loop, "any_rank_each", counted)
        monkeypatch.setattr(loop, "any_rank", lambda *_a: pytest.fail("a second reduction"))
        config = make_config(max_steps=4)
        config.checkpoint.interval = 2
        session, logged = TestCheckpointTiming._session(monkeypatch, config)
        session.checkpointer.write_ended = True
        run_training_loop(session)
        assert reductions == [[False, False]] * 4
        assert TestCheckpointTiming._times(logged, "checkpoint/wait_sec") == [(2, 2.0), (4, 2.0)]


class TestShutdownVoteTime:
    """Each logged step of a run with a control group logs ``distributed/shutdown_vote_ms``,
    the mean time of the shutdown votes since the last logged step, for #564."""

    KEY = "distributed/shutdown_vote_ms"

    @staticmethod
    def _session(monkeypatch, config, stop_after=None, **overrides):
        """A session on a control group the loop keeps, whose ``k``-th vote takes ``k`` ms.

        The handler's reinstall and check before each vote take 1 s each, which the vote's
        time leaves out; with ``stop_after``, the handler asks to stop at that check.
        Returns the session, what its backend got as ``(step, metrics)`` and the flags of
        each vote.
        """
        import time

        import kempnerforge.training.loop as loop

        clock = [0.0]
        monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
        votes: list[list[bool]] = []

        def timed_vote(flags, group):
            votes.append(list(flags))
            clock[0] += len(votes) / 1000
            return [bool(flag) for flag in flags]

        class SlowHandler(FakeShutdownHandler):
            def reinstall(self):
                clock[0] += 1.0
                super().reinstall()

            def should_shutdown(self):
                clock[0] += 1.0
                return super().should_shutdown()

        monkeypatch.setattr(loop, "any_rank_each", timed_vote)
        session = make_session(
            config, control_group=object(), shutdown_handler=SlowHandler(stop_after), **overrides
        )
        logged: list[tuple[int, dict]] = []

        class Recorder:
            def log(self, metrics, step):
                logged.append((step, dict(metrics)))

        session.tracker._backends.append(Recorder())
        return session, logged, votes

    @classmethod
    def _vote_times(cls, logged: list[tuple[int, dict]]) -> list[tuple[int, float]]:
        return [(step, metrics[cls.KEY]) for step, metrics in logged if cls.KEY in metrics]

    def test_each_logged_step_logs_the_mean_of_its_votes(self, monkeypatch):
        """Steps 1, 3 and 6 log 1, (2 + 3) / 2 and (4 + 5 + 6) / 3 ms; step 7's vote is
        never logged, and no step that logs nothing logs the key."""
        config = make_config(max_steps=7)
        config.metrics.log_interval = 3
        session, logged, votes = self._session(monkeypatch, config)
        run_training_loop(session)
        assert len(votes) == 7
        assert [step for step, metrics in logged if "train/loss" in metrics] == [1, 3, 6]
        times = self._vote_times(logged)
        assert times == [(1, pytest.approx(1.0)), (3, pytest.approx(2.5)), (6, pytest.approx(5.0))]
        assert all(isinstance(ms, float) and ms >= 0 for _, ms in times)

    def test_a_skipped_steps_vote_counts_toward_the_next_logged_mean(self, monkeypatch):
        """Step 2 is skipped for a NaN loss and logs nothing; step 3 logs (2 + 3) / 2 ms."""
        config = make_config(max_steps=3)
        config.metrics.log_interval = 1
        session, logged, votes = self._session(monkeypatch, config, step_fn=_nan_on({1}))
        run_training_loop(session)
        assert len(votes) == 3
        assert [step for step, metrics in logged if "train/loss" in metrics] == [1, 3]
        assert self._vote_times(logged) == [(1, pytest.approx(1.0)), (3, pytest.approx(2.5))]

    def test_a_new_loop_starts_its_own_interval(self, monkeypatch):
        """The first loop's unlogged step-2 vote is not in the second loop's first mean."""
        config = make_config(max_steps=2)
        session, logged, votes = self._session(monkeypatch, config)
        run_training_loop(session)
        run_training_loop(session)
        assert len(votes) == 4
        assert self._vote_times(logged) == [(1, pytest.approx(1.0)), (1, pytest.approx(3.0))]

    def test_a_stop_at_a_logged_step_logs_its_vote(self, monkeypatch):
        """A shutdown asked at step 3, a logged step, logs (2 + 3) / 2 ms there."""
        config = make_config(max_steps=7)
        config.metrics.log_interval = 3
        session, logged, votes = self._session(monkeypatch, config, stop_after=3)
        run_training_loop(session)
        assert len(votes) == 3
        assert self._vote_times(logged) == [(1, pytest.approx(1.0)), (3, pytest.approx(2.5))]

    def test_a_run_without_a_control_group_logs_no_vote_time(self, monkeypatch):
        """One process has no process group, so its vote reduces nothing and is not logged."""
        config = make_config(max_steps=3)
        config.metrics.log_interval = 1
        session = make_session(config)
        logged: list[tuple[int, dict]] = []
        monkeypatch.setattr(session.tracker, "log_eval", lambda m, s: logged.append((s, dict(m))))
        run_training_loop(session)
        assert session.control_group is None
        assert self._vote_times(logged) == []


class TestFreezeStageFence:
    """The stage hook must drain an in-flight save before flipping requires_grad.

    Uses the real vlm_step, because _apply_freeze_stages only runs for VLM
    configs and the loop's VLM metrics require a step body that reports a
    text-token count.
    """

    def _vlm_session(self, monkeypatch, start_step, order):
        import kempnerforge.training.loop as loop
        from kempnerforge.config.vlm import FreezeSpec, FreezeStage

        monkeypatch.setattr(
            loop, "apply_freeze_specs", lambda m, s, p: order.append("freeze") or ["p"]
        )
        config = _vlm_config(
            freeze_schedule=(FreezeStage(start_step=start_step, specs=(FreezeSpec("adapter"),)),)
        )
        config.train.max_steps = 3
        config.train.batch_size, config.train.seq_len = 2, 4
        config.checkpoint.interval = 1000
        batch = {
            "pixel_values": torch.zeros(2, 3, 4, 4),
            "input_ids": torch.zeros(2, 4, dtype=torch.long),
            "labels": torch.zeros(2, 4, dtype=torch.long),
        }
        session = make_session(config, model=TinyVlmModel(), data=DataPipeline(dataloader=[batch]))
        session.step_fn = vlm_step
        session.checkpointer.flush_pending_save = lambda: order.append("flush")  # type: ignore
        return session

    def test_stage_drains_the_async_save_before_flipping_requires_grad(self, monkeypatch):
        order: list = []
        run_training_loop(self._vlm_session(monkeypatch, start_step=2, order=order))
        assert order == ["flush", "freeze"]

    def test_stage_logs_its_flush_as_checkpoint_wait_time(self, monkeypatch):
        """A save still in flight at the stage is drained before the flip, and the drain is
        logged as the step's wait."""
        import time

        clock = [0.0]
        monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
        order: list = []
        session = self._vlm_session(monkeypatch, start_step=2, order=order)
        ckpt = session.checkpointer
        ckpt.has_pending_save = True  # type: ignore

        def flush() -> None:
            clock[0] += 2.0
            order.append("flush")
            ckpt.has_pending_save = False  # type: ignore

        ckpt.flush_pending_save = flush  # type: ignore
        logged: list = []
        monkeypatch.setattr(session.tracker, "log_eval", lambda m, s: logged.append((s, dict(m))))
        run_training_loop(session)
        waits = [(s, m["checkpoint/wait_sec"]) for s, m in logged if "checkpoint/wait_sec" in m]
        assert waits == [(2, 2.0)]
        assert order == ["flush", "freeze"]

    def test_stage_with_no_save_in_flight_logs_no_wait(self, monkeypatch):
        """The flush still runs on every rank; with nothing pending it has no wait to log."""
        order: list = []
        session = self._vlm_session(monkeypatch, start_step=2, order=order)
        logged: list = []
        monkeypatch.setattr(session.tracker, "log_eval", lambda m, s: logged.append((s, dict(m))))
        run_training_loop(session)
        assert order == ["flush", "freeze"]
        assert not [step for step, metrics in logged if "checkpoint/wait_sec" in metrics]

    def test_no_stage_at_this_step_does_not_flush(self, monkeypatch):
        order: list = []
        run_training_loop(self._vlm_session(monkeypatch, start_step=99, order=order))
        assert order == []

    def test_stage_due_on_the_last_finite_step_fires_on_it(self, monkeypatch):
        """Step 2 is the last step, so the stage applies only if it runs after the step counts."""
        order: list = []
        session = self._vlm_session(monkeypatch, start_step=2, order=order)
        session.config.train.max_steps = 2
        run_training_loop(session)
        assert order == ["flush", "freeze"]

    def test_stage_reached_by_a_nan_skipped_step_fires_on_it(self, monkeypatch):
        """Step 2 is reached by a NaN step and is the last one, so only that step can apply it."""
        order: list = []
        session = self._vlm_session(monkeypatch, start_step=2, order=order)
        session.config.train.max_steps = 2
        session.step_fn = _nan_on({1}, vlm_step)
        run_training_loop(session)
        assert order == ["flush", "freeze"]

    def test_emergency_checkpoint_on_that_step_is_written_after_the_flip(self, monkeypatch):
        """Its saved freeze metadata then describes the model it was written from."""
        from kempnerforge.training.freeze import freeze_meta_at_step

        order: list = []
        session = self._vlm_session(monkeypatch, start_step=2, order=order)
        session.step_fn = _nan_on({1}, vlm_step)
        session.shutdown_handler = FakeShutdownHandler(after_steps=2)
        saved: list = []

        def save(step: int, **kwargs: Any) -> None:
            order.append("save")
            saved.append((step, kwargs["extra"]))

        monkeypatch.setattr(session.checkpointer, "save", save)
        run_training_loop(session)
        assert order == ["flush", "freeze", "save"]
        freeze = freeze_meta_at_step(2, session.config.vlm)
        extra = {"plugins": [], "documents_seen": 2, "vlm_freeze": freeze, "consecutive_nans": 1}
        assert saved == [(2, extra)]


class TestBatchStreamGuard:
    def test_next_batch_without_a_loader_names_the_contract(self):
        with pytest.raises(RuntimeError, match="check has_data first"):
            BatchStream(DataPipeline()).next_batch()


class TestPipelineSyntheticBatches:
    def test_pp_falls_back_to_random_tokens_without_a_dataloader(self, monkeypatch):
        import kempnerforge.training.loop as loop
        from kempnerforge.training.runtime import PipelineBundle

        monkeypatch.setattr(loop, "pp_group", lambda _r: "G")
        monkeypatch.setattr(loop.dist, "broadcast", lambda *a, **k: None)
        monkeypatch.setattr(loop.dist, "all_reduce", lambda *a, **k: None)
        sched = FakeSchedule()
        config = make_config()
        config.distributed.pp = 2
        session = make_session(
            config,
            data=DataPipeline(),
            pipeline=PipelineBundle(rank=0, size=2, schedule=sched),
        )
        session.step_fn(session, 0)
        fed = sched.calls[0]["args"][0]
        assert fed.shape == (
            config.train.batch_size * config.train.grad_accum_steps,
            config.train.seq_len,
        )
        assert fed.max().item() < config.model.vocab_size


class TinyVlmMoEModel(TinyVlmModel):
    def set_moe_step(self, step, max_steps) -> None:
        pass

    def get_moe_aux_loss(self):
        return torch.tensor(0.5)

    def get_moe_router_z_loss(self):
        return torch.tensor(0.25)

    def get_expert_counts(self):
        return {}


class TestVlmMoEStep:
    def test_vlm_step_adds_the_moe_terms(self):
        batch = {
            "pixel_values": torch.zeros(2, 3, 4, 4),
            "input_ids": torch.zeros(2, 4, dtype=torch.long),
            "labels": torch.zeros(2, 4, dtype=torch.long),
        }
        model = TinyVlmMoEModel()

        def _loss(aux_weight, z_weight):
            config = _moe_config(z_weight=z_weight, aux_weight=aux_weight)
            config.train.batch_size, config.train.seq_len = 2, 4
            s = make_session(config, model=model, data=DataPipeline(dataloader=[batch]))
            s.step_fn = vlm_step
            return s.step_fn(s, 0).loss

        base = _loss(0.0, 0.0)
        loss = _loss(2.0, 4.0)
        assert loss == pytest.approx(base + 2.0, abs=1e-4)


class TestMixtureHfSource:
    def test_hf_source_in_a_mixture_is_built_and_weighted(self, monkeypatch):
        import kempnerforge.training.data_pipeline as dp
        from kempnerforge.config.data import DatasetSource

        seen: dict = {}
        _stub_loaders(monkeypatch, seen)
        monkeypatch.setattr(dp, "HuggingFaceDataset", lambda **k: FakeDataset(**k))

        monkeypatch.setattr(dp, "MixtureDataset", lambda subs, names: FakeMixtureDataset(names))

        config = make_config(seq_len=16)
        config.data = DataConfig(
            datasets=[
                DatasetSource(name="hf", hf_name="wikitext", weight=3.0),
            ],
            tokenizer_path="tok",
            num_workers=0,
        )
        data = dp.build_data_pipeline(config, _runtime())
        assert data.mixture_weights == {"hf": 3.0}
        assert seen["mixture_sampler"]["kwargs"]["weights"] == [3.0]

    def test_hf_source_without_a_tokenizer_is_rejected(self):
        import kempnerforge.training.data_pipeline as dp
        from kempnerforge.config.data import DatasetSource

        config = make_config(seq_len=16)
        config.data = DataConfig(
            datasets=[DatasetSource(name="hf", hf_name="wikitext")], num_workers=0
        )
        with pytest.raises(ValueError, match="tokenizer_path required for HF dataset"):
            dp.build_data_pipeline(config, _runtime())


class TestEosFromTokenizer:
    def test_eos_is_read_off_the_tokenizer(self, monkeypatch, mmap_data_dir):
        import sys
        import types

        from kempnerforge.training.data_pipeline import _resolve_eos_token_id

        fake = types.ModuleType("transformers")

        class AutoTokenizer:
            @staticmethod
            def from_pretrained(path):
                return types.SimpleNamespace(eos_token_id=99)

        fake.AutoTokenizer = AutoTokenizer  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "transformers", fake)

        config = make_config()
        config.data = DataConfig(
            dataset_path=mmap_data_dir, pack_sequences=True, tokenizer_path="tok"
        )
        assert _resolve_eos_token_id(config) == 99


class TestPpBuildFlags:
    def test_fp8_and_compile_are_applied_on_the_pp_path(self, monkeypatch):
        """The stage is compiled in place, so the build returns the stage itself."""
        stage, calls = FakeStageModule(), {}
        entry = _stub_pp(monkeypatch, stage, calls)
        compiled: list = []

        def fake_compile(target):
            """Like ``torch.compile``: a module comes back wrapped, a function as a new one."""
            compiled.append(target)
            if isinstance(target, nn.Module):
                return nn.Sequential(target)
            return lambda *args, **kwargs: target(*args, **kwargs)

        monkeypatch.setattr(torch, "compile", fake_compile)

        config = make_config()
        config.distributed.pp = 2
        config.train.compute_precision = "fp8"
        config.train.compile_model = True

        model, _ = entry.build_model(config, _pp_runtime(), "LOSS")
        assert calls.get("apply_float8") is True
        assert model is stage
        assert [getattr(fn, "__self__", None) for fn in compiled] == [stage]
