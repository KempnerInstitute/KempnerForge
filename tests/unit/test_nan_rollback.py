"""Automatic rollback on ``rollback_recommended``, which ``train.nan_max_rollbacks`` turns on.

A rollback goes back to an earlier checkpoint through ``CheckpointManager.rewind`` and the
load an auto-resume makes, so with ``train.nan_rollback_lr_factor = 1`` the steps after the
checkpoint run again bit for bit as in a run that never saw the NaNs: the model, the AdamW
moments, the schedule, the data position of a ``StatefulDataLoader`` and the RNG dropout
draws from all come back. A cut multiplies every later rate by the factor, once per
rollback, and the cut and the rollback count carry over a resume. A checkpoint that a
shutdown saved inside a run of NaN steps is never the one a rollback goes back to. The
rollbacks are bounded, and the loop stops as before when none is left, when no checkpoint
is there to go back to, or when the checkpoint's weights are not finite. Without
``nan_max_rollbacks`` the NaN stop is the one it always was.

The cases run ``run_training`` in one process with the real checkpoint manager;
``tests/unit/test_shutdown_agreement.py`` runs rollbacks over gloo ranks.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
from collections.abc import Iterable
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.state_dict import get_model_state_dict

import kempnerforge.training.entry as entry
import kempnerforge.training.loop as loop
from kempnerforge.checkpoint.manager import ROLLED_BACK_DIR, CheckpointManager
from kempnerforge.config.checkpoint import (
    AsyncCheckpointMode,
    CheckpointConfig,
    DynamicCheckpointWindow,
)
from kempnerforge.config.data import DataConfig, TrainingPhase
from kempnerforge.config.vlm import DEFAULT_MODULE_PATTERNS, FreezeSpec
from kempnerforge.data.dataloader import StatefulDataLoader
from kempnerforge.data.sampler import DistributedSampler
from kempnerforge.distributed.setup import reseed_for_resumed_step
from kempnerforge.metrics.tracker import MetricsTracker
from kempnerforge.resilience.elastic import resolve_resume_path
from kempnerforge.training.data_pipeline import DataPipeline
from kempnerforge.training.freeze import apply_freeze_specs
from kempnerforge.training.hooks import HookRunner, NaNStepContext, StepContext, TrainingHook
from kempnerforge.training.loop import StepResult, TrainingSession, text_step
from tests.gloo_ranks import gloo_group, spawn
from tests.unit.test_train_entry import (
    VOCAB,
    FakeMixtureDataset,
    FakeMixtureSampler,
    FakeShutdownHandler,
    TinyVlmModel,
    _bad_update_on,
    _stub_entry,
    _vlm_config,
    make_config,
)

DIM = 8
SAMPLES = 64
RATE = 0.05


class DropoutModel(nn.Module):
    """A text model whose forward draws from the CPU RNG, through dropout."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, DIM)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(DIM, VOCAB)

    def forward(self, input_ids: torch.Tensor, doc_ids: Any = None) -> torch.Tensor:
        return self.out(self.drop(self.embed(input_ids)))


class Tokens(torch.utils.data.Dataset):
    """``SAMPLES`` short sequences; ``read`` lists the index of every sample fetched."""

    def __init__(self) -> None:
        self.read: list[int] = []

    def __len__(self) -> int:
        return SAMPLES

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        self.read.append(index)
        ids = (torch.arange(5) * 3 + index) % VOCAB
        return {"input_ids": ids[:-1], "labels": ids[1:]}


@dataclass
class _Row:
    """What ``on_step_end`` saw: the step, its loss and rate, and the weights after it."""

    step: int
    loss: float
    lr: float
    weights: torch.Tensor


class _Recorder(TrainingHook):
    def __init__(self) -> None:
        self.rows: list[_Row] = []
        self.end: tuple[int, int] | None = None

    def on_step_end(self, ctx: StepContext) -> None:
        flat = torch.cat([p.detach().flatten() for p in ctx.model.parameters()])
        self.rows.append(_Row(ctx.step, ctx.loss, ctx.lr, flat.clone()))

    def on_train_end(self, step: int, tokens_seen: int) -> None:
        self.end = (step, tokens_seen)


class _WriteEndsOnWait(Future[None]):
    """An async save's write whose files are already on disk, but that reports itself still
    running until a ``wait()`` takes its result."""

    def result(self, timeout: float | None = None) -> None:
        if not self.done():
            self.set_result(None)
        return super().result(timeout)


@dataclass
class _Run:
    """What a ``_train`` run left: each step's last ``on_step_end`` row, every row in order,
    the samples each step body fetched, the step and tokens it ended at, and its log."""

    rows: list[_Row]
    batches: list[tuple[int, list[int]]]
    end: tuple[int, int] | None
    log: list[logging.LogRecord] = field(default_factory=list)

    @property
    def last(self) -> dict[int, _Row]:
        return {row.step: row for row in self.rows}

    @property
    def steps(self) -> list[int]:
        return [row.step for row in self.rows]

    def events(self) -> list[dict]:
        prefix = "Recovery event: "
        return [
            json.loads(r.getMessage()[len(prefix) :])
            for r in self.log
            if r.getMessage().startswith(prefix)
        ]

    def errors(self) -> list[str]:
        return [r.getMessage() for r in self.log if r.levelno == logging.ERROR]


def _train(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    root: Path,
    *,
    nan_visits: dict[int, int] | None = None,
    body: Any = text_step,
    hooks: Iterable[TrainingHook] = (),
    data: DataPipeline | None = None,
    shutdown_after: int | None = None,
    max_steps: int = 8,
    interval: int = 2,
    keep_last_n: int = 3,
    async_mode: AsyncCheckpointMode = AsyncCheckpointMode.disabled,
    dyn_ckpt_window: DynamicCheckpointWindow | None = None,
    scheduler: Any = None,
    phases: Iterable[TrainingPhase] = (),
    ignore_rank_state_mismatch: bool = False,
    **train: Any,
) -> _Run:
    """``run_training`` of a seeded ``DropoutModel`` under AdamW on a decaying schedule, or on
    the one ``scheduler`` builds, given as ``build_scheduler`` is called.

    The real checkpoint manager saves in ``root`` every ``interval`` steps, in ``async_mode``,
    and at the milestones of ``dyn_ckpt_window``. The data comes from a shuffled
    ``StatefulDataLoader`` over ``Tokens``, unless ``data`` is given. The iteration that starts
    at step ``s`` reports a NaN loss on its first ``nan_visits[s]`` visits, two NaN steps in a
    row stop or roll back, and ``train`` sets the rest of ``[train]``.
    """
    train.setdefault("nan_max_consecutive", 2)
    config = make_config(max_steps=max_steps, **train)
    config.checkpoint = CheckpointConfig(
        dir=str(root),
        interval=interval,
        keep_last_n=keep_last_n,
        async_mode=async_mode,
        dyn_ckpt_window=dyn_ckpt_window,
        ignore_rank_state_mismatch=ignore_rank_state_mismatch,
    )
    if phases:
        config.data = DataConfig(phases=list(phases))
    torch.manual_seed(0)
    model = DropoutModel()
    _stub_entry(monkeypatch, model, real_checkpoints=True)
    monkeypatch.setattr(
        entry, "build_optimizer", lambda m, _c, **_k: torch.optim.AdamW(m.parameters(), lr=RATE)
    )
    monkeypatch.setattr(
        entry,
        "build_scheduler",
        scheduler
        or (lambda o, _c, max_steps: torch.optim.lr_scheduler.LambdaLR(o, lambda s: 1.0 / (1 + s))),
    )
    monkeypatch.setattr(entry, "ShutdownHandler", lambda **_kw: FakeShutdownHandler(shutdown_after))
    dataset = Tokens()
    loader = StatefulDataLoader(
        dataset,
        batch_size=2,
        sampler=DistributedSampler(dataset, num_replicas=1, rank=0, shuffle=True, seed=0),
        config=DataConfig(num_workers=0),
    )
    pipeline = data if data is not None else DataPipeline(dataloader=loader)
    visits: dict[int, int] = {}
    batches: list[tuple[int, list[int]]] = []

    def step_fn(session: TrainingSession, step: int) -> StepResult:
        visits[step] = visits.get(step, 0) + 1
        start = len(dataset.read)
        result = body(session, step)
        batches.append((step, dataset.read[start:]))
        if visits[step] <= (nan_visits or {}).get(step, 0):
            result = dataclasses.replace(result, loss=float("nan"))
        return result

    recorder = _Recorder()
    monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="kempnerforge"):
        entry.run_training(
            config,
            step_fn=step_fn,
            hooks=HookRunner([recorder, *hooks]),
            data_fn=lambda *_a, **_k: pipeline,
        )
    return _Run(recorder.rows, batches, recorder.end, list(caplog.records))


def _saved(root: Path, step: int, key: str) -> Any:
    """``key`` of the train state saved at ``step`` in ``root``, None when absent."""
    state = torch.load(root / f"step_{step}" / "train_state.pt", weights_only=False)
    return state.get(key)


class TestRollbacksOffByDefault:
    def test_without_rollbacks_the_nan_stop_is_the_one_before_them(
        self, tmp_path, monkeypatch, caplog
    ):
        """The default stops at the second NaN step with the manual-rollback error, takes no
        vote, rewinds and loads nothing, and leaves the checkpoints and ``latest`` alone."""
        votes: list[bool] = []
        real_any_rank = loop.any_rank

        def counted(flag, group):
            votes.append(flag)
            return real_any_rank(flag, group)

        def refuse(*_a, **_k):
            raise AssertionError("a run without nan_max_rollbacks rewinds or loads nothing")

        monkeypatch.setattr(loop, "any_rank", counted)
        monkeypatch.setattr(CheckpointManager, "rewind", refuse, raising=False)
        monkeypatch.setattr(CheckpointManager, "load", refuse)
        run = _train(monkeypatch, caplog, tmp_path, nan_visits={5: 1, 6: 1})
        assert run.steps == [1, 2, 3, 4, 5]
        assert run.end == (6, 5 * 2 * 4)
        assert votes == []
        assert run.events() == []
        assert len(run.errors()) == 1
        assert "Too many consecutive NaNs at step 6" in run.errors()[0]
        assert "Nothing rolls back on its own" in run.errors()[0]
        assert _entries(tmp_path) == [
            ".owner",
            "latest",
            "step_2",
            "step_4",
        ]
        assert (tmp_path / "latest").resolve().name == "step_4"


class TestRollBack:
    def test_without_a_cut_the_steps_after_the_checkpoint_rerun_bit_for_bit(
        self, tmp_path, monkeypatch, caplog
    ):
        """Steps 6 and 7 are skipped, so the run rolls back to step 4 and runs steps 5 to 8
        again: each step's loss, rate and weights, and the samples its body fetched, are those
        of a run that never saw the NaNs."""
        plain = _train(monkeypatch, caplog, tmp_path / "plain")
        rolled = _train(
            monkeypatch,
            caplog,
            tmp_path / "rolled",
            nan_visits={5: 1, 6: 1},
            nan_max_rollbacks=1,
            nan_rollback_lr_factor=1.0,
        )
        assert rolled.steps == [1, 2, 3, 4, 5, 5, 6, 7, 8]
        assert rolled.end == plain.end == (8, 8 * 2 * 4)
        for step in range(1, 9):
            want, got = plain.last[step], rolled.last[step]
            assert (got.loss, got.lr) == (want.loss, want.lr), f"step {step}"
            assert torch.equal(got.weights, want.weights), f"step {step}"
        reran = [batch for step, batch in rolled.batches[7:]]
        assert reran == [batch for step, batch in plain.batches[4:]]
        assert [event["to_step"] for event in rolled.events()] == [4]

    def test_the_cut_lowers_every_later_rate_on_the_schedule(self, tmp_path, monkeypatch, caplog):
        """With a factor of 0.5 each rate after the rollback is half the uninterrupted run's
        on the same decaying schedule, and the next checkpoints save the halved base rate."""
        plain = _train(monkeypatch, caplog, tmp_path / "plain")
        cut = _train(
            monkeypatch,
            caplog,
            tmp_path / "cut",
            nan_visits={5: 1, 6: 1},
            nan_max_rollbacks=1,
        )
        assert cut.steps == [1, 2, 3, 4, 5, 5, 6, 7, 8]
        rerun = cut.rows[5:]
        assert [row.lr for row in rerun] == pytest.approx(
            [plain.last[row.step].lr / 2 for row in rerun]
        )
        assert _saved(tmp_path / "cut", 8, "scheduler")["base_lrs"] == pytest.approx([RATE / 2])
        assert _saved(tmp_path / "cut", 8, "nan_rollbacks") == 1
        assert _saved(tmp_path / "plain", 8, "nan_rollbacks") is None

    @pytest.mark.parametrize(
        ("nan_visits", "targets"),
        [({5: 2, 6: 2}, [4, 4]), ({5: 1, 6: 1, 9: 1, 10: 1}, [4, 8])],
        ids=["the-same-checkpoint", "a-checkpoint-saved-after-the-first"],
    )
    def test_after_two_rollbacks_every_rate_is_the_factor_squared_times_the_first_schedule(
        self, tmp_path, monkeypatch, caplog, nan_visits, targets
    ):
        """The second rollback returns to step 4, saved before the first, or to step 8, saved
        after it with the halved rate; either way it runs at a quarter of the first schedule."""
        plain = _train(monkeypatch, caplog, tmp_path / "plain", max_steps=12)
        twice = _train(
            monkeypatch,
            caplog,
            tmp_path / "twice",
            nan_visits=nan_visits,
            max_steps=12,
            nan_max_rollbacks=2,
        )
        events = twice.events()
        assert [event["to_step"] for event in events] == targets
        assert [event["lr_factor"] for event in events] == [0.5, 0.5 if targets[1] == 8 else 0.25]
        assert twice.end == (12, 12 * 2 * 4)
        last = twice.rows[-(12 - targets[1]) :]
        assert [row.step for row in last] == list(range(targets[1] + 1, 13))
        assert [row.lr for row in last] == pytest.approx([plain.last[r.step].lr / 4 for r in last])

    def test_the_rollbacks_are_bounded_and_the_trip_after_the_last_stops_the_run(
        self, tmp_path, monkeypatch, caplog
    ):
        """Steps 6 and 7 are NaN on every visit: the run rolls back twice, each time to step 4,
        and the third trip stops it at step 6 with no checkpoint, as the stop always did."""
        run = _train(
            monkeypatch,
            caplog,
            tmp_path,
            nan_visits={5: 99, 6: 99},
            nan_max_rollbacks=2,
        )
        assert [(e["rollback"], e["to_step"]) for e in run.events()] == [(1, 4), (2, 4)]
        assert run.steps == [1, 2, 3, 4, 5, 5, 5]
        assert run.end == (6, 5 * 2 * 4)
        assert len(run.errors()) == 1
        assert "Too many consecutive NaNs at step 6 after 2 rollbacks" in run.errors()[0]
        assert "train.nan_max_rollbacks = 2" in run.errors()[0]
        assert (tmp_path / "latest").resolve().name == "step_4"

    def test_a_deeper_rollback_moves_the_newer_checkpoints_aside(
        self, tmp_path, monkeypatch, caplog
    ):
        """With a depth of 2 the trip at step 8 goes back to step 4, the second newest of steps
        2, 4 and 6. ``latest`` names it, step 6 moves to ``rolled_back/1/``, where retention
        never removes it, and the rerun saves steps 6, 8 and 10 afresh, bit for bit as the
        uninterrupted run's last weights. One line of JSON records the rollback."""
        root = tmp_path / "rolled"
        plain = _train(monkeypatch, caplog, tmp_path / "plain", max_steps=10)
        run = _train(
            monkeypatch,
            caplog,
            root,
            nan_visits={7: 1, 8: 1},
            max_steps=10,
            nan_max_rollbacks=1,
            nan_rollback_depth=2,
            nan_rollback_lr_factor=1.0,
        )
        aside = root / ROLLED_BACK_DIR / "1" / "step_6"
        assert run.events() == [
            {
                "event": "nan_rollback",
                "step": 8,
                "consecutive_nans": 2,
                "rollback": 1,
                "max_rollbacks": 1,
                "to_step": 4,
                "checkpoint": str(root / "step_4"),
                "lr_factor": 1.0,
                "lr": [pytest.approx(RATE / 5)],
                "moved": [str(aside)],
            }
        ]
        assert (aside / ".metadata").is_file()
        assert _entries(root) == [
            ".owner",
            "latest",
            ROLLED_BACK_DIR,
            "step_10",
            "step_6",
            "step_8",
        ]
        assert resolve_resume_path(str(root)) == (root / "step_10").resolve()
        assert torch.equal(run.rows[-1].weights, plain.rows[-1].weights)

    def test_the_cut_and_the_count_carry_over_a_resume(self, tmp_path, monkeypatch, caplog):
        """A run that rolled back and stopped at step 6, its checkpoint saved after the cut,
        resumes at the rates of the run that went on, and with its one rollback spent it stops
        at the next trip instead of rolling back again."""
        whole = _train(
            monkeypatch,
            caplog,
            tmp_path / "whole",
            nan_visits={5: 1, 6: 1},
            max_steps=10,
            nan_max_rollbacks=1,
        )
        split = tmp_path / "split"
        stopped = _train(
            monkeypatch,
            caplog,
            split,
            nan_visits={5: 1, 6: 1},
            shutdown_after=8,
            max_steps=10,
            nan_max_rollbacks=1,
        )
        assert stopped.end == (6, 6 * 2 * 4)
        assert _saved(split, 6, "nan_rollbacks") == 1
        resumed = _train(monkeypatch, caplog, split, max_steps=10, nan_max_rollbacks=1)
        assert resumed.steps == [7, 8, 9, 10]
        assert [row.lr for row in resumed.rows] == pytest.approx(
            [whole.last[step].lr for step in (7, 8, 9, 10)]
        )
        again = _train(
            monkeypatch, caplog, split, nan_visits={10: 1, 11: 1}, max_steps=14, nan_max_rollbacks=1
        )
        assert again.events() == []
        assert "after 1 rollbacks" in again.errors()[0]

    def test_with_no_checkpoint_to_roll_back_to_the_run_stops(self, tmp_path, monkeypatch, caplog):
        run = _train(
            monkeypatch,
            caplog,
            tmp_path,
            nan_visits={1: 1, 2: 1},
            interval=100,
            nan_max_rollbacks=1,
        )
        assert run.end == (2, 1 * 2 * 4)
        assert run.events() == []
        assert "holds no complete checkpoint at or before it" in run.errors()[0]
        assert not (tmp_path / "latest").exists()

    def test_a_checkpoint_saved_inside_a_nan_streak_is_never_the_target(
        self, tmp_path, monkeypatch, caplog
    ):
        """A shutdown at skipped step 6 saves it with a NaN count of 1 and the weights of step
        5. The requeued run trips at once and rolls back past it to step 4, which moves it
        aside, then saves step 6 afresh and goes on to step 10."""
        stopped = _train(
            monkeypatch,
            caplog,
            tmp_path,
            nan_visits={5: 1},
            shutdown_after=6,
            max_steps=10,
            nan_max_rollbacks=1,
        )
        assert stopped.end == (6, 5 * 2 * 4)
        assert _saved(tmp_path, 6, "consecutive_nans") == 1
        resumed = _train(
            monkeypatch, caplog, tmp_path, nan_visits={6: 1}, max_steps=10, nan_max_rollbacks=1
        )
        aside = tmp_path / ROLLED_BACK_DIR / "1"
        events = [(e["to_step"], e["moved"]) for e in resumed.events()]
        assert events == [(4, [str(aside / "step_6")])]
        assert _saved(aside, 6, "consecutive_nans") == 1
        assert _saved(tmp_path, 6, "consecutive_nans") is None
        assert resumed.errors() == []
        assert resumed.end == (10, 10 * 2 * 4)

    def test_a_checkpoint_with_non_finite_weights_stops_the_run(
        self, tmp_path, monkeypatch, caplog
    ):
        """The update of step 4 writes NaN weights, which its scheduled save keeps; the NaN
        steps after it roll back to that checkpoint, which the run then stops on."""
        run = _train(
            monkeypatch,
            caplog,
            tmp_path,
            body=_bad_update_on(3),
            nan_max_rollbacks=2,
        )
        assert [event["to_step"] for event in run.events()] == [4]
        assert run.end == (5, 4 * 2 * 4)
        assert len(run.errors()) == 1
        assert "its parameters are not finite" in run.errors()[0]

    def test_a_rollback_to_before_a_data_phase_restores_the_phase_before_it(
        self, tmp_path, monkeypatch, caplog
    ):
        """A phase at step 5 halves the rate; the rollback to step 4 brings back the rate of
        no phase and the mixture's first weights, and the phase starts again at step 5, so
        every rate is the uninterrupted run's."""
        phase = TrainingPhase(start_step=5, dataset_weights={"a": 0.0, "b": 1.0}, lr_scale=0.5)
        samplers = [FakeMixtureSampler(), FakeMixtureSampler()]
        runs = [
            _train(
                monkeypatch,
                caplog,
                tmp_path / name,
                nan_visits=nans,
                phases=[phase],
                data=DataPipeline(
                    mixture_dataset=FakeMixtureDataset(["a", "b"]),  # type: ignore[arg-type]
                    mixture_sampler=sampler,  # type: ignore[arg-type]
                    mixture_weights={"a": 0.25, "b": 0.75},
                ),
                nan_max_rollbacks=1,
                nan_rollback_lr_factor=1.0,
            )
            for name, nans, sampler in zip(
                ("plain", "rolled"), ({}, {5: 1, 6: 1}), samplers, strict=True
            )
        ]
        plain, rolled = runs
        assert [event["to_step"] for event in rolled.events()] == [4]
        assert [r.lr for r in rolled.rows] == [plain.last[r.step].lr for r in rolled.rows]
        assert samplers[0].calls == [([0.0, 1.0], 1.0)]
        assert samplers[1].calls == [([0.0, 1.0], 1.0), ([0.25, 0.75], 1.0), ([0.0, 1.0], 1.0)]

    def test_an_emergency_checkpoint_after_a_rollback_saves_the_count(
        self, tmp_path, monkeypatch, caplog
    ):
        """The shutdown lands on step 5, which no scheduled save keeps, so its emergency
        checkpoint saves the rollback count and the cut base rate itself."""
        run = _train(
            monkeypatch,
            caplog,
            tmp_path,
            nan_visits={5: 1, 6: 1},
            shutdown_after=7,
            max_steps=10,
            nan_max_rollbacks=1,
        )
        assert run.end == (5, 5 * 2 * 4)
        assert _saved(tmp_path, 5, "nan_rollbacks") == 1
        assert _saved(tmp_path, 5, "scheduler")["base_lrs"] == pytest.approx([RATE / 2])

    def test_the_cut_sets_initial_lr_to_the_cut_base_rate(self, tmp_path, monkeypatch, caplog):
        """Each group's ``initial_lr`` follows the cut, as a resume sets it."""
        seen: list[float] = []

        class InitialRate(TrainingHook):
            def on_step_end(self, ctx: StepContext) -> None:
                seen.append(ctx.optimizer.param_groups[0]["initial_lr"])

        _train(
            monkeypatch,
            caplog,
            tmp_path,
            nan_visits={5: 1, 6: 1},
            hooks=[InitialRate()],
            nan_max_rollbacks=1,
        )
        assert seen == pytest.approx([RATE] * 5 + [RATE / 2] * 4)

    def test_a_rollback_restarts_the_nan_count_at_its_checkpoints(
        self, tmp_path, monkeypatch, caplog
    ):
        """The first step after the rollback is NaN again; it starts a new run of NaN steps,
        since the checkpoint saved no count, so the run goes on to step 8."""
        run = _train(monkeypatch, caplog, tmp_path, nan_visits={4: 2, 5: 1}, nan_max_rollbacks=1)
        assert [event["to_step"] for event in run.events()] == [4]
        assert run.errors() == []
        assert run.end == (8, 7 * 2 * 4)

    def test_a_rollback_drains_the_save_before_it_rewinds(self, tmp_path, monkeypatch, caplog):
        calls: list[str] = []
        wait, rewind = CheckpointManager.wait, CheckpointManager.rewind

        def spy_wait(self):
            calls.append("wait")
            return wait(self)

        def spy_rewind(self, step, depth):
            calls.append("rewind")
            return rewind(self, step, depth)

        class Trip(TrainingHook):
            def on_nan_step(self, ctx: NaNStepContext) -> None:
                if ctx.rollback_recommended:
                    calls.append("trip")

        monkeypatch.setattr(CheckpointManager, "wait", spy_wait)
        monkeypatch.setattr(CheckpointManager, "rewind", spy_rewind)
        _train(
            monkeypatch,
            caplog,
            tmp_path,
            nan_visits={5: 1, 6: 1},
            hooks=[Trip()],
            nan_max_rollbacks=1,
        )
        trip = calls.index("trip")
        assert calls[trip + 1 : trip + 3] == ["wait", "rewind"]

    def test_a_save_still_pending_at_the_trip_is_drained_and_timed_first(
        self, tmp_path, monkeypatch, caplog
    ):
        """Each async save reports its write still running until a wait, so no step drains
        step 4's save before steps 6 and 7 trip the rollback. The rollback drains it, logs that
        as ``checkpoint/wait_sec`` at step 6, the run's first drain, and goes back to it."""
        save = dcp.save

        def write_now(state_dict, *, checkpoint_id, process_group=None, planner=None):
            save(
                state_dict,
                checkpoint_id=checkpoint_id,
                process_group=process_group,
                planner=planner,
            )
            return _WriteEndsOnWait()

        drains: list[int] = []
        log_eval = MetricsTracker.log_eval

        def record(tracker, metrics, step):
            if "checkpoint/wait_sec" in metrics:
                drains.append(step)
            log_eval(tracker, metrics, step)

        monkeypatch.setattr("kempnerforge.checkpoint.async_save.dcp.async_save", write_now)
        monkeypatch.setattr(MetricsTracker, "log_eval", record)
        run = _train(
            monkeypatch,
            caplog,
            tmp_path,
            nan_visits={5: 1, 6: 1},
            async_mode=AsyncCheckpointMode.async_,
            nan_max_rollbacks=1,
        )
        assert drains[0] == 6
        assert [(e["to_step"], Path(e["checkpoint"]).name) for e in run.events()] == [(4, "step_4")]
        assert run.end == (8, 8 * 2 * 4)

    def test_a_vlm_rollback_refuses_a_checkpoint_saved_under_another_freeze(
        self, tmp_path, monkeypatch
    ):
        """A VLM run's rollback compares the freeze its checkpoint records with the run's, as a
        resume does. The run freezes the head, and ``step_4`` records it as trainable, as a
        checkpoint saved under another freeze would, so the trip at step 6 raises rather than
        load it."""
        config = _vlm_config(
            freeze=[FreezeSpec("head")],
            module_patterns={**DEFAULT_MODULE_PATTERNS, "head": ["proj.*"]},
        )
        config.train = dataclasses.replace(
            config.train,
            batch_size=2,
            seq_len=4,
            max_steps=8,
            nan_max_consecutive=2,
            nan_max_rollbacks=1,
        )
        config.checkpoint = CheckpointConfig(dir=str(tmp_path), interval=2, keep_last_n=3)
        config.optimizer.fused = False
        assert config.vlm is not None
        model = TinyVlmModel()
        apply_freeze_specs(model, config.vlm.freeze, config.vlm.module_patterns)
        _stub_entry(monkeypatch, model, real_checkpoints=True)
        visits: dict[int, int] = {}

        def step_fn(session: TrainingSession, step: int) -> StepResult:
            visits[step] = visits.get(step, 0) + 1
            nan = step in (5, 6) and visits[step] == 1
            return StepResult(loss=float("nan") if nan else 1.0, grad_norm=0.5, text_tokens=8)

        class TrainableHeadOnRecord(TrainingHook):
            def on_checkpoint_save(self, step: int, path: str) -> None:
                if step == 4:
                    record = Path(path) / "step_4" / "metadata.json"
                    meta = json.loads(record.read_text())
                    meta["vlm_freeze"] = [{"module": "head", "frozen": False}]
                    record.write_text(json.dumps(meta))

        with pytest.raises(ValueError, match=r"VLM freeze mismatch at .*step_4"):
            entry.run_training(config, step_fn=step_fn, hooks=HookRunner([TrainableHeadOnRecord()]))
        assert visits == {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}

    def test_a_run_started_from_an_import_never_rolls_back_to_it(
        self, tmp_path, monkeypatch, caplog
    ):
        """The run resumes ``step_0``, an import of the model's weights alone, as ``hf-to-dcp``
        writes it, and steps 1 and 2 are NaN before the first save. A rollback to the import
        would load the weights alone and rerun step 1 at the schedule's later rate on later
        batches, so the run stops instead, with no checkpoint to roll back to, and leaves the
        import as it was."""
        torch.manual_seed(0)
        weights = get_model_state_dict(DropoutModel())
        dcp.save({"model": weights}, checkpoint_id=str(tmp_path / "step_0"))
        run = _train(
            monkeypatch,
            caplog,
            tmp_path,
            nan_visits={0: 1, 1: 1},
            nan_max_rollbacks=1,
            nan_rollback_lr_factor=1.0,
        )
        messages = [record.getMessage() for record in run.log]
        assert any("step_0 has no train_state.pt; the step counter" in m for m in messages)
        assert run.events() == []
        assert run.steps == []
        assert len(run.errors()) == 1
        error = run.errors()[0]
        assert "holds no complete checkpoint at or before it with a train_state.pt" in error
        assert _names(tmp_path) == ["step_0"]

    def test_a_rollback_to_the_step_0_the_run_saved_reruns_bit_for_bit(
        self, tmp_path, monkeypatch, caplog
    ):
        """The run saves step 0 before its first step, as a ``dyn_ckpt_window`` from 0 makes it
        do, with a ``train_state.pt`` but before any optimizer step. Steps 1 and 2 are skipped,
        so the run rolls back to it and runs steps 1 to 8 bit for bit as a run that never saw
        the NaNs: each step's loss, rate and weights, and the samples its body fetched."""
        window = DynamicCheckpointWindow(start=0, stop=0)
        plain = _train(monkeypatch, caplog, tmp_path / "plain", dyn_ckpt_window=window)
        rolled = _train(
            monkeypatch,
            caplog,
            tmp_path / "rolled",
            dyn_ckpt_window=window,
            nan_visits={0: 1, 1: 1},
            nan_max_rollbacks=1,
            nan_rollback_lr_factor=1.0,
        )
        assert [event["to_step"] for event in rolled.events()] == [0]
        assert rolled.steps == plain.steps == list(range(1, 9))
        assert rolled.end == plain.end
        for want, got in zip(plain.rows, rolled.rows, strict=True):
            assert (got.loss, got.lr) == (want.loss, want.lr), f"step {got.step}"
            assert torch.equal(got.weights, want.weights), f"step {got.step}"
        assert rolled.batches[2:] == plain.batches

    def test_a_scheduler_without_base_lrs_is_refused_before_the_first_step(
        self, tmp_path, monkeypatch, caplog
    ):
        """A plugin's scheduler can lack the ``base_lrs`` the cut multiplies, as a
        ``SequentialLR`` does. A run that may cut is refused before its first step, naming the
        class, rather than at its first rollback, after ``rewind`` moved checkpoints aside. With
        a factor of 1, which cuts nothing, the same run rolls back."""

        def sequential(optimizer, _config, max_steps):
            parts = [
                torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0),
                torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 0.5),
            ]
            return torch.optim.lr_scheduler.SequentialLR(optimizer, parts, milestones=[4])

        with pytest.raises(ValueError, match="SequentialLR has no base_lrs"):
            _train(
                monkeypatch,
                caplog,
                tmp_path / "cut",
                scheduler=sequential,
                nan_visits={5: 1, 6: 1},
                nan_max_rollbacks=1,
            )
        assert not list((tmp_path / "cut").glob("step_*"))
        flat = _train(
            monkeypatch,
            caplog,
            tmp_path / "flat",
            scheduler=sequential,
            nan_visits={5: 1, 6: 1},
            nan_max_rollbacks=1,
            nan_rollback_lr_factor=1.0,
        )
        assert [event["to_step"] for event in flat.events()] == [4]

    def test_a_keep_last_n_at_the_depth_falls_short_with_a_warning(
        self, tmp_path, monkeypatch, caplog
    ):
        """With ``keep_last_n`` and the depth both 2, a shutdown at skipped step 6 saves it with
        a NaN count, and retention, which counts that emergency checkpoint too, removes step 2.
        The requeued run's rollback skips step 6 and finds step 4 alone, so it goes back there
        rather than to step 2, and a WARNING says why."""
        settings: dict[str, Any] = {
            "max_steps": 10,
            "keep_last_n": 2,
            "nan_max_rollbacks": 1,
            "nan_rollback_depth": 2,
        }
        _train(monkeypatch, caplog, tmp_path, nan_visits={5: 1}, shutdown_after=6, **settings)
        assert sorted(path.name for path in tmp_path.glob("step_*")) == ["step_4", "step_6"]
        resumed = _train(monkeypatch, caplog, tmp_path, nan_visits={6: 1}, **settings)
        assert [event["to_step"] for event in resumed.events()] == [4]
        warnings = [
            record.getMessage()
            for record in resumed.log
            if record.getMessage().startswith("A rollback at step")
        ]
        assert len(warnings) == 1
        assert f"A rollback at step 6 goes back to {tmp_path / 'step_4'}" in warnings[0]
        assert "1 can be rolled back to, fewer than train.nan_rollback_depth = 2" in warnings[0]
        assert "It skipped 1 saved inside a run of NaN steps and 0 without" in warnings[0]
        assert "so keep keep_last_n above the depth" in warnings[0]


def _as_saved_on_two_ranks(step_dir: Path) -> None:
    """Rewrite the per-rank state of ``step_dir`` as two ranks would have saved it: rank 1 a
    copy of rank 0's entry, and each rank its own data-parallel coordinates."""
    path = step_dir / "train_state.pt"
    state = torch.load(path, weights_only=False)
    envelope = state["per_rank"]
    envelope["world_size"] = 2
    envelope["ranks"][1] = copy.deepcopy(envelope["ranks"][0])
    if envelope["data_parallel"] is not None:
        envelope["data_parallel"] = {0: (0, 2), 1: (1, 2)}
    torch.save(state, path)


class TestARollbackOntoAnotherTopology:
    @pytest.mark.parametrize("topology", ["resized", "saved"])
    def test_a_rollback_that_drops_the_saved_rng_state_seeds_the_streams_anew(
        self, tmp_path, monkeypatch, caplog, topology
    ):
        """A run resumes step 2 and rolls back to it after two NaN steps, before it saves
        again. Saved by two ranks and resumed by one with
        ``checkpoint.ignore_rank_state_mismatch``, step 2 restores no RNG streams, at the start
        or in the rollback: each time the streams are seeded anew from ``train.seed`` and
        step 2, as ``_set_seed(_resumed_seed(seed, 2), 0)`` seeds them, and not left where the
        NaN steps' dropout took them. Saved by the run's own topology, step 2 restores its
        saved streams both times, and nothing seeds them again."""
        _train(monkeypatch, caplog, tmp_path, max_steps=2)
        if topology == "resized":
            _as_saved_on_two_ranks(tmp_path / "step_2")
        seeded: list = []
        reseed = CheckpointManager.reseed_dropped_rng_state

        def recorded(manager: CheckpointManager, seed: int, step: int) -> bool:
            done = reseed(manager, seed, step)
            seeded.append((step, done, torch.random.get_rng_state()))
            return done

        monkeypatch.setattr(CheckpointManager, "reseed_dropped_rng_state", recorded)
        run = _train(
            monkeypatch,
            caplog,
            tmp_path,
            max_steps=5,
            interval=100,
            nan_visits={2: 1, 3: 1},
            nan_max_rollbacks=1,
            ignore_rank_state_mismatch=True,
        )
        assert [event["to_step"] for event in run.events()] == [2]
        assert run.end is not None and run.end[0] == 5
        if topology == "resized":
            reseed_for_resumed_step(make_config(max_steps=5).train.seed, 2)
            streams = torch.random.get_rng_state()
        else:
            streams = _saved(tmp_path, 2, "per_rank")["ranks"][0]["rng"]["torch_cpu"]
        assert [(step, done) for step, done, _ in seeded] == [(2, topology == "resized")] * 2
        for _, _, state in seeded:
            assert torch.equal(state, streams)


def _manager(root: Path) -> CheckpointManager:
    model = nn.Linear(2, 2)
    return CheckpointManager(
        CheckpointConfig(dir=str(root), keep_last_n=0),
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
    )


def _saves(root: Path, *steps: int) -> CheckpointManager:
    manager = _manager(root)
    for step in steps:
        manager.save(step)
    return manager


def _entries(root: Path) -> list[str]:
    """The names in ``root``, without the ``.nfs*`` files an NFS mount keeps for a file that
    was removed while still open."""
    return sorted(p.name for p in root.iterdir() if not p.name.startswith(".nfs"))


def _names(root: Path) -> list[str]:
    """``_entries`` of ``root`` without the run's ``.owner`` claim."""
    return [name for name in _entries(root) if name != ".owner"]


def _check_a_failed_rewind_raises_on_every_rank(
    rank: int, world: int, port: int, root: str
) -> None:
    """Rank 0's move of ``step_4`` fails. Rank 0 raises that ``OSError`` and rank 1 a
    ``RuntimeError`` naming it, neither waits for the other, and ``latest``, which moves first,
    already names ``step_2``."""
    with gloo_group(rank, world, port, timeout=timedelta(seconds=30)):
        manager = _saves(Path(root), 2, 4)
        rename = Path.rename

        def refuse(self, target):
            if self.name.startswith("step_"):
                raise OSError("read-only file system")
            return rename(self, target)

        error: BaseException | None = None
        with pytest.MonkeyPatch.context() as patch:
            if rank == 0:
                patch.setattr(Path, "rename", refuse)
            try:
                manager.rewind(4, 2)
            except (OSError, RuntimeError) as e:
                error = e
        if rank == 0:
            assert isinstance(error, OSError), error
            assert str(error) == "read-only file system"
        else:
            assert type(error) is RuntimeError, error
            assert str(error) == (
                "Rank 0 could not rewind the checkpoints: OSError: read-only file system"
            )
        assert (Path(root) / "latest").resolve().name == "step_2"
        assert (Path(root) / "step_4").is_dir()


class TestRewind:
    def test_depth_1_keeps_the_newest_and_moves_nothing(self, tmp_path):
        manager = _saves(tmp_path, 2, 4, 6)
        assert manager.rewind(6, 1) == (tmp_path / "step_6", [])
        assert _names(tmp_path) == ["latest", "step_2", "step_4", "step_6"]
        assert (tmp_path / "latest").resolve().name == "step_6"

    def test_a_deeper_rewind_points_latest_back_and_moves_the_newer_ones_aside(self, tmp_path):
        manager = _saves(tmp_path, 2, 4, 6)
        aside = tmp_path / ROLLED_BACK_DIR / "1"
        assert manager.rewind(6, 3) == (tmp_path / "step_2", [aside / "step_4", aside / "step_6"])
        assert _names(tmp_path) == ["latest", ROLLED_BACK_DIR, "step_2"]
        assert (tmp_path / "latest").resolve().name == "step_2"
        assert (aside / "step_6" / "train_state.pt").is_file()
        assert resolve_resume_path(str(tmp_path)) == (tmp_path / "step_2").resolve()

    def test_each_rewind_moves_into_a_directory_of_its_own(self, tmp_path):
        manager = _saves(tmp_path, 2, 4)
        manager.rewind(4, 2)
        manager.save(4)
        _, moved = manager.rewind(4, 2)
        assert moved == [tmp_path / ROLLED_BACK_DIR / "2" / "step_4"]
        assert (tmp_path / ROLLED_BACK_DIR / "1" / "step_4").is_dir()

    def test_an_incomplete_checkpoint_is_never_picked_but_moves_aside_when_newer(self, tmp_path):
        """``step_5`` holds no DCP index, as a save cut short leaves it."""
        manager = _saves(tmp_path, 2, 4)
        (tmp_path / "step_5").mkdir()
        (tmp_path / "step_3").mkdir()
        target, moved = manager.rewind(5, 1)
        assert target == tmp_path / "step_4"
        assert moved == [tmp_path / ROLLED_BACK_DIR / "1" / "step_5"]
        assert (tmp_path / "step_3").is_dir()

    def test_checkpoints_past_the_step_are_never_picked_and_move_aside(self, tmp_path):
        """A ``step_N`` past the step the loop is at was left by an earlier run, as after a
        manual rewind that kept it."""
        manager = _saves(tmp_path, 2, 4, 6)
        target, moved = manager.rewind(5, 1)
        assert target == tmp_path / "step_4"
        assert moved == [tmp_path / ROLLED_BACK_DIR / "1" / "step_6"]
        assert (tmp_path / "latest").resolve().name == "step_4"

    def test_with_fewer_checkpoints_than_the_depth_the_oldest_is_picked(self, tmp_path):
        manager = _saves(tmp_path, 2, 4)
        target, _ = manager.rewind(4, 5)
        assert target == tmp_path / "step_2"

    def test_with_no_checkpoint_nothing_changes(self, tmp_path):
        manager = _manager(tmp_path)
        (tmp_path / "step_3").mkdir()
        assert manager.rewind(3, 1) == (None, [])
        assert _names(tmp_path) == ["step_3"]

    def test_a_checkpoint_saved_inside_a_nan_streak_is_never_picked(self, tmp_path):
        """``step_4`` and ``step_6`` record a NaN count, as the emergency checkpoint of a shutdown
        inside a run of NaN steps does. A depth of 2 counts ``step_3`` and ``step_2`` alone, and
        both skipped checkpoints, newer than the one picked, move aside with ``step_3``."""
        manager = _manager(tmp_path)
        manager.save(2)
        manager.save(3)
        manager.save(4, extra={"consecutive_nans": 2})
        manager.save(6, extra={"consecutive_nans": 1})
        aside = tmp_path / ROLLED_BACK_DIR / "1"
        assert manager.rewind(6, 2) == (
            tmp_path / "step_2",
            [aside / "step_3", aside / "step_4", aside / "step_6"],
        )
        assert (tmp_path / "latest").resolve().name == "step_2"

    def test_with_only_checkpoints_saved_inside_a_nan_streak_nothing_changes(self, tmp_path):
        manager = _manager(tmp_path)
        manager.save(4, extra={"consecutive_nans": 1})
        assert manager.rewind(4, 1) == (None, [])
        assert _names(tmp_path) == ["latest", "step_4"]
        assert (tmp_path / "latest").resolve().name == "step_4"

    def test_an_import_without_a_train_state_is_never_picked(self, tmp_path):
        """``step_0`` holds the model's shards alone, as an ``hf-to-dcp`` import a run starts
        from does. It is complete, but its load would restore the weights alone, so a depth of
        2 stays at ``step_2``, the one checkpoint a rollback can use, and with the import alone
        at or before the step there is nothing to roll back to. The import stays put."""
        manager = _saves(tmp_path, 2)
        weights = get_model_state_dict(nn.Linear(2, 2))
        dcp.save({"model": weights}, checkpoint_id=str(tmp_path / "step_0"))
        assert manager.rewind(2, 2) == (tmp_path / "step_2", [])
        assert manager.rewind(1, 1) == (None, [])
        assert _names(tmp_path) == ["latest", "step_0", "step_2"]
        assert (tmp_path / "latest").resolve().name == "step_2"

    def test_a_rewind_short_of_the_depth_warns_with_what_it_skipped(
        self, tmp_path, monkeypatch, caplog
    ):
        """``step_0`` is an import without ``train_state.pt`` and ``step_4`` records a NaN count,
        so a depth of 3 finds ``step_2`` alone to go back to. The rewind goes there, and one
        WARNING gives the count it could use and the two it skipped, one for each reason."""
        manager = _manager(tmp_path)
        manager.save(2)
        manager.save(4, extra={"consecutive_nans": 2})
        weights = get_model_state_dict(nn.Linear(2, 2))
        dcp.save({"model": weights}, checkpoint_id=str(tmp_path / "step_0"))
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="kempnerforge"):
            target, moved = manager.rewind(4, 3)
        assert (target, moved) == (
            tmp_path / "step_2",
            [tmp_path / ROLLED_BACK_DIR / "1" / "step_4"],
        )
        warnings = [
            record.getMessage()
            for record in caplog.records
            if record.getMessage().startswith("A rollback at step")
        ]
        assert len(warnings) == 1
        assert f"A rollback at step 4 goes back to {tmp_path / 'step_2'}" in warnings[0]
        assert "1 can be rolled back to, fewer than train.nan_rollback_depth = 3" in warnings[0]
        assert "It skipped 1 saved inside a run of NaN steps and 1 without" in warnings[0]

    def test_a_failed_move_raises_with_latest_naming_the_checkpoint_picked(
        self, tmp_path, monkeypatch
    ):
        manager = _saves(tmp_path, 2, 4)
        rename = Path.rename

        def refuse(self, target):
            if self.name.startswith("step_"):
                raise OSError("read-only file system")
            return rename(self, target)

        monkeypatch.setattr(Path, "rename", refuse)
        with pytest.raises(OSError, match="read-only"):
            manager.rewind(4, 2)
        monkeypatch.undo()
        assert (tmp_path / "latest").resolve().name == "step_2"
        assert (tmp_path / "step_4").is_dir()

    @pytest.mark.timeout(240)
    def test_a_failed_rewind_raises_on_every_rank(self, tmp_path, monkeypatch):
        """Two gloo ranks: the other rank gets rank 0's error from the broadcast and raises."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        spawn(_check_a_failed_rewind_raises_on_every_rank, 2, str(tmp_path))
