"""Unit tests for training loop hooks."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import pytest
import torch

import kempnerforge.training.entry as entry
import kempnerforge.training.loop as loop
from kempnerforge.config.job import JobConfig
from kempnerforge.config.vlm import FreezeSpec, FreezeStage
from kempnerforge.model.transformer import Transformer
from kempnerforge.training.hooks import HookRunner, StepContext, TrainingHook
from kempnerforge.training.loop import StepResult, TrainingSession
from tests.unit.test_train_entry import (
    DIM,
    FakeShutdownHandler,
    _nan_on,
    _stub_entry,
    _vlm_config,
    make_config,
)


def _make_ctx(step: int = 1, loss: float = 1.0) -> StepContext:
    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    return StepContext(
        step=step,
        loss=loss,
        grad_norm=0.5,
        lr=1e-3,
        tokens_seen=1024,
        model=model,
        optimizer=optimizer,
    )


class TestHookRunner:
    def test_empty_runner_no_error(self):
        runner = HookRunner()
        config = JobConfig()
        runner.on_train_begin(config)
        runner.on_step_end(_make_ctx())
        runner.on_eval_end({"eval/loss": 1.0}, step=1)
        runner.on_checkpoint_save(step=1, path="/tmp/ckpt")
        runner.on_train_end(step=100, tokens_seen=10000)

    def test_dispatch_calls_all_hooks(self):
        call_log: list[str] = []

        class LoggingHook(TrainingHook):
            def __init__(self, name: str) -> None:
                self.name = name

            def on_step_end(self, ctx: StepContext) -> None:
                call_log.append(self.name)

        runner = HookRunner([LoggingHook("a"), LoggingHook("b"), LoggingHook("c")])
        runner.on_step_end(_make_ctx())
        assert call_log == ["a", "b", "c"]

    def test_dispatch_order_preserved(self):
        order: list[int] = []

        class OrderHook(TrainingHook):
            def __init__(self, idx: int) -> None:
                self.idx = idx

            def on_train_begin(self, config: JobConfig) -> None:
                order.append(self.idx)

        runner = HookRunner([OrderHook(3), OrderHook(1), OrderHook(2)])
        runner.on_train_begin(JobConfig())
        assert order == [3, 1, 2]

    def test_none_hooks_defaults_to_empty(self):
        runner = HookRunner(None)
        assert runner.hooks == []


class TestStepContext:
    def test_ctx_fields(self):
        ctx = _make_ctx(step=42, loss=2.5)
        assert ctx.step == 42
        assert ctx.loss == 2.5
        assert ctx.grad_norm == 0.5
        assert ctx.lr == 1e-3
        assert ctx.tokens_seen == 1024
        assert isinstance(ctx.model, torch.nn.Module)
        assert isinstance(ctx.optimizer, torch.optim.Optimizer)

    def test_ctx_model_access(self):
        ctx = _make_ctx()
        params = list(ctx.model.parameters())
        assert len(params) > 0


class TestTrainingHook:
    def test_base_methods_are_noop(self):
        hook = TrainingHook()
        config = JobConfig()
        hook.on_train_begin(config)
        hook.on_step_end(_make_ctx())
        hook.on_eval_end({}, step=1)
        hook.on_checkpoint_save(step=1, path="/tmp")
        hook.on_train_end(step=100, tokens_seen=10000)

    def test_partial_override(self):
        call_log: list[str] = []

        class StepOnlyHook(TrainingHook):
            def on_step_end(self, ctx: StepContext) -> None:
                call_log.append("step")

        runner = HookRunner([StepOnlyHook()])
        runner.on_train_begin(JobConfig())
        runner.on_step_end(_make_ctx())
        runner.on_eval_end({}, step=1)
        assert call_log == ["step"]


class TestAllEvents:
    def test_all_events_dispatch(self):
        events: list[str] = []

        class AllEventsHook(TrainingHook):
            def on_train_begin(self, config: JobConfig) -> None:
                events.append("train_begin")

            def on_step_end(self, ctx: StepContext) -> None:
                events.append("step_end")

            def on_eval_end(self, metrics: dict[str, float], step: int) -> None:
                events.append("eval_end")

            def on_checkpoint_save(self, step: int, path: str) -> None:
                events.append("checkpoint_save")

            def on_train_end(self, step: int, tokens_seen: int) -> None:
                events.append("train_end")

        runner = HookRunner([AllEventsHook()])
        runner.on_train_begin(JobConfig())
        runner.on_step_end(_make_ctx())
        runner.on_eval_end({"eval/loss": 1.0}, step=1)
        runner.on_checkpoint_save(step=1, path="/tmp/ckpt")
        runner.on_train_end(step=100, tokens_seen=10000)

        assert events == ["train_begin", "step_end", "eval_end", "checkpoint_save", "train_end"]


def _grads(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """A copy of each gradient the model's parameters hold, by parameter name."""
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def _trainable(model: torch.nn.Module) -> set[str]:
    """The names of the parameters that require grad."""
    return {name for name, p in model.named_parameters() if p.requires_grad}


def _differing(seen: dict[str, torch.Tensor], left: dict[str, torch.Tensor]) -> list[str]:
    """The parameters whose gradient in ``seen`` is not the one ``left`` holds."""
    return [name for name, grad in seen.items() if not torch.equal(grad, left[name])]


class GradientCopier(TrainingHook):
    """Copies, at each ``on_step_end``, every gradient the model holds, the step's grad norm and
    the names of the parameters that do not require grad."""

    def __init__(self) -> None:
        self.seen: dict[int, dict[str, torch.Tensor]] = {}
        self.grad_norms: dict[int, float] = {}
        self.frozen: dict[int, set[str]] = {}

    def on_step_end(self, ctx: StepContext) -> None:
        self.seen[ctx.step] = _grads(ctx.model)
        self.grad_norms[ctx.step] = ctx.grad_norm
        self.frozen[ctx.step] = {n for n, p in ctx.model.named_parameters() if not p.requires_grad}


class _ThreeModules(torch.nn.Module):
    """A vision encoder, an adapter and a transformer in a row, named as a VLM's modules are."""

    def __init__(self) -> None:
        super().__init__()
        self.vision_encoder = torch.nn.Linear(DIM, DIM)
        self.adapter = torch.nn.Linear(DIM, DIM)
        self.transformer = torch.nn.Linear(DIM, DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.transformer(self.adapter(self.vision_encoder(x)))


class GradientNormReader(TrainingHook):
    """Takes the norm of each gradient at ``on_step_end``, as the hooks module's example does."""

    def __init__(self) -> None:
        self.read: list[int] = []

    def on_step_end(self, ctx: StepContext) -> None:
        norms = [p.grad.norm().item() for p in ctx.model.parameters() if p.grad is not None]
        self.read.append(len(norms))


@dataclass
class _Run:
    """What a ``run_training`` of the tiny model left, keyed by the step ``on_step_end`` reports.

    ``left`` holds the gradients each step body left and ``losses`` the loss it reported.
    ``cleared`` tells whether no parameter held a gradient as each step body started, and
    ``saved_cleared`` the same as each checkpoint save started.
    """

    model: Transformer
    left: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)
    losses: dict[int, float] = field(default_factory=dict)
    cleared: dict[int, bool] = field(default_factory=dict)
    saved_cleared: dict[int, bool] = field(default_factory=dict)


def _train(
    monkeypatch: pytest.MonkeyPatch,
    hooks: Iterable[TrainingHook] = (),
    *,
    nan_steps: Iterable[int] = (),
    shutdown_after: int | None = None,
    **train_kwargs,
) -> _Run:
    """``run_training`` of a seeded tiny Transformer on CPU, through the default step body.

    The optimizer is plain SGD, the checkpoint manager is a fake that saves every
    ``checkpoint.interval`` (2) steps, and ``make_config`` runs 4 steps unless told
    otherwise. The iterations that start at ``nan_steps`` report a NaN loss, and with
    ``shutdown_after`` a shutdown is requested at that step.
    """
    config = make_config(**train_kwargs)
    torch.manual_seed(0)
    run = _Run(Transformer(config.model))
    ckpt = _stub_entry(monkeypatch, run.model)
    if shutdown_after is not None:
        monkeypatch.setattr(
            entry, "ShutdownHandler", lambda **_kw: FakeShutdownHandler(shutdown_after)
        )
    body = _nan_on(set(nan_steps))

    def step_fn(session: TrainingSession, step: int) -> StepResult:
        run.cleared[step + 1] = not _grads(run.model)
        result = body(session, step)
        run.left[step + 1] = _grads(run.model)
        run.losses[step + 1] = result.loss
        return result

    save = ckpt.save

    def checked_save(step: int, *args, **kwargs) -> None:
        run.saved_cleared[step] = not _grads(run.model)
        save(step, *args, **kwargs)

    monkeypatch.setattr(ckpt, "save", checked_save)
    entry.run_training(config, step_fn=step_fn, hooks=HookRunner(list(hooks)))
    return run


class TestOnStepEndSeesTheStepsGradients:
    """``on_step_end`` fires before the loop clears the gradients of the step it reports."""

    @pytest.mark.parametrize("grad_accum_steps", [1, 2])
    def test_every_trainable_parameter_shows_the_gradient_its_step_left(
        self, monkeypatch, grad_accum_steps
    ):
        copier = GradientCopier()
        run = _train(monkeypatch, [copier], grad_accum_steps=grad_accum_steps)
        names = _trainable(run.model)
        assert sorted(copier.seen) == [1, 2, 3, 4]
        for step, seen in copier.seen.items():
            assert seen.keys() == names, f"step {step}"
            assert _differing(seen, run.left[step]) == [], f"step {step}"
        assert [step for step, cleared in run.cleared.items() if not cleared] == []
        assert not _grads(run.model)

    def test_the_hook_sees_the_clipped_gradients(self, monkeypatch):
        clip = 1e-3
        copier = GradientCopier()
        _train(monkeypatch, [copier], grad_clip_norm=clip)
        assert sorted(copier.seen) == [1, 2, 3, 4]
        for step, seen in copier.seen.items():
            norm = math.sqrt(sum(g.square().sum().item() for g in seen.values()))
            assert copier.grad_norms[step] > 10 * clip
            assert norm == pytest.approx(clip, rel=1e-4), f"step {step}"

    def test_a_hook_that_reads_the_gradients_changes_no_loss_or_weight(self, monkeypatch):
        plain = _train(monkeypatch)
        reader = GradientNormReader()
        read = _train(monkeypatch, [reader])
        assert reader.read == [len(_trainable(read.model))] * 4
        assert read.losses == plain.losses
        for a, b in zip(plain.model.parameters(), read.model.parameters(), strict=True):
            assert torch.equal(a, b)

    def test_a_nan_skipped_step_fires_no_hook_and_its_gradients_are_cleared(self, monkeypatch):
        """The iteration that starts at step 1 is skipped: its body left gradients, the next
        body starts without them, and the next hook sees that step's gradients only."""
        copier = GradientCopier()
        run = _train(monkeypatch, [copier], nan_steps={1})
        names = _trainable(run.model)
        assert run.left[2].keys() == names
        assert sorted(copier.seen) == [1, 3, 4]
        assert [step for step, cleared in run.cleared.items() if not cleared] == []
        for step, seen in copier.seen.items():
            assert seen.keys() == names, f"step {step}"
            assert _differing(seen, run.left[step]) == [], f"step {step}"

    def test_a_shutdown_step_shows_its_gradients_and_every_save_follows_the_clear(
        self, monkeypatch
    ):
        """Step 2 is a scheduled save and the shutdown at step 3 writes the emergency one."""
        copier = GradientCopier()
        run = _train(monkeypatch, [copier], shutdown_after=3)
        names = _trainable(run.model)
        assert sorted(copier.seen) == [1, 2, 3]
        for step, seen in copier.seen.items():
            assert seen.keys() == names, f"step {step}"
        assert run.saved_cleared == {2: True, 3: True}

    def test_eval_runs_after_the_clear(self, monkeypatch):
        """Eval at steps 2 and 4 starts without gradients, after the hooks that saw them."""
        config = make_config()
        config.eval.enabled = True
        config.eval.interval = 2
        torch.manual_seed(0)
        model = Transformer(config.model)
        _stub_entry(monkeypatch, model)
        monkeypatch.setattr(entry, "build_eval_dataloader", lambda *_a, **_k: [{}])
        cleared: list[bool] = []

        def fake_eval(evaluated, *_a, **_k):
            cleared.append(not _grads(evaluated))
            return {"eval/loss": 0.0}

        monkeypatch.setattr(loop, "run_eval", fake_eval)
        copier = GradientCopier()
        entry.run_training(config, hooks=HookRunner([copier]))
        for step, seen in copier.seen.items():
            assert seen.keys() == _trainable(model), f"step {step}"
        assert cleared == [True, True]

    def test_a_module_a_stage_freezes_shows_its_gradient_and_brings_none_to_its_unfreeze(
        self, monkeypatch
    ):
        """A VLM run whose adapter a stage freezes at step 2 and unfreezes at step 3.

        The stage at a step boundary runs before that step's hook, so the hook of step 2 sees
        the adapter frozen and still holding its gradient. The clear after the hook drops that
        gradient too, so the step after the unfreeze starts without it.
        """
        config = _vlm_config(
            freeze=[],
            freeze_schedule=[
                FreezeStage(start_step=2, specs=(FreezeSpec("adapter"),)),
                FreezeStage(start_step=3, specs=(FreezeSpec("adapter", False),)),
            ],
        )
        config.train.max_steps = 4
        torch.manual_seed(0)
        model = _ThreeModules()
        _stub_entry(monkeypatch, model)
        copier = GradientCopier()
        cleared: dict[int, bool] = {}
        left: dict[int, dict[str, torch.Tensor]] = {}

        def step_fn(session: TrainingSession, step: int) -> StepResult:
            cleared[step + 1] = not _grads(model)
            loss = model(torch.randn(2, DIM)).square().mean()
            loss.backward()
            left[step + 1] = _grads(model)
            return StepResult(loss=loss.item(), grad_norm=0.0, text_tokens=1)

        entry.run_training(config, step_fn=step_fn, hooks=HookRunner([copier]))
        adapter = {"adapter.weight", "adapter.bias"}
        assert adapter <= copier.seen[2].keys()
        assert copier.frozen[2] == adapter
        assert adapter & copier.seen[3].keys() == set()
        assert [step for step, was_cleared in cleared.items() if not was_cleared] == []
        assert adapter <= copier.seen[4].keys()
        assert _differing(copier.seen[4], left[4]) == []
