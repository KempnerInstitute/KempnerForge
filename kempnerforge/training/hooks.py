"""Training loop hooks for extensibility without forking train.py.

Researchers subclass ``TrainingHook`` and override only the methods they need.
Hooks run at defined points in the training loop; when no hooks are registered,
the overhead is a single empty-list check per call site.

``on_step_end`` runs after the optimizer step and before the loop clears the
gradients, so each parameter's ``grad`` holds the gradient the step applied,
clipped. Under FSDP2 or tensor parallelism it is a DTensor of this rank's shard,
and a reduction of it, such as ``norm()``, stays partial: ``item()`` reads this
rank's share until ``full_tensor()`` reduces it over the ranks. That call is a
collective, so every rank must run the same hooks.

``on_nan_step`` runs on each step skipped for a NaN/Inf loss or gradient norm, on
every rank, after the loop has cleared that step's gradients and before it stops
or rolls back on ``rollback_recommended``. Its context holds the live model, optimizer and
scheduler, so a hook can try a recovery policy there, such as resetting optimizer
state or lowering the scheduler's base rates.

Usage::

    import wandb
    from torch.distributed.tensor import DTensor

    from kempnerforge.training.hooks import HookRunner, StepContext, TrainingHook

    class GradNormHook(TrainingHook):
        def on_step_end(self, ctx: StepContext) -> None:
            norms = {}
            for name, p in ctx.model.named_parameters():
                if p.grad is not None:
                    norm = p.grad.norm()
                    if isinstance(norm, DTensor):
                        norm = norm.full_tensor()
                    norms[f"grad_norm/{name}"] = norm.item()
            if wandb.run is not None:
                wandb.log(norms, step=ctx.step)

    runner = HookRunner([GradNormHook()])
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from kempnerforge.config.job import JobConfig


@dataclass
class StepContext:
    """Per-step context passed to hooks after each training step."""

    step: int
    loss: float
    grad_norm: float
    lr: float
    tokens_seen: int
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer


@dataclass
class NaNStepContext:
    """Context passed to hooks on each step skipped for a NaN/Inf loss or gradient norm.

    ``step`` is the number ``StepContext.step`` would have given the step. ``loss`` and
    ``grad_norm`` are this rank's, as the step body reported them, not averaged over the
    ranks; on at least one rank one of them is not finite. ``consecutive_nans`` counts the
    skipped steps in a row, this one included. ``rollback_recommended`` is True when that
    count has reached ``train.nan_max_consecutive``: the loop then stops once the hooks
    return, without counting the step or saving a checkpoint, or rolls back to an earlier
    checkpoint while ``train.nan_max_rollbacks`` allows. With rollbacks allowed it is the
    value the ranks agreed on, True when any rank's count reached the threshold.
    """

    step: int
    consecutive_nans: int
    rollback_recommended: bool
    loss: float
    grad_norm: float
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler


class TrainingHook:
    """Base class for training hooks. Override only the methods you need."""

    def on_train_begin(self, config: JobConfig) -> None:
        """Called once after setup, before the training loop starts."""

    def on_step_end(self, ctx: StepContext) -> None:
        """Called after each optimizer step and its metrics, before its gradients are cleared."""

    def on_nan_step(self, ctx: NaNStepContext) -> None:
        """Called on each step skipped for a NaN/Inf loss or gradient norm, after zero_grad()."""

    def on_eval_end(self, metrics: dict[str, float], step: int) -> None:
        """Called after each evaluation round completes."""

    def on_checkpoint_save(self, step: int, path: str) -> None:
        """Called after a checkpoint is saved."""

    def on_train_end(self, step: int, tokens_seen: int) -> None:
        """Called after the training loop exits."""


class HookRunner:
    """Dispatches hook calls to registered hooks. Zero cost when empty."""

    def __init__(self, hooks: list[TrainingHook] | None = None) -> None:
        self.hooks: list[TrainingHook] = hooks or []

    def on_train_begin(self, config: JobConfig) -> None:
        if not self.hooks:
            return
        for hook in self.hooks:
            hook.on_train_begin(config)

    def on_step_end(self, ctx: StepContext) -> None:
        if not self.hooks:
            return
        for hook in self.hooks:
            hook.on_step_end(ctx)

    def on_nan_step(self, ctx: NaNStepContext) -> None:
        if not self.hooks:
            return
        for hook in self.hooks:
            hook.on_nan_step(ctx)

    def on_eval_end(self, metrics: dict[str, float], step: int) -> None:
        if not self.hooks:
            return
        for hook in self.hooks:
            hook.on_eval_end(metrics, step)

    def on_checkpoint_save(self, step: int, path: str) -> None:
        if not self.hooks:
            return
        for hook in self.hooks:
            hook.on_checkpoint_save(step, path)

    def on_train_end(self, step: int, tokens_seen: int) -> None:
        if not self.hooks:
            return
        for hook in self.hooks:
            hook.on_train_end(step, tokens_seen)
