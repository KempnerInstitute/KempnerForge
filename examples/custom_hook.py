"""Example training hooks for KempnerForge.

Demonstrates how to extend the training loop without forking train.py.
Subclass ``TrainingHook`` and override only the methods you need.

``on_step_end`` runs before the loop clears the step's gradients, so the
gradient hooks below read each parameter's clipped gradient. Every rank must
run them: under FSDP2 or tensor parallelism each value they read is reduced
over the ranks, a collective, and only the rank with a WandB run logs it.

Usage:
    from examples.custom_hook import GradNormHistogramHook, LearningDynamicsHook
    from kempnerforge.training import run_training
    from kempnerforge.training.hooks import HookRunner

    run_training(config, hooks=HookRunner([GradNormHistogramHook(), LearningDynamicsHook()]))
"""

from __future__ import annotations

import math

import torch
from torch.distributed.tensor import DTensor

from kempnerforge.training.hooks import StepContext, TrainingHook


def _value(scalar: torch.Tensor) -> float:
    """A scalar's value; one computed from a DTensor is first reduced over its ranks."""
    return (scalar.full_tensor() if isinstance(scalar, DTensor) else scalar).item()


class GradNormHistogramHook(TrainingHook):
    """Log per-layer gradient norms to WandB every N steps.

    Useful for diagnosing vanishing/exploding gradients, layer-specific
    learning dynamics, and verifying that all layers receive gradients.
    """

    def __init__(self, interval: int = 100) -> None:
        self.interval = interval

    def on_step_end(self, ctx: StepContext) -> None:
        if ctx.step % self.interval != 0:
            return

        grad_norms: dict[str, float] = {}
        for name, param in ctx.model.named_parameters():
            if param.grad is not None:
                grad_norms[f"grad_norm/{name}"] = _value(param.grad.norm())

        try:
            import wandb

            if wandb.run is not None:
                wandb.log(grad_norms, step=ctx.step)
        except ImportError:
            pass


class LearningDynamicsHook(TrainingHook):
    """Track weight norms and gradient signal-to-noise ratio.

    Reports per-layer weight norms and gradient SNR (mean/std of gradients),
    which helps identify layers that are undertrained or have noisy gradients.
    The mean and std come from the gradient's sum and norm, so a sharded
    gradient is never gathered whole.
    """

    def __init__(self, interval: int = 100) -> None:
        self.interval = interval

    def on_step_end(self, ctx: StepContext) -> None:
        if ctx.step % self.interval != 0:
            return

        metrics: dict[str, float] = {}
        for name, param in ctx.model.named_parameters():
            metrics[f"weight_norm/{name}"] = _value(param.data.norm())
            if param.grad is not None:
                n = param.grad.numel()
                mean = _value(param.grad.sum()) / n
                mean_sq = _value(param.grad.norm()) ** 2 / n
                std = math.sqrt(max(mean_sq - mean * mean, 0.0) * n / max(n - 1, 1))
                metrics[f"grad_snr/{name}"] = abs(mean) / (std + 1e-8)

        try:
            import wandb

            if wandb.run is not None:
                wandb.log(metrics, step=ctx.step)
        except ImportError:
            pass


class EarlyStoppingHook(TrainingHook):
    """Stop training if eval loss hasn't improved for ``patience`` evaluations."""

    def __init__(self, patience: int = 5) -> None:
        self.patience = patience
        self.best_loss = float("inf")
        self.evals_without_improvement = 0

    def on_eval_end(self, metrics: dict[str, float], step: int) -> None:
        loss = metrics.get("eval/loss", float("inf"))
        if loss < self.best_loss:
            self.best_loss = loss
            self.evals_without_improvement = 0
        else:
            self.evals_without_improvement += 1

        if self.evals_without_improvement >= self.patience:
            raise KeyboardInterrupt(
                f"Early stopping: no improvement for {self.patience} evals "
                f"(best={self.best_loss:.4f})"
            )


class ExpertLoadBalanceHook(TrainingHook):
    """Log MoE expert utilization statistics for load balance debugging."""

    def __init__(self, interval: int = 50) -> None:
        self.interval = interval

    def on_step_end(self, ctx: StepContext) -> None:
        if ctx.step % self.interval != 0:
            return

        if not hasattr(ctx.model, "get_expert_counts"):
            return

        counts = ctx.model.get_expert_counts()
        if not counts:
            return

        all_counts = torch.stack(list(counts.values())).float()
        metrics = {
            "moe_hook/expert_max": all_counts.max().item(),
            "moe_hook/expert_min": all_counts.min().item(),
            "moe_hook/expert_std": all_counts.std().item(),
            "moe_hook/expert_balance": (all_counts.min() / (all_counts.max() + 1e-8)).item(),
        }

        try:
            import wandb

            if wandb.run is not None:
                wandb.log(metrics, step=ctx.step)
        except ImportError:
            pass
