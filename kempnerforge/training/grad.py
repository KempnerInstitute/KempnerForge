"""Gradient utilities for distributed training.

Handles gradient accumulation with no_sync context for skipping
redundant all-reduces during micro-batching.
"""

from __future__ import annotations

import contextlib
from collections.abc import Generator

import torch


@contextlib.contextmanager
def maybe_no_sync(
    model: torch.nn.Module,
    micro_step: int,
    grad_accum_steps: int,
    sync_every_step: bool = False,
) -> Generator[None, None, None]:
    """Skip gradient sync on intermediate accumulation steps.

    On the last micro-step, gradients are synchronized normally.
    On earlier micro-steps, sync is skipped to avoid redundant all-reduces.
    With ``sync_every_step`` every micro-step syncs, so FSDP2 reduces each one and adds
    the result into the sharded gradient, in its dtype, instead of holding an unsharded
    running sum in the reduce dtype.

    Works with FSDP2 (which implements ``no_sync()`` on the module).
    For non-distributed models, this is a no-op.
    """
    is_last_step = (micro_step + 1) == grad_accum_steps

    if is_last_step or sync_every_step or not hasattr(model, "set_requires_gradient_sync"):
        yield
    else:
        model.set_requires_gradient_sync(False)  # type: ignore[reportCallIssue]
        try:
            yield
        finally:
            model.set_requires_gradient_sync(True)  # type: ignore[reportCallIssue]
