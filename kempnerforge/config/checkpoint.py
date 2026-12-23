"""Checkpoint configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, get_args

from kempnerforge.config.registry import registry


class AsyncCheckpointMode(StrEnum):
    disabled = "disabled"
    async_ = "async"
    async_pinned = "async_with_pinned_mem"


ExportDtype = Literal["float32", "bfloat16"]
"""The values of ``checkpoint.export_dtype``, the dtype of a Hugging Face export."""


@dataclass
class DynamicCheckpointWindow:
    """A bounded step range with a registered checkpoint strategy.

    Inside ``[start, stop]`` the strategy decides which steps to save, and every
    such step is exempt from ``CheckpointConfig.keep_last_n`` retention. Outside
    the window the regular ``CheckpointConfig.interval`` cadence applies.

    ``"power2"`` (default) saves at ``start`` and at every ``start + 2^k`` while
    ``<= stop`` -- tight at the start of the window, doubling thereafter. New
    strategies register via ``@registry.register_dyn_ckpt_strategy(name)`` and
    become selectable by setting ``strategy``.
    """

    start: int = 0
    stop: int = 512
    strategy: str = "power2"

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError("dyn_ckpt_window.start must be >= 0")
        if self.stop < self.start:
            raise ValueError("dyn_ckpt_window.stop must be >= start")
        known = registry.list_dyn_ckpt_strategies()
        if self.strategy not in known:
            raise ValueError(
                f"unknown dyn_ckpt_window.strategy {self.strategy!r}; registered: {known}"
            )

    def is_milestone(self, step: int) -> bool:
        """True iff the configured strategy fires at ``step``."""
        return registry.get_dyn_ckpt_strategy(self.strategy)(self, step)


@registry.register_dyn_ckpt_strategy("power2")
def _power2_strategy(window: DynamicCheckpointWindow, step: int) -> bool:
    """Save at ``start`` and at every ``start + 2^k`` while ``<= stop``."""
    if step < window.start or step > window.stop:
        return False
    offset = step - window.start
    return offset == 0 or (offset & (offset - 1)) == 0


WEIGHTS_ONLY_EXCLUDE = frozenset({"optimizer", "train_state"})


def is_weights_only(keys: list[str] | None) -> bool:
    """Whether an exclude list asks for the weights-only warm start."""
    return keys is not None and set(keys) == WEIGHTS_ONLY_EXCLUDE


def validate_exclude_keys(keys: object, name: str) -> None:
    """Check an exclude list: a list of distinct DCP keys, ``"train_state"`` only in the pair."""
    if not isinstance(keys, list):
        raise ValueError(f"{name} must be a list (got {keys!r})")
    if any(k not in ("model", "optimizer", "train_state") for k in keys):
        raise ValueError(
            f"{name} accepts only 'model', 'optimizer' and/or 'train_state' (got {keys!r})"
        )
    if len(set(keys)) != len(keys):
        raise ValueError(f"{name} repeats a key (got {keys!r})")
    if "train_state" in keys and set(keys) != WEIGHTS_ONLY_EXCLUDE:
        raise ValueError(
            f"{name} with 'train_state' must be ['optimizer', 'train_state']: a weights-only "
            f"warm start loads the model alone (got {keys!r})"
        )


@dataclass
class CheckpointConfig:
    """Checkpointing settings.

    ``wait_timeout_sec`` bounds each wait for an async save's background write; a write
    still running when it runs out fails the save on every rank (see
    ``AsyncCheckpointer.wait``). ``None``, the default, waits as long as the write takes. It
    needs an async ``async_mode``, since a synchronous save has no background write. Keep
    it below ``distributed.nccl_timeout_sec``, the timeout of the agreement that follows
    each wait; above it the agreement times out first, with gloo errors instead.

    ``resume_path`` names a complete checkpoint step directory, such as ``/runs/a/step_150``,
    that a new run continues exactly, writing its own checkpoints to ``dir``: the load and its
    checks are those of an auto-resume of that checkpoint, while the run's tracking runs are
    its own. It is used only while ``dir`` holds no checkpoint, as ``load_path`` is; later
    starts auto-resume the run's own checkpoints, which record the source as ``resumed_from``
    (see ``restore_checkpoint``). It excludes ``load_path`` and ``exclude_from_loading``.

    ``ignore_rank_state_mismatch`` lets an exact resume (an auto-resume, or a start from
    ``resume_path``) go on when the world size or data-parallel layout that saved the
    checkpoint's per-rank state changed, keeping the data position where every rank's loader
    can place it. A resume it lets through whose data position cannot carry over is refused,
    unless ``allow_data_restart`` lets it start the data at its first sample while the model,
    optimizer and schedule continue. Nothing else reads ``allow_data_restart``, so it needs
    ``ignore_rank_state_mismatch``.
    """

    dir: str = "checkpoints"
    interval: int = 1000
    dyn_ckpt_window: DynamicCheckpointWindow | None = None
    async_mode: AsyncCheckpointMode = AsyncCheckpointMode.disabled
    wait_timeout_sec: float | None = None
    keep_last_n: int = 3
    load_path: str | None = None
    resume_path: str | None = None
    export_dtype: ExportDtype = "bfloat16"
    exclude_from_loading: list[str] = field(default_factory=list)
    ignore_freeze_mismatch: bool = False
    ignore_rank_state_mismatch: bool = False
    allow_data_restart: bool = False
    ignore_plugins_mismatch: bool = False
    ignore_extra_model_tensors: bool = False

    def __post_init__(self) -> None:
        if self.interval <= 0:
            raise ValueError("interval must be positive")
        if self.async_mode not in AsyncCheckpointMode:
            raise ValueError(
                "checkpoint.async_mode must be one of "
                f"{[mode.value for mode in AsyncCheckpointMode]} (got {self.async_mode!r})"
            )
        if self.export_dtype not in get_args(ExportDtype):
            raise ValueError(
                f"checkpoint.export_dtype must be one of {list(get_args(ExportDtype))} "
                f"(got {self.export_dtype!r})"
            )
        if self.wait_timeout_sec is not None:
            if not 0 < self.wait_timeout_sec < math.inf:
                raise ValueError(
                    "wait_timeout_sec must be a finite number of seconds > 0, or unset to wait "
                    f"as long as the write takes (got {self.wait_timeout_sec!r})"
                )
            if self.async_mode == AsyncCheckpointMode.disabled:
                raise ValueError(
                    "wait_timeout_sec bounds the wait for an async save's background write, and "
                    "async_mode='disabled' writes every save synchronously, so nothing would read "
                    "it. Set async_mode to 'async' or 'async_with_pinned_mem', or leave "
                    "wait_timeout_sec unset."
                )
        if self.allow_data_restart and not self.ignore_rank_state_mismatch:
            raise ValueError(
                "checkpoint.allow_data_restart lets a resume that "
                "checkpoint.ignore_rank_state_mismatch lets through start the data at its first "
                "sample where the saved position does not carry over, and without that flag no "
                "resume reads it. Set checkpoint.ignore_rank_state_mismatch = true as well, or "
                "leave allow_data_restart unset."
            )
        validate_exclude_keys(self.exclude_from_loading, "exclude_from_loading")
        if self.resume_path and self.load_path:
            raise ValueError(
                f"checkpoint.resume_path = {self.resume_path!r} and checkpoint.load_path = "
                f"{self.load_path!r} are both set, but a new run starts from one checkpoint. "
                "Set resume_path to continue it exactly, with its step, schedule, data position "
                "and RNG streams, or load_path to warm start from it; clear the other, on the "
                "command line with --checkpoint.load_path= or --checkpoint.resume_path=."
            )
        if self.resume_path and self.exclude_from_loading:
            raise ValueError(
                f"checkpoint.resume_path = {self.resume_path!r} continues that checkpoint "
                "exactly, so it loads all of it, but checkpoint.exclude_from_loading = "
                f"{self.exclude_from_loading!r} would skip part of it. Clear "
                "exclude_from_loading (--checkpoint.exclude_from_loading=[]), or set "
                "checkpoint.load_path in place of resume_path for a warm start that skips it."
            )

    def should_save(self, step: int) -> bool:
        """Whether to write a checkpoint at ``step``.

        Inside ``dyn_ckpt_window``: the registered strategy decides (default
        ``"power2"`` saves at ``start`` and each ``start + 2^k`` while
        ``<= stop``). Outside the window: every ``interval`` steps. Dynamic
        milestones are exempt from ``keep_last_n`` (see
        ``CheckpointManager._cleanup``).
        """
        w = self.dyn_ckpt_window
        if w is not None and w.start <= step <= w.stop:
            return w.is_milestone(step)
        return step % self.interval == 0

    def is_dynamic_milestone(self, step: int) -> bool:
        """True if ``step`` is a milestone of the configured ``dyn_ckpt_window``.

        ``CheckpointManager._cleanup`` excludes these from ``keep_last_n`` so
        the dense early-window checkpoints survive a finite retention.
        """
        return self.dyn_ckpt_window is not None and self.dyn_ckpt_window.is_milestone(step)
