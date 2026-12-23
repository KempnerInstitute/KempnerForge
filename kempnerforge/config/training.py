"""Training configuration."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, get_args

if TYPE_CHECKING:
    import torch

FP32_CROSS_ENTROPY_LOSSES = ("cross_entropy", "chunked_cross_entropy")

NaNAction = Literal["warn", "skip", "raise"]
"""What ``NaNDetector`` does on a step whose loss or gradient norm is NaN/Inf."""

ComputePrecision = Literal["bf16", "fp16", "fp32", "fp8"]
"""The values of ``train.compute_precision``; ``"fp16"`` is listed only to be rejected."""

FP8_DIM_MULTIPLE = 16
"""``torch._scaled_mm`` needs both dimensions of an FP8 weight to be multiples of this."""

_FP16_UNSUPPORTED = (
    "train.compute_precision='fp16' is not supported: it would train in pure fp16 "
    "with no loss scaling, so small gradients underflow to zero. Use 'bf16', or "
    "'fp32' on GPUs without bf16."
)

_SUPPORTED_COMPUTE_PRECISIONS = tuple(p for p in get_args(ComputePrecision) if p != "fp16")


class ActivationCheckpointing(StrEnum):
    none = "none"
    full = "full"
    selective = "selective"


_ACTIVATION_CHECKPOINTING_MODES = tuple(mode.value for mode in ActivationCheckpointing)


@dataclass
class TrainConfig:
    """Training hyperparameters.

    ``compute_precision`` is the precision training runs in, not a mixed-precision mode.
    The parameters, their gradients and the optimizer state are kept in :attr:`param_dtype`:
    bf16 for ``"bf16"`` and for ``"fp8"``, whose FP8 is a compute mode only, and fp32 for
    ``"fp32"``. ``fp32_master_weights`` keeps them in fp32 instead (:attr:`master_dtype`).
    ``"fp16"`` stays in its ``Literal`` only so the config loader passes it on to
    ``__post_init__``, which rejects it with the reason; without it the loader would fail
    first with a generic Literal error.

    ``mixed_precision`` is the deprecated old name of ``compute_precision``. A TOML, the
    command line and any table the config loader builds a config from still take it, with
    a ``FutureWarning``, and refuse a table that sets both names to different values. The
    read-only :attr:`mixed_precision` property returns ``compute_precision``; the
    constructor takes only the new name.

    ``nan_action`` and ``nan_max_consecutive`` set the training loop's ``NaNDetector``:
    its response to a NaN/Inf step, and how many in a row stop the loop.
    ``nan_max_rollbacks`` lets the loop roll back that many times instead of stopping:
    to the ``nan_rollback_depth``-th newest checkpoint in ``checkpoint.dir`` that no
    shutdown saved inside a run of NaN steps, with the base learning rates multiplied by
    ``nan_rollback_lr_factor`` at each rollback. The default of 0 never rolls back.

    ``grad_reduce_dtype`` is the dtype FSDP2 reduces gradients in (reduce-scatter and, with
    replicas, all-reduce) for every unit the training build wraps with the language model's
    policy: the transformer, and on a VLM the adapter. ``"fp32"`` is the default; ``"bf16"``
    halves the reduce traffic and rounds each rank's gradient to bf16 before the sum. With
    ``"bf16"`` and ``grad_accum_steps > 1`` every micro-step is reduced, one reduce-scatter
    per micro-step instead of one per step, and FSDP2 adds each reduced gradient into the
    sharded gradient, so the running sum is kept in ``master_dtype`` and never in bf16.
    ``"fp32"`` keeps one reduce per step, at the last micro-step, with the running sum held
    unsharded in fp32. Neither changes the stored parameter dtype or the dtype gradients
    are stepped in (``master_dtype``); a VLM's vision encoder takes
    ``vision_encoder.grad_reduce_dtype`` instead. ``JobConfig.validate`` refuses ``"bf16"``
    on a run FSDP2 does not wrap (one GPU, a pp-only mesh), since nothing would be reduced.

    ``shutdown_timeout_sec`` bounds a rank's shutdown with a forced exit; ``0`` disables it,
    and left unset a ``SIGTERM``'s fits the launch script's signal lead (see
    ``kempnerforge.resilience.signal_handler.resolve_shutdown_timeouts``).

    ``global_batch_size`` is the number of sequences each optimizer step trains on, over all
    data-parallel ranks. Unset, the default, ``grad_accum_steps`` is used as set and the global
    batch is ``batch_size * grad_accum_steps`` times the data-parallel size. Set, it must be a
    positive multiple of ``batch_size``, and once the device mesh exists the training setup
    derives ``grad_accum_steps`` from it, as ``global_batch_size / (data-parallel size *
    batch_size)``, which must be a whole number (see
    ``kempnerforge.training.runtime.resolve_global_batch``), so a run resumed on another
    data-parallel size keeps its global batch. ``grad_accum_steps`` left at its default of 1
    takes the derived value; any other value must equal it. ``JobConfig`` refuses it under
    pipeline parallelism, where ``grad_accum_steps`` is the schedule's microbatch count.
    """

    batch_size: int = 8
    seq_len: int = 2048
    max_steps: int = 100000
    grad_accum_steps: int = 1
    global_batch_size: int | None = None
    grad_clip_norm: float = 1.0
    seed: int = 42
    data_seed: int | None = None
    compile_model: bool = True
    compute_precision: ComputePrecision = "bf16"
    fp32_master_weights: bool = False
    tf32: bool = False
    grad_reduce_dtype: Literal["fp32", "bf16"] = "fp32"
    activation_checkpointing: ActivationCheckpointing = ActivationCheckpointing.none
    loss_fn: str = "cross_entropy"
    z_loss_weight: float = 0.0
    ce_chunk_size: int = 0
    fp32_cross_entropy: bool = False
    shutdown_timeout_sec: float | None = None
    nccl_health_check_interval: int = 0
    nan_action: NaNAction = "warn"
    nan_max_consecutive: int = 10
    nan_max_rollbacks: int = 0
    nan_rollback_depth: int = 1
    nan_rollback_lr_factor: float = 0.5

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if self.grad_accum_steps <= 0:
            raise ValueError("grad_accum_steps must be positive")
        if self.global_batch_size is not None:
            self._check_global_batch_size(self.global_batch_size)
        if self.grad_clip_norm <= 0:
            raise ValueError("grad_clip_norm must be positive")
        self._check_compute_precision()
        if self.activation_checkpointing not in _ACTIVATION_CHECKPOINTING_MODES:
            raise ValueError(
                "train.activation_checkpointing must be one of "
                f"{list(_ACTIVATION_CHECKPOINTING_MODES)} (got {self.activation_checkpointing!r})"
            )
        if self.fp32_master_weights and self.compute_precision == "fp32":
            raise ValueError(
                "train.fp32_master_weights has no effect with compute_precision='fp32': the "
                "weights are already fp32. Use it with 'bf16' or 'fp8', or turn it off."
            )
        if self.grad_reduce_dtype not in ("fp32", "bf16"):
            raise ValueError(
                "train.grad_reduce_dtype must be one of ['fp32', 'bf16'] "
                f"(got {self.grad_reduce_dtype!r})"
            )
        if self.fp32_cross_entropy and self.loss_fn not in FP32_CROSS_ENTROPY_LOSSES:
            raise ValueError(
                f"train.fp32_cross_entropy applies to {', '.join(FP32_CROSS_ENTROPY_LOSSES)}, "
                f"not loss_fn={self.loss_fn!r}"
            )
        if self.nan_action not in get_args(NaNAction):
            raise ValueError(
                f"nan_action must be one of {', '.join(get_args(NaNAction))} "
                f"(got {self.nan_action!r})"
            )
        if self.nan_max_consecutive <= 0:
            raise ValueError("nan_max_consecutive must be positive")
        if self.nan_max_rollbacks < 0:
            raise ValueError(
                "nan_max_rollbacks must be >= 0, where 0 stops at nan_max_consecutive "
                f"without rolling back (got {self.nan_max_rollbacks!r})"
            )
        if self.nan_rollback_depth <= 0:
            raise ValueError(
                "nan_rollback_depth must be positive: 1 rolls back to the newest checkpoint, "
                f"2 to the one before it (got {self.nan_rollback_depth!r})"
            )
        if not 0 < self.nan_rollback_lr_factor <= 1:
            raise ValueError(
                "nan_rollback_lr_factor must be in (0, 1], where 1 rolls back without lowering "
                f"the learning rate (got {self.nan_rollback_lr_factor!r})"
            )
        if self.nan_max_rollbacks and self.nan_action == "raise":
            raise ValueError(
                "train.nan_max_rollbacks has no effect with nan_action='raise': the first "
                "NaN/Inf step raises before any rollback. Use 'warn' or 'skip', or set "
                "nan_max_rollbacks to 0."
            )
        if self.shutdown_timeout_sec is not None and not 0 <= self.shutdown_timeout_sec < math.inf:
            raise ValueError(
                "shutdown_timeout_sec must be a finite number of seconds >= 0, where 0 disables "
                f"the forced exit, or unset (got {self.shutdown_timeout_sec!r})"
            )

    def _check_global_batch_size(self, global_batch_size: int) -> None:
        """Refuse a ``global_batch_size`` that no data-parallel size can resolve.

        Every data-parallel rank runs whole micro-batches of ``batch_size`` sequences, so the
        global batch is a multiple of ``batch_size`` at any data-parallel size. The rest of
        the division, by the data-parallel size, waits for the device mesh (see
        ``kempnerforge.training.runtime.resolve_grad_accum_steps``).

        Raises:
            ValueError: It is not positive, or not a multiple of ``batch_size``, naming both
                and the nearest multiples.
        """
        if global_batch_size <= 0:
            raise ValueError(
                "train.global_batch_size must be a positive number of sequences, or unset "
                f"(got {global_batch_size!r})"
            )
        if global_batch_size % self.batch_size:
            lower = global_batch_size // self.batch_size * self.batch_size
            nearest = [m for m in (lower, lower + self.batch_size) if m > 0]
            raise ValueError(
                f"train.global_batch_size ({global_batch_size}) must be a multiple of "
                f"train.batch_size ({self.batch_size}): every data-parallel rank runs whole "
                f"micro-batches of {self.batch_size} sequences, so no data-parallel size gives "
                "a whole number of micro-batches. Set train.global_batch_size to a multiple of "
                f"{self.batch_size}, such as {' or '.join(map(str, nearest))}, or change "
                "train.batch_size to a divisor of it."
            )

    def _check_compute_precision(self) -> None:
        """Refuse a ``compute_precision`` that training cannot run in.

        Raises:
            ValueError: It is ``"fp16"``, with the reason, or not one of ``"bf16"``,
                ``"fp32"`` and ``"fp8"``, with those values.
        """
        if self.compute_precision == "fp16":
            raise ValueError(_FP16_UNSUPPORTED)
        if self.compute_precision not in _SUPPORTED_COMPUTE_PRECISIONS:
            raise ValueError(
                f"train.compute_precision must be one of {list(_SUPPORTED_COMPUTE_PRECISIONS)} "
                f"(got {self.compute_precision!r})"
            )

    @property
    def mixed_precision(self) -> ComputePrecision:
        """Deprecated, read-only alias of :attr:`compute_precision`.

        Reading it emits a ``DeprecationWarning``.
        """
        warnings.warn(
            "TrainConfig.mixed_precision is deprecated; use compute_precision",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.compute_precision

    @property
    def param_dtype(self) -> torch.dtype:
        """Resolve compute_precision to the compute dtype, also the master weight dtype by default.

        FP8 resolves to bf16 -- FP8 is a compute mode, not a storage dtype. The storage
        dtype is :attr:`master_dtype`, which is fp32 with ``fp32_master_weights``.
        A config switched after construction to ``"fp16"``, or to a value that is not
        one of ``"bf16"``, ``"fp32"`` and ``"fp8"``, skips ``__post_init__``, so it
        raises the same ``ValueError`` here.
        """
        import torch

        self._check_compute_precision()
        _DTYPE_MAP = {
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
            "fp8": torch.bfloat16,
        }
        return _DTYPE_MAP[self.compute_precision]

    @property
    def master_dtype(self) -> torch.dtype:
        """Dtype the parameters, their gradients and the optimizer state are kept in."""
        import torch

        return torch.float32 if self.fp32_master_weights else self.param_dtype

    @property
    def reduce_dtype(self) -> torch.dtype:
        """Dtype FSDP2 reduces the transformer's and adapter's gradients in."""
        import torch

        return {"fp32": torch.float32, "bf16": torch.bfloat16}[self.grad_reduce_dtype]

    @property
    def reduces_every_micro_step(self) -> bool:
        """Whether the transformer's FSDP2 units reduce every micro-step, as a pipeline stage."""
        return self.grad_reduce_dtype == "bf16"

    @property
    def is_fp8(self) -> bool:
        """Whether training computes in FP8."""
        return self.compute_precision == "fp8"

    @property
    def effective_data_seed(self) -> int:
        """Seed for data shuffling / batch composition.

        Falls back to ``seed`` when ``data_seed`` is unset, so existing configs
        reproduce their current trajectory. Kept independent from ``seed``
        (parameter init) so stability studies can vary batch order while holding
        initialization fixed. Must stay identical across data-parallel ranks so
        the global shuffle is consistent before rank partitioning.
        """
        return self.data_seed if self.data_seed is not None else self.seed
