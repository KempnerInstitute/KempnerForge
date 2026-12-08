"""Optimizer construction for KempnerForge.

Builds optimizers with per-parameter-group settings:
  - AdamW: standard Adam with decoupled weight decay
  - Muon: momentum with orthogonalized updates via Newton-Schulz iteration.
    Applies Muon to hidden nn.Linear weights, AdamW to the rest (embeddings,
    output head, norms, biases).
  - Lion: sign-based momentum update (half the optimizer memory of AdamW)
  - Schedule-Free AdamW: eliminates LR schedule by averaging iterates

All optimizers:
  - Weight decay follows optimizer.weight_decay_scope: by default every parameter
    with ndim > 1 and no "bias" in its name is decayed, and "all" decays every
    parameter
  - optimizer.lr_multipliers gives each listed module its own groups, at lr
    times the module's multiplier
  - Fused kernel when available (PyTorch 2.x, AdamW only)
"""

from __future__ import annotations

import contextlib
import fnmatch
import functools
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, ClassVar

import torch
from torch.distributed._composable.fsdp import FSDPModule

from kempnerforge.checkpoint.expert_layout import state_dict_name
from kempnerforge.config.optimizer import (
    MUON_ADJUST_LR_MODES,
    MUON_NS_DTYPES,
    MUON_ORTHOGONALIZE_MODES,
)
from kempnerforge.config.registry import registry
from kempnerforge.config.schema import OptimizerConfig
from kempnerforge.model.moe import MoEMLP
from kempnerforge.training.orthogonalize import holds_whole_matrices, orthogonalize_exact

logger = logging.getLogger(__name__)


@registry.register_optimizer("adamw")
def _build_adamw(
    param_groups: list[dict],
    config: OptimizerConfig,
    model: torch.nn.Module,
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        param_groups,
        lr=config.lr,
        betas=config.betas,
        eps=config.eps,
        fused=config.fused and torch.cuda.is_available(),
    )


class Lion(torch.optim.Optimizer):
    """Lion optimizer (Chen et al., 2023): Evolved Sign Momentum.

    Uses sign-based updates with momentum interpolation.  Only maintains
    one momentum buffer (vs two for AdamW), halving optimizer memory.

    Update rule::

        update = sign(beta1 * m + (1 - beta1) * grad)
        m = beta2 * m + (1 - beta2) * grad
        p = p * (1 - lr * wd) - lr * update

    Args:
        params: Parameters or parameter groups.
        lr: Learning rate (typically 3-10x smaller than AdamW).
        betas: ``(beta1, beta2)`` for update interpolation and momentum.
        weight_decay: Decoupled weight decay coefficient.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p.data)

                m = state["exp_avg"]

                update = (m.mul(beta1) + grad.mul(1 - beta1)).sign_()

                if wd > 0:
                    p.data.mul_(1 - lr * wd)

                p.data.add_(update, alpha=-lr)

                m.mul_(beta2).add_(grad, alpha=1 - beta2)

        return loss


@registry.register_optimizer("lion")
def _build_lion(
    param_groups: list[dict],
    config: OptimizerConfig,
    model: torch.nn.Module,
) -> torch.optim.Optimizer:
    return Lion(
        param_groups,
        lr=config.lr,
        betas=config.betas,
    )


class ScheduleFreeAdamW(torch.optim.Optimizer):
    """Schedule-Free AdamW (Defazio & Mishchenko, 2024).

    Eliminates the need for an LR schedule by maintaining an iterate ``z``
    and a running average ``x``.  Parameters are set to the interpolated
    point ``y = (1 - beta1) * z + beta1 * x`` for gradient computation.

    Each parameter's ``step`` counts the steps it had a gradient in, and its warmup,
    second-moment bias correction and average all run on that count, so a parameter
    whose first gradient comes late starts as a fresh one does. The count is optimizer
    state, which ``get_optimizer_state_dict`` keeps, so a checkpoint resumes it.

    Use with ``scheduler.name = "none"`` — no LR schedule is needed.

    Args:
        params: Parameters or parameter groups.
        lr: Learning rate (constant — no schedule needed).
        betas: ``(beta1, beta2)`` for interpolation and second moment.
        eps: Denominator term for numerical stability.
        weight_decay: Decoupled weight decay.
        warmup_steps: Linear warmup steps (internal to the optimizer).
    """

    def __init__(
        self,
        params,
        lr: float = 0.025,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        warmup_steps: int = 0,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.warmup_steps = warmup_steps

    def load_state_dict(self, state_dict: dict) -> None:
        """Load ``state_dict``, also one saved before each parameter kept its own ``step``.

        Such a state carries one optimizer-wide count as ``_k``, which every parameter with
        state resumes from, and its warmup as ``_warmup_steps``.
        """
        state_dict = dict(state_dict)
        legacy_k = state_dict.pop("_k", None)
        self.warmup_steps = state_dict.pop("_warmup_steps", self.warmup_steps)
        super().load_state_dict(state_dict)
        if legacy_k is not None:
            for state in self.state.values():
                if state and "step" not in state:
                    state["step"] = torch.tensor(float(legacy_k), dtype=torch.float32)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state["step"] = torch.tensor(0.0, dtype=torch.float32)
                    state["z"] = p.data.clone()
                    state["v"] = torch.zeros_like(p.data)
                    state["weight_sum"] = 0.0

                state["step"] += 1
                k = state["step"].item()
                warmup = min(1.0, k / self.warmup_steps) if self.warmup_steps > 0 else 1.0
                lr = group["lr"] * warmup
                weight = lr * (1 - beta1)

                z = state["z"]
                v = state["v"]

                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                bc2 = 1 - beta2**k
                denom = (v / bc2).sqrt().add_(eps)

                z.addcdiv_(grad, denom, value=-lr)

                if wd > 0:
                    z.mul_(1 - lr * wd)

                state["weight_sum"] += weight
                ck = weight / state["weight_sum"] if state["weight_sum"] > 0 else 0.0

                if "x" not in state:
                    state["x"] = z.clone()
                else:
                    state["x"].lerp_(z, ck)

                p.data.copy_(z).lerp_(state["x"], beta1)

        return loss

    def eval_params(self) -> None:
        """Set parameters to the evaluation point (running average).

        Call before validation/inference for best results.
        Call :meth:`train_params` afterward to resume training.
        """
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state.get(p)
                if state and "x" in state:
                    p.data.copy_(state["x"])

    def train_params(self) -> None:
        """Restore parameters to the training point (interpolated y), bit for bit.

        Call after :meth:`eval_params` to resume training. A parameter without state
        stays as it is, and no state is created for it.
        """
        for group in self.param_groups:
            beta1 = group["betas"][0]
            for p in group["params"]:
                state = self.state.get(p)
                if state and "z" in state and "x" in state:
                    p.data.copy_(state["z"]).lerp_(state["x"], beta1)


def _reshard(model: torch.nn.Module | None) -> None:
    """Reshard every FSDP2 unit in ``model``, so its next forward gathers the shards anew."""
    if model is None:
        return
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.reshard()


@contextlib.contextmanager
def evaluation_point(
    optimizer: torch.optim.Optimizer, model: torch.nn.Module | None = None
) -> Iterator[None]:
    """Hold the parameters at ``optimizer``'s evaluation point inside the block.

    An optimizer that evaluates at another point than it trains at, as
    :class:`ScheduleFreeAdamW` does, has ``eval_params`` and ``train_params``: the block
    runs between them, and the parameters leave it at the training point again, bit for
    bit, also when the swap or the block raises. Any other optimizer leaves them as they
    are.

    The swap writes the sharded parameters. An FSDP2 unit that does not reshard after its
    forward (``reshard_after_forward`` False or an int, or the root under the default
    None) stays gathered after a forward in the block, holding ``x``, and the next
    training forward would reuse it. So pass ``model`` whenever the block runs a forward:
    every FSDP2 unit in it is resharded before the swap in and after the swap back, and
    each forward gathers the point it should see. Resharding a resharded unit does nothing.
    """
    to_eval = getattr(optimizer, "eval_params", None)
    to_train = getattr(optimizer, "train_params", None)
    if to_eval is None or to_train is None:
        yield
        return
    _reshard(model)
    try:
        to_eval()
        yield
    finally:
        to_train()
        _reshard(model)


@registry.register_optimizer("schedule_free_adamw")
def _build_schedule_free_adamw(
    param_groups: list[dict],
    config: OptimizerConfig,
    model: torch.nn.Module,
) -> torch.optim.Optimizer:
    return ScheduleFreeAdamW(
        param_groups,
        lr=config.lr,
        betas=config.betas,
        eps=config.eps,
        warmup_steps=config.schedule_free_warmup_steps,
    )


def _newton_schulz(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate orthogonal projection via Newton-Schulz iteration.

    Given a matrix G, computes the nearest orthogonal matrix U such that
    U^T U ≈ I. This is used to orthogonalize the momentum update in Muon.

    Uses a degree-5 polynomial iteration:
      A = X @ X^T
      B = b*A + c*A@A
      X = a*X + B@X

    Coefficients (a, b, c) are from Zhu & Jordan (2024), optimized for
    convergence in 5 steps from a spectrally-normalized starting point.

    Cost: ~15 FLOPs per parameter per step — negligible vs forward/backward.
    A tall G is iterated as G^T, so ``A`` is min(rows, cols) square.
    """
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315

    X = G / (G.norm() + 1e-7)
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T

    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X

    return X.T if tall else X


_NS_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def _orthogonalize_matrix(
    matrix: torch.Tensor, steps: int, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Newton-Schulz iterated in ``dtype``, returned in ``matrix``'s dtype."""
    return _newton_schulz(matrix.to(dtype), steps=steps).to(matrix.dtype)


def _orthogonalize_slices(
    stack: torch.Tensor, newton_schulz: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """``newton_schulz`` of each matrix ``stack[i]`` of a 3-D ``stack``, stacked alike."""
    out = torch.empty_like(stack)
    for index, matrix in enumerate(stack):
        out[index] = newton_schulz(matrix)
    return out


def _muon_update_scale(adjust_lr: str, rows: int, cols: int) -> float:
    """Factor on Muon's orthogonalized update for a ``rows`` x ``cols`` matrix."""
    if adjust_lr == "match_rms_adamw":
        return 0.2 * max(rows, cols) ** 0.5
    if adjust_lr == "spectral_unclamped":
        return (rows / cols) ** 0.5
    return max(1, rows / cols) ** 0.5


def _get_local_tensor(t: torch.Tensor) -> torch.Tensor:
    """Extract the local (non-DTensor) tensor from a possibly-sharded parameter.

    FSDP2 wraps parameters as DTensors. The optimizer needs to operate on
    the underlying local shard directly to avoid DTensor/Tensor mixing errors
    (e.g. 'aten.add_.Tensor got mixed torch.Tensor and DTensor').
    """
    try:
        from torch.distributed._tensor import DTensor

        if isinstance(t, DTensor):
            return t.to_local()
    except ImportError:
        pass
    return t


class Muon(torch.optim.Optimizer):
    """Muon optimizer: Momentum with Orthogonalized Updates.

    For 2D+ weight matrices: maintains momentum, then orthogonalizes the
    update direction via Newton-Schulz iteration. This keeps update
    directions independent of parameter scale.

    For the rest (embeddings, the output head, norms, biases): uses
    standard AdamW.

    FSDP2 note: with ``orthogonalize="local"``, the default, Newton-Schulz
    runs on each rank's shard of a weight on its own. That approximates the
    full-matrix update, and the gap changes with the shard count and the
    matrix. Split by rows into 2, 4 and 8 shards, as FSDP2 splits a weight,
    1024x512, 512x1024 and 1024x1024 Gaussian matrices get local updates with
    a cosine similarity of 0.84 to 0.94 to the full-matrix update and 0.80 to
    1.05 times its RMS. With singular values that fall geometrically over
    three decades, the cosine similarity drops to 0.62 to 0.91, at 0.97 to
    1.21 times the RMS. ``orthogonalize="exact"`` gives the full-matrix update.

    A param group with ``batched`` set holds 3-D weights, each a stack of ``(in, out)``
    matrices along its first dim, as a packed MoE layer stores its experts. Newton-Schulz runs
    on each matrix, and the update scale takes it as ``out`` rows by ``in`` columns, the shape
    of the ``nn.Linear`` weight it stands for. FSDP2 and expert parallelism split such a
    weight along its first dim, so every rank holds whole matrices and the update is the
    full-matrix one under either ``orthogonalize``; ``"exact"`` refuses a layout that splits a
    matrix.

    The AdamW fallback follows Muon's schedule: each step sets every AdamW
    group's rate to its base rate, its own ``lr`` or else ``adam_lr``, times
    the ratio of Muon's first group's current rate to that group's base rate.
    Without ``adam_lr`` the fallback's base rates are Muon's, and that group's
    base rate is the one it was built with. With ``adam_lr`` it is the peak a
    scheduler runs the group from, its ``initial_lr``, when one set it, so a
    load that restores a schedule saved under another ``lr`` keeps ``adam_lr``.

    Args:
        muon_params: Parameter groups for Muon (the hidden ``nn.Linear`` weights, and in
            groups with ``batched`` set, packed expert weights).
        adam_params: Parameter groups for AdamW fallback (every other parameter).
        lr: Learning rate for Muon.
        momentum: Momentum coefficient (default 0.95).
        weight_decay: Decoupled weight decay of every param group, Muon's or the AdamW
            fallback's, that sets no ``weight_decay`` of its own.
        adam_betas: Betas for the AdamW fallback.
        adam_eps: Epsilon for the AdamW fallback.
        ns_steps: Newton-Schulz iteration steps (default 5).
        adam_lr: Learning rate for AdamW fallback. None = same as lr.
        nesterov: Feed Newton-Schulz the Nesterov look-ahead instead of the momentum buffer.
        adjust_lr: Update scale: "original" sqrt(max(1, rows/cols)), "match_rms_adamw"
            0.2 * sqrt(max(rows, cols)), or "spectral_unclamped" sqrt(rows/cols).
        orthogonalize: "local" runs Newton-Schulz on each rank's shard, "exact" on the full
            matrix.
        ns_dtype: "fp32" or "bf16", the dtype Newton-Schulz iterates in. With "bf16" each
            update is cast to bf16 before it is orthogonalized, so "exact" also gathers and
            scatters bf16 shards, and the result is cast back to the update's dtype before
            it is scaled and applied.
        adam_fused: Whether the AdamW fallback runs PyTorch's fused kernel; False runs its
            single-tensor loop. None fuses it when CUDA is available.

    Raises:
        ValueError: A setting is not one of its values, or a ``batched`` group holds a weight
            that is not 3-D.
    """

    LEGACY_GROUP_DEFAULTS: ClassVar[dict[str, Any]] = {
        "orthogonalize": "local",
        "nesterov": False,
        "adjust_lr": "original",
        "ns_dtype": "fp32",
    }

    def __init__(
        self,
        muon_params: list[dict],
        adam_params: list[dict],
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        ns_steps: int = 5,
        adam_lr: float | None = None,
        nesterov: bool = False,
        adjust_lr: str = "original",
        orthogonalize: str = "local",
        ns_dtype: str = "fp32",
        adam_fused: bool | None = None,
    ):
        if adjust_lr not in MUON_ADJUST_LR_MODES:
            raise ValueError(f"adjust_lr must be one of {MUON_ADJUST_LR_MODES}, got {adjust_lr!r}")
        if orthogonalize not in MUON_ORTHOGONALIZE_MODES:
            raise ValueError(
                f"orthogonalize must be one of {MUON_ORTHOGONALIZE_MODES}, got {orthogonalize!r}"
            )
        if ns_dtype not in MUON_NS_DTYPES:
            raise ValueError(f"ns_dtype must be one of {MUON_NS_DTYPES}, got {ns_dtype!r}")
        self._adam_lr_given = adam_lr is not None
        adam_lr = adam_lr if adam_lr is not None else lr
        self._initial_lr = lr
        self._initial_adam_lr = adam_lr
        self._lead_group_lr: float | None = muon_params[0].get("lr") if muon_params else None
        self._adam_group_lrs: list[float | None] = [group.get("lr") for group in adam_params]

        self._adam = (
            torch.optim.AdamW(
                adam_params,
                lr=adam_lr,
                betas=adam_betas,
                eps=adam_eps,
                weight_decay=weight_decay,
                fused=torch.cuda.is_available() if adam_fused is None else adam_fused,
            )
            if any(len(g["params"]) > 0 for g in adam_params)
            else None
        )

        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            nesterov=nesterov,
            adjust_lr=adjust_lr,
            orthogonalize=orthogonalize,
            ns_dtype=ns_dtype,
        )
        super().__init__(muon_params, defaults)
        unstacked = [
            tuple(p.shape)
            for group in self.param_groups
            if group.get("batched", False)
            for p in group["params"]
            if p.ndim != 3
        ]
        if unstacked:
            raise ValueError(
                f"a batched param group holds 3-D stacks of matrices, not weights of shapes "
                f"{unstacked}"
            )

    @property
    def inner_optimizers(self) -> tuple[torch.optim.Optimizer, ...]:
        """Optimizers holding parameters that Muon's own ``param_groups`` do not list."""
        return (self._adam,) if self._adam is not None else ()

    def state_dict(self) -> dict:
        """Include internal AdamW state in the plain ``state_dict()``, and the base rates the
        fallback follows Muon's schedule from when a param group has a rate of its own."""
        sd = super().state_dict()
        if self._adam is not None:
            sd["_adam_state"] = self._adam.state_dict()
        sd["_initial_lr"] = self._initial_lr
        sd["_initial_adam_lr"] = self._initial_adam_lr
        if self._lead_group_lr is not None or any(lr is not None for lr in self._adam_group_lrs):
            sd["_lead_group_lr"] = self._lead_group_lr
            sd["_adam_group_lrs"] = list(self._adam_group_lrs)
        return sd

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore internal AdamW state from checkpoint.

        A state without the fallback's base rates keeps this optimizer's own, and so does one
        whose rates do not number one per AdamW fallback group, with a warning.
        """
        adam_state = state_dict.pop("_adam_state", None)
        self._initial_lr = state_dict.pop("_initial_lr", self._initial_lr)
        self._initial_adam_lr = state_dict.pop("_initial_adam_lr", self._initial_adam_lr)
        lead_group_lr = state_dict.pop("_lead_group_lr", self._lead_group_lr)
        adam_group_lrs = state_dict.pop("_adam_group_lrs", self._adam_group_lrs)
        if isinstance(adam_group_lrs, list | tuple) and len(adam_group_lrs) == len(
            self._adam_group_lrs
        ):
            self._lead_group_lr = lead_group_lr
            self._adam_group_lrs = list(adam_group_lrs)
        else:
            logger.warning(
                f"The Muon state gives the AdamW fallback the base rates {adam_group_lrs!r}, not "
                f"one per fallback param group ({len(self._adam_group_lrs)}); keeping this "
                f"optimizer's own, {self._adam_group_lrs}"
            )
        super().load_state_dict(state_dict)
        if adam_state is not None and self._adam is not None:
            self._adam.load_state_dict(adam_state)

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Fill in the ``LEGACY_GROUP_DEFAULTS`` that a state saved before them lacks."""
        super().__setstate__(state)
        for group in self.param_groups:
            for key, value in self.LEGACY_GROUP_DEFAULTS.items():
                group.setdefault(key, value)

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Zero both Muon's own parameters and the inner AdamW's.

        Only the Muon half is registered with the base class, so the inherited
        ``zero_grad`` would leave every delegated parameter accumulating.
        """
        super().zero_grad(set_to_none=set_to_none)
        if self._adam is not None:
            self._adam.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            nesterov = group["nesterov"]
            adjust_lr = group["adjust_lr"]
            orthogonalize = group["orthogonalize"]
            ns_dtype = _NS_DTYPES[group["ns_dtype"]]
            batched = group.get("batched", False)

            params = [p for p in group["params"] if p.grad is not None]
            inputs = []
            for p in params:
                g_local = _get_local_tensor(p.grad)

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad)
                buf_local = _get_local_tensor(state["momentum_buffer"])
                buf_local.mul_(momentum).add_(g_local)
                inputs.append(g_local.add(buf_local, alpha=momentum) if nesterov else buf_local)

            matrices = inputs if batched else [x.flatten(1) for x in inputs]
            if ns_dtype != torch.float32:
                matrices = [matrix.to(ns_dtype) for matrix in matrices]
            newton_schulz = functools.partial(_orthogonalize_matrix, steps=ns_steps, dtype=ns_dtype)
            if batched:
                if orthogonalize == "exact":
                    split = [tuple(p.shape) for p in params if not holds_whole_matrices(p)]
                    if split:
                        raise RuntimeError(
                            "orthogonalize='exact' runs Newton-Schulz on the matrices of batched "
                            f"weights that each rank holds whole, but the weights of shapes "
                            f"{split} are split other than along their first dim"
                        )
                orthos = [_orthogonalize_slices(stack, newton_schulz) for stack in matrices]
            elif orthogonalize == "exact":
                orthos = orthogonalize_exact(params, matrices, newton_schulz)
            else:
                orthos = [newton_schulz(matrix) for matrix in matrices]

            for p, x, ortho in zip(params, inputs, orthos, strict=True):
                p_local = _get_local_tensor(p)
                update = ortho.view(x.shape).to(x.dtype)

                if batched:
                    m, n = x.shape[2], x.shape[1]
                elif orthogonalize == "exact":
                    m, n = p.shape[0], p.shape[1:].numel()
                else:
                    m, n = ortho.shape
                update.mul_(_muon_update_scale(adjust_lr, m, n))

                if wd > 0:
                    p_local.mul_(1 - lr * wd)

                p_local.add_(update, alpha=-lr)

        if self._adam is not None:
            for group, lr in zip(self._adam.param_groups, self._fallback_lrs(), strict=True):
                group["lr"] = lr
            self._adam.step()

        return loss

    def _fallback_lrs(self) -> list[float]:
        """The rate each AdamW fallback group steps at, from Muon's current schedule.

        With ``adam_lr`` given, the schedule's factor is taken from the peak a scheduler runs
        Muon's first group from, its ``initial_lr``, which ``restore_train_state`` sets to the
        restored peak, not from the rate this optimizer was built with.
        """
        assert self._adam is not None
        lead_lr = self._initial_lr if self._lead_group_lr is None else self._lead_group_lr
        if self._adam_lr_given:
            lead_lr = self.param_groups[0].get("initial_lr", lead_lr)
        if lead_lr <= 0:
            return [group["lr"] for group in self._adam.param_groups]
        scale = self.param_groups[0]["lr"] / lead_lr
        return [
            (self._initial_adam_lr if base_lr is None else base_lr) * scale
            for base_lr in self._adam_group_lrs
        ]


MUON_EXEMPT = ("always", "router")


def _muon_matrices(
    model: torch.nn.Module, *, routers: bool
) -> tuple[set[torch.Tensor], set[torch.Tensor]]:
    """Return the weights Muon orthogonalizes whole, and those it can take one expert at a time.

    The first set holds the ``nn.Linear`` weights. The second holds the packed
    ``(E, in, out)`` expert weights of every ``MoEMLP`` that packs its experts, which Muon
    takes with ``optimizer.muon_packed_experts``. A module that sets ``muon_exempt``, on its
    class or on itself, leaves every parameter it holds, its submodules' included, to the
    AdamW fallback: ``"always"``, as ``OutputHead`` sets, does so always, and ``"router"``,
    as the MoE routers set, unless ``routers``. ``None`` exempts nothing.

    Raises:
        ValueError: A module sets ``muon_exempt`` to another value.
    """
    adamw: set[torch.Tensor] = set()
    for name, module in model.named_modules():
        exempt = getattr(module, "muon_exempt", None)
        if exempt is not None and exempt not in MUON_EXEMPT:
            raise ValueError(
                f"{name or type(module).__name__} sets muon_exempt = {exempt!r}; Muon takes "
                f"{' or '.join(map(repr, MUON_EXEMPT))}, or None to exempt nothing"
            )
        if exempt == "always" or (exempt == "router" and not routers):
            adamw.update(module.parameters())
    matrices = {
        module.weight
        for module in model.modules()
        if isinstance(module, torch.nn.Linear) and module.weight not in adamw
    }
    stacks: set[torch.Tensor] = {
        param
        for module in model.modules()
        if isinstance(module, MoEMLP) and module.packed_experts
        for param in module._expert_params()
        if param not in adamw
    }
    return matrices, stacks


def _name_patterns(model: torch.nn.Module, params: Iterable[torch.Tensor]) -> str:
    """The names of ``params`` in ``model`` with each index as ``*``, and each pattern's count.

    ``layers.0.attention.q_proj.weight`` and ``layers.1.attention.q_proj.weight`` read
    ``layers.*.attention.q_proj.weight (2)``. The names leave out the activation-checkpoint and
    ``torch.compile`` wrappers, as state-dict names do (see ``state_dict_name``).
    """
    wanted = set(params)
    counts = Counter(
        ".".join("*" if part.isdigit() else part for part in state_dict_name(name).split("."))
        for name, param in model.named_parameters()
        if param in wanted
    )
    return ", ".join(f"{pattern} ({count})" for pattern, count in sorted(counts.items()))


@registry.register_optimizer("muon")
def _build_muon(
    param_groups: list[dict],
    config: OptimizerConfig,
    model: torch.nn.Module,
) -> torch.optim.Optimizer:
    on_muon, stacks = _muon_matrices(model, routers=config.muon_router)
    muon_groups = []
    batched_groups = []
    adam_groups = []

    for group in param_groups:
        muon_params = []
        batched_params = []
        adam_params = []
        for p in group["params"]:
            if p in on_muon:
                muon_params.append(p)
            elif p in stacks and config.muon_packed_experts:
                batched_params.append(p)
            else:
                adam_params.append(p)
        if muon_params:
            muon_groups.append({**group, "params": muon_params})
        if batched_params:
            batched_groups.append({**group, "params": batched_params, "batched": True})
        if adam_params:
            adam_groups.append({**group, "params": adam_params})
    muon_groups += batched_groups

    if not adam_groups:
        adam_groups = [{"params": [], "weight_decay": 0.0}]

    adam_lr_ratio = 1.0 if config.muon_adam_lr is None else config.muon_adam_lr / config.lr
    for group in adam_groups:
        if "lr" in group:
            group["lr"] *= adam_lr_ratio

    n_muon = sum(p.numel() for g in muon_groups for p in g["params"])
    n_adam = sum(p.numel() for g in adam_groups for p in g["params"])
    logger.info(f"Muon: {n_muon:,} params (NS-orthogonalized), {n_adam:,} params (AdamW fallback)")
    n_stacked = sum(p.numel() for g in adam_groups for p in g["params"] if p in stacks)
    if n_stacked:
        logger.info(
            f"Muon leaves {n_stacked:,} params of packed expert weights to AdamW; "
            "optimizer.muon_packed_experts = true orthogonalizes them one expert at a time, "
            "as Muon does unpacked experts"
        )
    if logger.isEnabledFor(logging.DEBUG):
        whole = [p for g in muon_groups if not g.get("batched") for p in g["params"]]
        sliced = [p for g in batched_groups for p in g["params"]]
        parts = [_name_patterns(model, whole)] if whole else []
        if sliced:
            parts.append(f"one expert at a time, {_name_patterns(model, sliced)}")
        logger.debug(f"Muon orthogonalizes {'; '.join(parts)}")

    return Muon(
        muon_groups,
        adam_groups,
        lr=config.lr,
        momentum=config.muon_momentum,
        weight_decay=config.weight_decay,
        adam_betas=config.betas,
        adam_eps=config.eps,
        ns_steps=config.muon_ns_steps,
        adam_lr=config.muon_adam_lr,
        nesterov=config.muon_nesterov,
        adjust_lr=config.muon_adjust_lr,
        orthogonalize=config.muon_orthogonalize,
        ns_dtype=config.muon_ns_dtype,
        adam_fused=config.fused and torch.cuda.is_available(),
    )


def _should_decay(name: str, param: torch.nn.Parameter, scope: str) -> bool:
    """Decide whether a parameter should receive weight decay.

    Args:
        name: Fully qualified parameter name.
        param: The parameter itself.
        scope: ``"exclude_norms_and_biases"`` keeps decay off every parameter of
            rank 1 or 0 (norm scales and shifts, and scalars) and any parameter
            whose name contains ``"bias"``. Everything else is decayed, which
            includes the token embedding, the output head and any parameter of
            higher rank such as packed expert weights or a convolution kernel.
            ``"all"`` decays every parameter, which is what ``torch.optim.AdamW``
            does by default.

    Returns:
        True when the parameter belongs in the weight-decay group.
    """
    if scope == "all":
        return True
    if param.ndim <= 1:
        return False
    return "bias" not in name


def _module_owners(
    model: torch.nn.Module,
    modules: Iterable[str],
    module_patterns: Mapping[str, Sequence[str]] | None,
) -> tuple[dict[torch.Tensor, str], dict[str, list[str]]]:
    """Map every parameter of ``model`` that one of ``modules`` matches to the module owning it.

    Ownership is decided over every parameter's name, frozen or not, so it does not change
    between freeze stages; names are matched as the module that ``torch.compile`` wrapped, if
    any, names them. A parameter that one module matches belongs to it. One that several
    match belongs to the one matching the fewest parameters, whose matches every other of
    them strictly contains, so a module nested in another, such as ``cross_attention`` in
    ``transformer``, keeps its own parameters.

    Returns:
        The owner of each matched parameter, and for each module the modules that strictly
        contain its parameters, the closest first.

    Raises:
        ValueError: ``module_patterns`` is missing or lacks one of ``modules``, one of
            ``modules`` matches no parameter, or two of them match the same parameters or
            parameters that partly overlap.
    """
    modules = sorted(modules)
    if module_patterns is None:
        raise ValueError(
            "optimizer.lr_multipliers names modules, so build_optimizer needs module_patterns"
        )
    unknown = [module for module in modules if module not in module_patterns]
    if unknown:
        raise ValueError(
            f"optimizer.lr_multipliers names unknown modules {unknown}; the modules of "
            f"module_patterns are {sorted(module_patterns)}"
        )
    named = list(getattr(model, "_orig_mod", model).named_parameters())
    matched = {
        module: {
            name
            for name, _ in named
            if any(fnmatch.fnmatch(name, pattern) for pattern in module_patterns[module])
        }
        for module in modules
    }
    unmatched = [module for module in modules if not matched[module]]
    if unmatched:
        raise ValueError(
            f"optimizer.lr_multipliers names modules {unmatched} whose module_patterns match "
            "no parameter of the model"
        )
    for index, first in enumerate(modules):
        for second in modules[index + 1 :]:
            ours, theirs = matched[first], matched[second]
            shared = ours & theirs
            if shared and not (ours < theirs or theirs < ours):
                kind = "the same parameters" if ours == theirs else "parameters that partly overlap"
                raise ValueError(
                    f"optimizer.lr_multipliers lists {first!r} and {second!r}, whose "
                    f"module_patterns match {kind}, such as {sorted(shared)[:3]}. A parameter "
                    "that two listed modules match belongs to the one whose parameters the "
                    "other's strictly contain, so list one of them, or add a module to "
                    "vlm.module_patterns that names only the parameters meant."
                )
    enclosing = {
        module: sorted(
            (other for other in modules if matched[module] < matched[other]),
            key=lambda other: len(matched[other]),
        )
        for module in modules
    }
    owners: dict[torch.Tensor, str] = {}
    for name, param in named:
        candidates = [module for module in modules if name in matched[module]]
        if candidates:
            owners[param] = min(candidates, key=lambda module: len(matched[module]))
    return owners, enclosing


def _split_by_module(
    model: torch.nn.Module,
    param_groups: list[dict],
    config: OptimizerConfig,
    module_patterns: Mapping[str, Sequence[str]] | None,
) -> list[dict]:
    """Give each module of ``config.lr_multipliers`` its own copy of every group.

    A module's copy holds the parameters it owns (see ``_module_owners``), sets ``"lr"`` to
    ``config.lr`` times the module's multiplier and names the module under ``"module"``.
    Parameters outside every listed module stay in the original groups. The groups come out
    in a fixed order, the original ones first and then each module's by module name, and
    empty groups are dropped. A listed module with no trainable parameter gets no group, and
    a warning says its multiplier has no effect.
    """
    owners, enclosing = _module_owners(model, config.lr_multipliers, module_patterns)
    owned: dict[str, int] = {}
    for param, module in owners.items():
        owned[module] = owned.get(module, 0) + param.numel()
    split = [
        {**group, "params": [p for p in group["params"] if p not in owners]}
        for group in param_groups
    ]
    for module in sorted(config.lr_multipliers):
        lr = config.lr * config.lr_multipliers[module]
        groups = [
            {
                **group,
                "params": [p for p in group["params"] if owners.get(p) == module],
                "lr": lr,
                "module": module,
            }
            for group in param_groups
        ]
        n_params = sum(p.numel() for group in groups for p in group["params"])
        if n_params:
            inside = f", inside {', '.join(enclosing[module])}" if enclosing[module] else ""
            logger.info(
                f"Optimizer module {module}: owns {owned.get(module, 0):,} params, "
                f"{n_params:,} trainable, at lr {lr:.3g}{inside}"
            )
        else:
            logger.warning(
                f"optimizer.lr_multipliers lists {module!r}, which has no trainable parameters "
                "when the optimizer is built, so its multiplier has no effect"
            )
        split.extend(groups)
    return [group for group in split if group["params"]]


def module_learning_rates(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    """Return the rate each module ``build_optimizer`` gave its own groups steps at next.

    Keyed by the metric it is logged as, ``lr/<module>``. Under Muon that is the rate of the
    module's orthogonalized matrices, and ``lr_adamw/<module>`` is that of its AdamW fallback,
    each present when the module has such parameters. No key nests under another metric's
    name, which a file-based tracking store cannot hold. Empty when ``optimizer.lr_multipliers``
    was empty.
    """
    rates = {
        f"lr/{group['module']}": group["lr"]
        for group in optimizer.param_groups
        if "module" in group
    }
    if isinstance(optimizer, Muon) and optimizer._adam is not None:
        fallback = zip(optimizer._adam.param_groups, optimizer._fallback_lrs(), strict=True)
        rates.update({f"lr_adamw/{g['module']}": lr for g, lr in fallback if "module" in g})
    return rates


def build_optimizer(
    model: torch.nn.Module,
    config: OptimizerConfig,
    module_patterns: Mapping[str, Sequence[str]] | None = None,
) -> torch.optim.Optimizer:
    """Construct an optimizer with per-parameter-group weight decay settings.

    With ``config.lr_multipliers`` set, each listed module's parameters get their own
    groups at ``config.lr`` times the module's multiplier, named by ``"module"``; the
    scheduler then scales every group's own rate by the same factor. A module nested in
    another listed one keeps its own parameters.

    Args:
        model: Model whose parameters to optimize.
        config: Optimizer configuration.
        module_patterns: Module name to the fnmatch patterns of its parameter names, such
            as ``VLMConfig.module_patterns``. Required when ``config.lr_multipliers`` is set.

    Returns:
        Configured optimizer instance.

    Raises:
        ValueError: ``config.lr_multipliers`` names a module ``module_patterns`` lacks or
            one that matches no parameter, or two of its modules match the same parameters
            or parameters that partly overlap.
    """
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _should_decay(name, param, config.weight_decay_scope):
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    if config.lr_multipliers:
        param_groups = _split_by_module(model, param_groups, config, module_patterns)

    n_decay = sum(p.numel() for p in decay_params)
    n_no_decay = sum(p.numel() for p in no_decay_params)
    logger.info(
        f"Optimizer groups: {n_decay:,} params with decay, {n_no_decay:,} params without decay"
    )

    builder = registry.get_optimizer(config.name)
    return builder(param_groups, config, model)
