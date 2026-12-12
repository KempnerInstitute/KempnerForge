"""Weight initialization strategies for KempnerForge models."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from kempnerforge.config.schema import ModelConfig
from kempnerforge.model.moe import MoEMLP
from kempnerforge.model.mot import MoTAttention, MoTBlock
from kempnerforge.model.norm import RMSNorm
from kempnerforge.model.router import SigmoidTopKRouter

_RESETS_OWN_STATE = (RMSNorm, nn.LayerNorm, SigmoidTopKRouter)
_RESIDUAL_PROJECTIONS = ("o_proj.weight", "down_proj.weight", "latent_up.weight")


def _init_parameter(name: str, param: torch.Tensor, std: float, residual_std: float) -> None:
    """Draw ``param`` by its name; leave it as it is on the meta device or below 2 dims."""
    if param.is_meta or param.dim() < 2:
        return
    if name.startswith("cross_attention_layers.") and name.endswith(_RESIDUAL_PROJECTIONS):
        nn.init.zeros_(param)
    elif name.endswith(_RESIDUAL_PROJECTIONS):
        nn.init.normal_(param, mean=0.0, std=residual_std)
    else:
        nn.init.normal_(param, mean=0.0, std=std)


def _init_packed_experts(moe: MoEMLP, std: float, residual_std: float) -> None:
    """Draw a packed layer's expert weights as the unpacked layout draws its experts.

    Expert by expert, each projection, in the order an unpacked expert holds them
    (``gate_proj`` under SwiGLU, then ``up_proj`` and ``down_proj``), is drawn as
    that expert's ``(out, in)`` weight and stored transposed, the down projection
    at the residual std, so one seed gives both layouts the same weights. A DTensor
    weight, as FSDP2 leaves it before a meta-device build under tensor parallelism
    is initialized, cannot be written one expert at a time, so each projection is
    then drawn whole at the same std. Under expert parallelism, where a weight holds
    only the rank's own experts, every expert of the layer is drawn and the rank's
    own are kept (see ``_init_experts``): a DTensor weight is drawn once for each
    expert-parallel rank, in rank order, and the draw in the rank's own place is kept.
    On a CPU mesh a DTensor draw fills only the rank's own shard, so those draws move
    the generator on as without expert parallelism only when the rank's shard holds
    ``1 / ep`` as many experts as its shard of all ``num_experts`` would (see
    docs/architecture/model.md).
    """
    names = ("gate_w", "up_w", "down_w") if moe._is_swiglu else ("up_w", "down_w")
    weights = [getattr(moe, name) for name in names]
    stds = [residual_std if name == "down_w" else std for name in names]
    if any(weight.is_meta for weight in weights):
        return
    start, count = moe.local_expert_start, moe.num_local_experts
    if any(isinstance(weight, DTensor) for weight in weights):
        for weight, weight_std in zip(weights, stds, strict=True):
            spare = weight if count == moe.num_experts else torch.empty_like(weight)
            for first in range(0, moe.num_experts, count):
                nn.init.normal_(weight if first == start else spare, mean=0.0, std=weight_std)
            del spare
        return
    draws = [weight.new_empty(weight.shape[2], weight.shape[1]) for weight in weights]
    with torch.no_grad():
        for expert in range(moe.num_experts):
            for weight, draw, weight_std in zip(weights, draws, stds, strict=True):
                nn.init.normal_(draw, mean=0.0, std=weight_std)
                if start <= expert < start + count:
                    weight[expert - start].copy_(draw.t())


def _init_experts(moe: MoEMLP, names: dict[int, str], std: float, residual_std: float) -> None:
    """Draw a layer's routed experts, all ``num_experts`` of them, in order.

    An expert-parallel rank holds only its own experts, which start at global index
    ``local_expert_start``. It draws the other experts too, into spare tensors shaped
    and placed like its own, and keeps only its own: the generator moves on as in the
    same build without expert parallelism, so the ranks' experts differ and every
    parameter drawn later gets that build's values, except after packed DTensor
    weights on some CPU meshes (see ``_init_packed_experts``). Unpacked experts are
    drawn parameter by parameter by their names (see ``_init_parameter``), packed ones
    by ``_init_packed_experts``.
    """
    if moe.packed_experts:
        _init_packed_experts(moe, std, residual_std)
        return
    start, count = moe.local_expert_start, moe.num_local_experts
    spares: list[tuple[str, torch.Tensor]] | None = None
    for expert in range(moe.num_experts):
        if start <= expert < start + count:
            for param in moe.experts[expert - start].parameters():
                _init_parameter(names[id(param)], param, std, residual_std)
            continue
        if spares is None:
            spares = [(names[id(p)], torch.empty_like(p)) for p in moe.experts[0].parameters()]
        for name, spare in spares:
            _init_parameter(name, spare, std, residual_std)


def init_weights(model: nn.Module, config: ModelConfig) -> None:
    """Apply standard initialization to all parameters in a model.

    Strategy (following GPT-2/Llama conventions):

    - Linear layers: normal(0, 0.02)
    - Embedding layers: normal(0, 0.02)
    - Residual output projections (o_proj, down_proj, a packed MoE layer's down_w,
      and a latent MoE layer's latent_up): scaled by 1/sqrt(2 * n_layers)
    - Cross-attention block residuals: zero-initialized (identity-at-init warm-start)
    - MoT per-modality residual projections: zero-initialized (identity-at-construction)
    - Norm layers and the sigmoid router's own state: reset to their
      construction-time values, which a meta-device build does not preserve

    Parameters are drawn in ``named_parameters`` order, which lists a module's own
    parameters before its submodules'. That order puts a packed MoE layer's expert
    weights, which belong to the ``MoEMLP`` itself, before its router, so every MoE
    layer's routed experts are drawn after the layer's last parameter instead, one
    expert at a time (see ``_init_experts`` and ``_init_packed_experts``): where the
    unpacked layout's ``experts`` come, or in a latent MoE layer after its two
    projections. From one seed, both layouts get the same weights. An expert-parallel
    rank initialized after
    ``apply_expert_parallel``, as under tensor parallelism, draws every expert of
    the layer and keeps its own, so the ranks start with different experts, and the
    weights drawn after them get the values of the same build without expert
    parallelism, except after packed DTensor weights on some CPU meshes (see
    ``_init_packed_experts``).

    Only the modules in ``_RESETS_OWN_STATE`` are reset, and only with deterministic
    fills: a blanket ``reset_parameters()`` would also run ``nn.Linear``'s kaiming
    init, which draws from the RNG and changes every weight drawn after it for the
    same seed.
    """
    std = config.init_std
    residual_scale = 1.0 / math.sqrt(2.0 * config.n_layers)
    residual_std = std * residual_scale

    for module in model.modules():
        if isinstance(module, _RESETS_OWN_STATE) and not any(
            t.is_meta for t in (*module.parameters(recurse=False), *module.buffers(recurse=False))
        ):
            module.reset_parameters()

    moes = [m for m in model.modules() if isinstance(m, MoEMLP)]
    expert_weights = {id(weight) for moe in moes for weight in moe._expert_params()}
    drawn_after = {id(list(moe.parameters())[-1]): moe for moe in moes}
    names = {id(param): name for name, param in model.named_parameters()}
    for name, param in model.named_parameters():
        if id(param) not in expert_weights:
            _init_parameter(name, param, std, residual_std)
        if id(param) in drawn_after:
            _init_experts(drawn_after[id(param)], names, std, residual_std)

    for module in model.modules():
        if isinstance(module, MoTAttention):
            for m in module.modalities:
                nn.init.zeros_(module.o_proj[m].weight)  # type: ignore[reportArgumentType]
        elif isinstance(module, MoTBlock):
            for m in module.modalities:
                mlp_m = module.mlp[m]
                if isinstance(mlp_m, MoEMLP):
                    continue
                if hasattr(mlp_m, "down_proj"):
                    nn.init.zeros_(mlp_m.down_proj.weight)  # type: ignore[union-attr]
