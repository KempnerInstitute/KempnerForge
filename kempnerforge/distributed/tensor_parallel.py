"""Tensor parallelism sharding plans for model components.

Applies column-parallel and row-parallel sharding to attention and MLP
projections using PyTorch's DTensor-based tensor parallelism.

Sharding strategy (with SequenceParallel):
  - Token embedding:  Replicated (SequenceParallel norm handles Replicate→Shard(1))
  - Attention Q/K/V:  ColwiseParallel (split heads across TP ranks)
  - Attention O:      RowwiseParallel (gather heads, reduce-scatter to Shard(1))
  - MLP gate/up:      ColwiseParallel (split hidden dim)
  - MLP down:         RowwiseParallel (gather hidden dim, reduce-scatter to Shard(1))
  - Norm layers:      SequenceParallel (operate on sequence-sharded activations)
  - Final norm:       SequenceParallel
  - Output head:      ColwiseParallel (split vocab, gather to Replicate for loss)

SequenceParallel keeps activations sharded along the sequence dimension
between blocks, reducing activation memory at norm layers by 1/tp and
replacing all-reduce with reduce-scatter in RowwiseParallel.

A projection that ``apply_float8`` converted to ``Float8Linear`` gets torchao's
``Float8ColwiseParallel`` or ``Float8RowwiseParallel`` with the same layouts: it
casts its input to float8 before the redistribution, so a sequence-sharded input
is all-gathered in float8, and casts the gradient of its output in the backward.
A projection left in high precision keeps the plain style.

The token embedding stays replicated because RowwiseParallel on nn.Embedding
doesn't correctly redistribute output to Shard(1) — it relabels without
scattering, inflating the global sequence dimension. The first block's
SequenceParallel norm naturally handles the Replicate → Shard(1) transition.

SequenceParallel is disabled when tie_embeddings=True (ColwiseParallel on
the output head imposes incompatible sharding on the shared weight) and for
MoE models; ``ModelConfig.tp_sequence_parallel`` holds the condition.

Pipeline parallel stages use basic TP (no SequenceParallel) to avoid
DTensors at PP stage boundaries.

Cross-attention blocks (the VLM ``cross_attention`` arch) split their Q/K/V/O
and MLP projections the same way, without SequenceParallel: their keys and
values come from the image features, which are not sharded along the sequence.

MoMa blocks (the VLM ``moma`` arch) split their attention the same way and
every expert's projections with replicated layouts: the routers stay whole,
each expert's output is all-reduced over the TP group, and in training the
routers add the Gumbel noise of the group's first rank, so every rank picks
the same tokens.
"""

from __future__ import annotations

import logging
from typing import cast

import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    SequenceParallel,
    parallelize_module,
)

from kempnerforge.model.mlp import SwiGLUMLP
from kempnerforge.model.moe import MoEMLP
from kempnerforge.model.moma import ExpertChoiceMoE, ExpertChoiceSigmoidRouter, MoMaFFN

logger = logging.getLogger(__name__)


def _build_mlp_tp_plan(mlp: nn.Module, *, sequence_parallel: bool, prefix: str = "mlp") -> dict:
    """Build the TP plan entries for a block's ``mlp``, keyed under ``prefix``.

    The input projections (``gate_proj`` for SwiGLU, ``up_proj``) are column-parallel
    and ``down_proj`` is row-parallel, with ``Shard(1)`` layouts under sequence
    parallelism. An ``MoEMLP`` gets no entries: its experts stay whole on every TP rank,
    and expert parallelism partitions them instead. A ``MoMaFFN`` gets these entries for
    every expert, under ``<prefix>.experts.<modality>.experts.<i>``, always with
    replicated layouts: an expert runs on the tokens its router picked from the whole
    sequence, and its output is all-reduced over the TP group. The routers stay whole.
    """
    if isinstance(mlp, MoEMLP):
        return {}
    if isinstance(mlp, MoMaFFN):
        plan = {}
        for modality in mlp.modalities:
            group = cast(ExpertChoiceMoE, mlp.experts[modality])
            for i, expert in enumerate(group.experts):
                plan.update(
                    _build_mlp_tp_plan(
                        expert,
                        sequence_parallel=False,
                        prefix=f"{prefix}.experts.{modality}.experts.{i}",
                    )
                )
        return plan
    col_kw = {"input_layouts": Shard(1)} if sequence_parallel else {}
    row_kw = {"output_layouts": Shard(1)} if sequence_parallel else {}
    plan = {}
    if isinstance(mlp, SwiGLUMLP):
        plan[f"{prefix}.gate_proj"] = ColwiseParallel(**col_kw)
    plan[f"{prefix}.up_proj"] = ColwiseParallel(**col_kw)
    plan[f"{prefix}.down_proj"] = RowwiseParallel(**row_kw)
    return plan


def _build_block_tp_plan(block, *, sequence_parallel: bool = True) -> dict:
    """Build a TP sharding plan for a single TransformerBlock.

    When sequence_parallel=True, norm layers use SequenceParallel and
    projections use Shard(1) input/output layouts so activations stay
    sequence-sharded between blocks. When False, activations are
    Replicate between blocks (basic TP).
    """
    col_kw = {"input_layouts": Shard(1)} if sequence_parallel else {}
    row_kw = {"output_layouts": Shard(1)} if sequence_parallel else {}

    plan = {}

    if sequence_parallel:
        plan["attention_norm"] = SequenceParallel()
        plan["mlp_norm"] = SequenceParallel()

    plan["attention.q_proj"] = ColwiseParallel(**col_kw)
    plan["attention.k_proj"] = ColwiseParallel(**col_kw)
    plan["attention.v_proj"] = ColwiseParallel(**col_kw)
    plan["attention.o_proj"] = RowwiseParallel(**row_kw)

    plan.update(_build_mlp_tp_plan(block.mlp, sequence_parallel=sequence_parallel))
    return _with_float8_styles(block, plan)


def _build_cross_attention_tp_plan(block) -> dict:
    """Build a TP sharding plan for a single CrossAttentionBlock, without sequence parallelism.

    The heads split across TP ranks as in a TransformerBlock: ``q_proj`` reads the text
    hidden state and ``k_proj`` and ``v_proj`` the image features, both replicated across
    the TP group, and ``o_proj`` sums the heads back into a replicated output. The MLP
    splits its hidden dim the same way, and the norms stay whole on every rank.
    """
    plan = {
        "attn.q_proj": ColwiseParallel(),
        "attn.k_proj": ColwiseParallel(),
        "attn.v_proj": ColwiseParallel(),
        "attn.o_proj": RowwiseParallel(),
    }
    plan.update(_build_mlp_tp_plan(block.mlp, sequence_parallel=False))
    return _with_float8_styles(block, plan)


def get_tp_mesh(device_mesh: DeviceMesh) -> DeviceMesh | None:
    """Extract the TP sub-mesh from a DeviceMesh.

    Returns None if no 'tp' dimension exists.
    """
    if "tp" not in device_mesh.mesh_dim_names:  # type: ignore[reportOperatorIssue]
        return None
    return device_mesh["tp"]


def _with_float8_styles(module: nn.Module, plan: dict) -> dict:
    """``plan`` with torchao's float8 style for each entry whose Linear ``apply_float8`` converted.

    ``Float8ColwiseParallel`` takes the place of ``ColwiseParallel`` and
    ``Float8RowwiseParallel`` of ``RowwiseParallel``, with the same layouts, for a
    ``Float8Linear`` only: the float8 styles refuse any other module. No module is a
    ``Float8Linear`` before torchao's float8 module is imported, so a model that
    ``apply_float8`` never touched does not import torchao here.
    """
    import sys

    if "torchao.float8.float8_linear" not in sys.modules:
        return plan
    from torchao.float8.float8_linear import Float8Linear
    from torchao.float8.float8_tensor_parallel import Float8ColwiseParallel, Float8RowwiseParallel

    float8_style = {ColwiseParallel: Float8ColwiseParallel, RowwiseParallel: Float8RowwiseParallel}
    modules = dict(module.named_modules())
    styled = {}
    for fqn, style in plan.items():
        cls = float8_style.get(type(style))
        if cls is not None and isinstance(modules.get(fqn), Float8Linear):
            style = cls(
                input_layouts=style.input_layouts[0],
                output_layouts=style.output_layouts[0],
                use_local_output=style.use_local_output,
            )
        styled[fqn] = style
    return styled


def _sequence_parallel(model: nn.Module) -> bool:
    """Whether ``apply_tensor_parallel`` runs ``model`` with ``SequenceParallel``.

    A pipeline stage never does. Otherwise ``ModelConfig.tp_sequence_parallel`` decides, and
    a config without that property gets its rule: on unless the embeddings are tied or the
    model is MoE.
    """
    config = getattr(model, "config", None)
    tie = getattr(config, "tie_embeddings", False)
    is_moe = getattr(config, "is_moe", False)
    return not hasattr(model, "stage_id") and getattr(
        config, "tp_sequence_parallel", not tie and not is_moe
    )


def _splits_output_head(model: nn.Module, sequence_parallel: bool) -> bool:
    """Whether ``apply_tensor_parallel`` splits the output head's columns across the TP ranks.

    It does only under ``SequenceParallel``, for a model that holds the head with untied
    embeddings; otherwise the head stays whole on every rank.
    """
    tie = getattr(getattr(model, "config", None), "tie_embeddings", False)
    return sequence_parallel and not tie and getattr(model, "output_head", None) is not None


def apply_tensor_parallel(
    model: nn.Module,
    device_mesh: DeviceMesh,
) -> None:
    """Apply tensor parallelism to a Transformer or PipelineStageModule.

    Parallelizes attention/MLP projections, norm layers (SequenceParallel),
    and output head. Token embedding stays replicated. Should be called
    BEFORE apply_ac and apply_fsdp2, and AFTER apply_float8, whose
    ``Float8Linear``s get torchao's float8 styles (``_with_float8_styles``).

    PP stages use basic TP without SequenceParallel to avoid DTensors at
    stage boundaries. SequenceParallel is also disabled when weights are
    tied or the model is MoE, as ``ModelConfig.tp_sequence_parallel`` says;
    a config without that property gets the same tie and MoE rule.

    The blocks in ``model.cross_attention_layers``, when there are any, get
    their own plan (``_build_cross_attention_tp_plan``), which runs without
    SequenceParallel.

    A MoMa block's experts are split as ``_build_mlp_tp_plan`` says, and each
    of its routers gets the TP mesh as its ``noise_mesh``, so in training
    every TP rank adds the routing noise of the mesh's first rank.

    Args:
        model: Transformer or PipelineStageModule to parallelize.
        device_mesh: Full DeviceMesh with a 'tp' dimension.

    Raises:
        ValueError: A Transformer built without its token embedding or output
            head, raised before the mesh or the model is touched. Pipeline
            stages, which hold only some modules, are accepted.
        ValueError: A model with cross-attention blocks whose config turns
            SequenceParallel on, raised before the model is touched.
    """
    is_pp_stage = hasattr(model, "stage_id")
    if not is_pp_stage:
        omitted = [
            name
            for name in ("token_embedding", "output_head")
            if hasattr(model, name) and getattr(model, name) is None
        ]
        if omitted:
            knobs = ", ".join(f"include_{name}=True" for name in omitted)
            raise ValueError(
                "tensor parallelism is not supported for a Transformer built without its token "
                f"embedding or output head (omitted: {', '.join(omitted)}); rebuild it with "
                f"{knobs} or set distributed.tp = 1"
            )

    tp_mesh = get_tp_mesh(device_mesh)
    if tp_mesh is None:
        logger.warning("No 'tp' dimension in DeviceMesh; skipping tensor parallelism")
        return

    seq_parallel = _sequence_parallel(model)
    cross_attention_blocks = list(getattr(model, "cross_attention_layers", {}).values())
    if seq_parallel and cross_attention_blocks:
        raise ValueError(
            "tensor parallelism with sequence parallelism is not supported for a model with "
            "cross-attention blocks, which have no sequence-parallel plan; tied embeddings or "
            "an MoE model turn sequence parallelism off (ModelConfig.tp_sequence_parallel), "
            "otherwise set distributed.tp = 1"
        )

    if seq_parallel and getattr(model, "token_embedding", None) is not None:
        from torch.distributed.tensor import DTensor

        def _wrap_replicate(module, input, output, mesh=tp_mesh):
            return DTensor.from_local(output, device_mesh=mesh, placements=[Replicate()])

        model.token_embedding.register_forward_hook(_wrap_replicate)  # type: ignore[reportAttributeAccessIssue]

    for block in model.layers.values():  # type: ignore[reportCallIssue]
        plan = _build_block_tp_plan(block, sequence_parallel=seq_parallel)
        parallelize_module(block, tp_mesh, plan)  # type: ignore[reportArgumentType]
        for module in block.modules():  # type: ignore[reportAttributeAccessIssue]
            if isinstance(module, ExpertChoiceSigmoidRouter):
                module.noise_mesh = tp_mesh

        if seq_parallel:
            from torch.distributed.tensor import DTensor

            def _rewrap_shard1(module, input, output, mesh=tp_mesh):
                if not isinstance(output, DTensor):
                    return DTensor.from_local(output, device_mesh=mesh, placements=[Shard(1)])
                return output

            block.attention.register_forward_hook(_rewrap_shard1)  # type: ignore[reportAttributeAccessIssue]
            block.mlp.register_forward_hook(_rewrap_shard1)  # type: ignore[reportAttributeAccessIssue]

    for block in cross_attention_blocks:
        parallelize_module(block, tp_mesh, _build_cross_attention_tp_plan(block))

    if seq_parallel and getattr(model, "norm", None) is not None:
        parallelize_module(model, tp_mesh, {"norm": SequenceParallel()})

    if _splits_output_head(model, seq_parallel):
        head_plan = {"proj": ColwiseParallel(input_layouts=Shard(1), output_layouts=Replicate())}
        parallelize_module(
            model.output_head,  # type: ignore[reportArgumentType]
            tp_mesh,
            _with_float8_styles(model.output_head, head_plan),  # type: ignore[reportArgumentType]
        )

    cross = (
        f", cross_attention_layers={len(cross_attention_blocks)}" if cross_attention_blocks else ""
    )
    logger.info(
        f"Applied tensor parallelism: tp_degree={tp_mesh.size()}, "
        f"layers={len(model.layers)}{cross}, sequence_parallel={seq_parallel}"  # type: ignore[reportArgumentType]
    )


def tp_shard_dims(model: nn.Module) -> dict[str, int]:
    """The weight dimension tensor parallelism splits, by the name of each Linear it shards.

    ``0`` for a column-parallel Linear, whose ``out_features`` split across the TP ranks,
    and ``1`` for a row-parallel one, whose ``in_features`` do. The entries come from the
    plans ``apply_tensor_parallel`` applies, so a Linear it leaves whole, such as an MoE
    expert, a router or an output head without SequenceParallel, has none. ``apply_float8``
    reads them to check each converted weight's shard on a TP rank.
    """
    seq_parallel = _sequence_parallel(model)
    plans = [
        (f"layers.{name}", _build_block_tp_plan(block, sequence_parallel=seq_parallel))
        for name, block in model.layers.items()  # type: ignore[reportCallIssue,reportAttributeAccessIssue]
    ]
    plans += [
        (f"cross_attention_layers.{name}", _build_cross_attention_tp_plan(block))
        for name, block in getattr(model, "cross_attention_layers", {}).items()
    ]
    if _splits_output_head(model, seq_parallel):
        plans.append(("output_head", {"proj": ColwiseParallel()}))
    return {
        f"{prefix}.{fqn}": 0 if isinstance(style, ColwiseParallel) else 1
        for prefix, plan in plans
        for fqn, style in plan.items()
        if isinstance(style, (ColwiseParallel, RowwiseParallel))
    }
