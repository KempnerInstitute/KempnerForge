"""Pipeline parallelism for KempnerForge.

Splits a Transformer model across pipeline stages, assigning layer ranges
to different ranks. Uses torch.distributed.pipelining for schedule execution.

Stage assignment:
  - Stage 0: token_embedding + first chunk of transformer layers
  - Middle stages: transformer layer chunks only
  - Last stage: last chunk of layers + final norm + output head

Application order when combining parallelisms:
  1. Build per-stage model via build_stage_module()
  2. Float8 training (per stage, via apply_float8), when FP8 is on
  3. Tensor parallelism (per stage, via apply_tensor_parallel): must see the
     blocks before AC wraps them
  4. Activation checkpointing (per stage, via apply_ac)
  5. FSDP2 (per stage, via apply_fsdp2 with reshard_after_forward=False)

Note on FSDP reshard policy:
  The training entry wraps each stage with reshard_after_forward=False: the
  schedule sends every microbatch of a step through the stage, and its units
  stay gathered after each forward, so the next forward or backward through
  them does not all-gather them again. A unit left gathered keeps what it
  gathered last, so the training loop evaluates inside
  evaluation_point(optimizer, model), which reshards the model around the
  schedule-free swap; otherwise the next training step would see the
  averaged weights x.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import cast

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.pipelining import PipelineStage
from torch.distributed.pipelining._backward import stage_backward

from kempnerforge.config.schema import ModelConfig
from kempnerforge.model.embedding import OutputHead, TokenEmbedding
from kempnerforge.model.init import init_weights
from kempnerforge.model.masking import build_attention_mask
from kempnerforge.model.norm import build_norm
from kempnerforge.model.position import precompute_rope_frequencies
from kempnerforge.model.transformer import TransformerBlock, check_core_model_type

logger = logging.getLogger(__name__)


def get_pp_mesh(device_mesh: DeviceMesh) -> DeviceMesh | None:
    """Extract the PP sub-mesh from a DeviceMesh.

    Returns None if no 'pp' dimension exists.
    """
    if "pp" not in device_mesh.mesh_dim_names:  # type: ignore[reportOperatorIssue]
        return None
    return device_mesh["pp"]


def get_pp_rank(device_mesh: DeviceMesh) -> int:
    """Get the pipeline parallel rank for this process."""
    pp_mesh = get_pp_mesh(device_mesh)
    if pp_mesh is None:
        return 0
    return pp_mesh.get_local_rank()


def get_pp_size(device_mesh: DeviceMesh) -> int:
    """Get the pipeline parallel world size."""
    pp_mesh = get_pp_mesh(device_mesh)
    if pp_mesh is None:
        return 1
    return pp_mesh.size()


def build_stage_group(
    device_mesh: DeviceMesh, timeout_sec: float | None = None
) -> dist.ProcessGroup:
    """Create one process group per pipeline stage and return the one holding this rank.

    A stage's group holds every rank at the same ``pp`` coordinate of ``device_mesh``,
    whatever its other dimensions are, so under pure pipeline parallelism it holds this
    rank alone. Every rank creates every stage's group in stage order with
    ``torch.distributed.new_group``, which is collective over the default process group:
    every rank must call this at the same point.

    Args:
        device_mesh: The mesh, with a ``pp`` dimension.
        timeout_sec: Collective timeout of the stage groups, ``distributed.nccl_timeout_sec``
            in training. None leaves PyTorch's default.

    Raises:
        ValueError: ``device_mesh`` has no ``pp`` dimension.
    """
    dim_names = device_mesh.mesh_dim_names or ()
    if "pp" not in dim_names:
        raise ValueError(f"build_stage_group needs a 'pp' mesh dimension, got dims {dim_names}")
    stages = device_mesh.mesh.unbind(dim_names.index("pp"))
    group, _ = dist.new_subgroups_by_enumeration(
        [stage.flatten().tolist() for stage in stages],
        timeout=None if timeout_sec is None else timedelta(seconds=timeout_sec),
    )
    return cast("dist.ProcessGroup", group)


def compute_layer_assignment(
    n_layers: int,
    pp_size: int,
) -> list[tuple[int, int]]:
    """Compute which layers go to which PP stage.

    Distributes layers as evenly as possible. Earlier stages get one extra
    layer when n_layers is not evenly divisible by pp_size.

    Args:
        n_layers: Total number of transformer layers.
        pp_size: Number of pipeline stages.

    Returns:
        List of (start_layer, end_layer) tuples, one per stage.
        end_layer is exclusive.

    Raises:
        ValueError: If pp_size > n_layers.
    """
    if pp_size > n_layers:
        raise ValueError(f"pp_size ({pp_size}) cannot exceed n_layers ({n_layers})")

    base = n_layers // pp_size
    remainder = n_layers % pp_size

    assignments = []
    start = 0
    for stage_id in range(pp_size):
        count = base + (1 if stage_id < remainder else 0)
        assignments.append((start, start + count))
        start += count

    return assignments


def check_stage_ids(
    batch: int,
    seq_len: int,
    doc_ids: torch.Tensor | None = None,
    attention_group_ids: torch.Tensor | None = None,
) -> None:
    """Refuse ids a pipeline stage cannot build its attention mask from.

    ``PipelineStageModule.forward`` checks its ids with this, and ``pipeline_step`` checks
    a step's ids with it on every rank before the schedule starts. A stage after the first
    runs its forward only once the previous stage's activations arrive, so ids that only
    the forward refused would fail the first stage and leave the others waiting in their
    receive until the process-group timeout. The stages of one pipeline load the same
    batch, so each reaches the same verdict.

    Args:
        batch: Rows each ids tensor must have.
        seq_len: Positions each row must have.
        doc_ids: Per-token document ids, or None.
        attention_group_ids: Per-token visibility group ids, or None.

    Raises:
        ValueError: If ``attention_group_ids`` is not int64, or either tensor is not
            shaped ``(batch, seq_len)``.
    """
    if attention_group_ids is not None and attention_group_ids.dtype != torch.long:
        raise ValueError(
            f"attention_group_ids.dtype must be torch.long, got {attention_group_ids.dtype}"
        )
    expected = (batch, seq_len)
    for name, ids in (("doc_ids", doc_ids), ("attention_group_ids", attention_group_ids)):
        if ids is not None and tuple(ids.shape) != expected:
            raise ValueError(
                f"{name} must have shape (batch, seq_len) = {expected}, got {tuple(ids.shape)}"
            )


class PipelineStageModule(nn.Module):
    """A model chunk for a single pipeline stage.

    Only allocates parameters needed for this stage:
      - Stage 0: token_embedding + assigned transformer layers
      - Middle stages: assigned transformer layers only
      - Last stage: assigned transformer layers + final norm + output head

    Layer keys in self.layers match the full Transformer (e.g. "4", "5", "6")
    to maintain DCP checkpoint compatibility. The blocks are core's, so a ``config``
    whose ``model_type`` names another model is refused with a ``ValueError`` (see
    ``check_core_model_type``).
    """

    def __init__(
        self,
        config: ModelConfig,
        stage_id: int,
        num_stages: int,
        layer_range: tuple[int, int],
    ) -> None:
        check_core_model_type(config, "PipelineStageModule")
        super().__init__()
        self.config = config
        self.stage_id = stage_id
        self.num_stages = num_stages
        self.is_first = stage_id == 0
        self.is_last = stage_id == num_stages - 1
        start, end = layer_range

        self.token_embedding: TokenEmbedding | None = (
            TokenEmbedding(config.vocab_size, config.dim) if self.is_first else None
        )

        self.layers = nn.ModuleDict(
            {str(i): TransformerBlock(config, layer_idx=i) for i in range(start, end)}
        )

        self.norm = (
            build_norm(config.norm_type, config.dim, eps=config.norm_eps) if self.is_last else None
        )
        self.output_head: OutputHead | None = (
            OutputHead(config.dim, config.vocab_size) if self.is_last else None
        )

        self._rope_cos = None
        self._rope_sin = None
        if not any(p.is_meta for p in self.parameters()):
            self._rope_cos, self._rope_sin = precompute_rope_frequencies(
                head_dim=config.head_dim,
                max_seq_len=config.max_seq_len,
                theta=config.rope_theta,
            )
            init_weights(self, config)

        logger.info(
            f"PP stage {stage_id}/{num_stages}: layers [{start}, {end}), "
            f"embedding={'yes' if self.is_first else 'no'}, "
            f"output={'yes' if self.is_last else 'no'}"
        )

    def init_weights_and_freqs(self) -> None:
        """Initialize weights and RoPE frequencies after meta-device materialization."""
        if self._rope_cos is None:
            self._rope_cos, self._rope_sin = precompute_rope_frequencies(
                head_dim=self.config.head_dim,
                max_seq_len=self.config.max_seq_len,
                theta=self.config.rope_theta,
            )
        init_weights(self, self.config)

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        attention_group_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass for this pipeline stage.

        The stage builds its attention mask from the ids and from
        ``model.sliding_window``, as ``Transformer.forward`` does.

        Args:
            x: For stage 0: token IDs of shape (batch, seq_len).
               For other stages: hidden states of shape (batch, seq_len, dim).
            doc_ids: Per-token document ids, shape (batch, seq_len), when
                sequence packing is on. Supplied as a *schedule kwarg*: the
                schedule splits it into micro-batches alongside the tokens and
                hands it to every stage directly. It must not travel between
                stages as an activation -- ``PipelineStage`` calls
                ``requires_grad_(True)`` on every received buffer without
                checking dtype, which an integer tensor cannot satisfy. Each
                stage builds its own mask from the ids it is given, once per
                forward: a ``BlockMask`` is not a tensor and could not be
                transmitted either.
            attention_group_ids: Per-token visibility group ids, shape
                (batch, seq_len), int64; negative means no group. Tokens of one
                document that share a nonnegative id see each other
                bidirectionally, as in ``Transformer.forward``. Supplied as a
                schedule kwarg, like ``doc_ids`` and for the same reason. A
                stage takes no key padding mask.

        Returns:
            For last stage: logits of shape (batch, seq_len, vocab_size).
            For other stages: hidden states of shape (batch, seq_len, dim).

        Raises:
            ValueError: If ``doc_ids`` or ``attention_group_ids`` is not shaped
                ``(batch, seq_len)``, or ``attention_group_ids`` is not int64
                (``check_stage_ids``).
        """
        check_stage_ids(x.shape[0], x.shape[1], doc_ids, attention_group_ids)
        attn_mask = build_attention_mask(
            backend=self.config.attention_backend,
            batch=x.shape[0],
            seq_len=x.shape[1],
            device=x.device,
            doc_ids=doc_ids,
            group_ids=attention_group_ids,
            sliding_window=self.config.sliding_window,
        )

        if self.is_first and self.token_embedding is not None:
            x = self.token_embedding(x)

        seq_len = x.shape[1]
        if self._rope_cos.device != x.device:  # type: ignore[reportOptionalMemberAccess]
            self._rope_cos = self._rope_cos.to(x.device)  # type: ignore[reportOptionalMemberAccess]
            self._rope_sin = self._rope_sin.to(x.device)  # type: ignore[reportOptionalMemberAccess]
        cos = self._rope_cos[:seq_len]  # type: ignore[reportOptionalSubscript]
        sin = self._rope_sin[:seq_len]  # type: ignore[reportOptionalSubscript]

        for layer in self.layers.values():
            x = layer(x, cos, sin, attn_mask=attn_mask)

        if self.is_last:
            x = self.norm(x)  # type: ignore[reportOptionalCall]
            if self.output_head is not None:
                x = self.output_head(x)

        return x


def build_stage_module(
    config: ModelConfig,
    pp_rank: int,
    pp_size: int,
) -> PipelineStageModule:
    """Build the model chunk for a specific pipeline stage.

    Args:
        config: Model configuration.
        pp_rank: This process's pipeline rank (0-indexed).
        pp_size: Total number of pipeline stages.

    Returns:
        A PipelineStageModule containing only the parameters for this stage.

    Raises:
        ValueError: ``config.model_type`` names a model other than core's ``Transformer``
            (see ``PipelineStageModule``).
    """
    assignments = compute_layer_assignment(config.n_layers, pp_size)
    layer_range = assignments[pp_rank]

    return PipelineStageModule(
        config=config,
        stage_id=pp_rank,
        num_stages=pp_size,
        layer_range=layer_range,
    )


class _ReduceEachMicrobatchStage(PipelineStage):
    """A ``PipelineStage`` whose FSDP2 module reduces each microbatch's gradients.

    ``PipelineStage`` turns FSDP2's gradient sync off for every microbatch's backward and
    reduces once in ``perform_reduce_grad``, so the running sum is held unsharded in the
    reduce dtype. Here each full backward keeps the sync on: FSDP2 reduce-scatters that
    microbatch's gradients and adds them into the sharded gradient, in its dtype, and
    ``perform_reduce_grad`` only finishes the step.
    """

    def backward_maybe_with_nosync(
        self, backward_type, bwd_kwargs: dict, last_backward: bool = False
    ) -> tuple[tuple[torch.Tensor | None, ...], list[dict] | None]:
        """Run a full backward with FSDP2's gradient sync on; defer anything else."""
        if backward_type != "full" or not isinstance(self.submod, FSDPModule):
            return super().backward_maybe_with_nosync(backward_type, bwd_kwargs, last_backward)
        self.submod.set_is_last_backward(False)
        self.submod.set_reshard_after_backward(False)
        self.submod.set_requires_gradient_sync(True)
        grads = stage_backward(
            bwd_kwargs["stage_output"], bwd_kwargs["output_grads"], bwd_kwargs["input_values"]
        )
        return grads, None


def build_pipeline_stage(
    stage_module: PipelineStageModule,
    device_mesh: DeviceMesh,
    device: torch.device,
    batch_size: int,
    seq_len: int,
    param_dtype: torch.dtype = torch.bfloat16,
    reduce_every_microbatch: bool = False,
) -> PipelineStage:
    """Wrap a stage module in a PipelineStage for schedule execution.

    Args:
        stage_module: The model chunk for this stage.
        device_mesh: Full DeviceMesh with a 'pp' dimension.
        device: Device for this stage.
        batch_size: Micro-batch size (for shape inference).
        seq_len: Sequence length (for shape inference).
        param_dtype: Dtype for intermediate activations (matches mixed precision).
        reduce_every_microbatch: Reduce an FSDP2-wrapped stage's gradients after each
            microbatch's backward instead of once after the last (``_ReduceEachMicrobatchStage``).

    Returns:
        A PipelineStage ready for use with a pipeline schedule.
    """
    pp_mesh = get_pp_mesh(device_mesh)
    pp_group = pp_mesh.get_group() if pp_mesh is not None else None

    if stage_module.is_first:
        input_args = (torch.zeros(batch_size, seq_len, dtype=torch.long, device=device),)
    else:
        input_args = (
            torch.zeros(
                batch_size,
                seq_len,
                stage_module.config.dim,
                dtype=param_dtype,
                device=device,
            ),
        )

    stage_cls = _ReduceEachMicrobatchStage if reduce_every_microbatch else PipelineStage
    return stage_cls(
        submodule=stage_module,
        stage_index=stage_module.stage_id,
        num_stages=stage_module.num_stages,
        device=device,
        input_args=input_args,
        group=pp_group,
    )


def build_pipeline_schedule(
    stage: torch.distributed.pipelining.PipelineStage,  # type: ignore[reportAttributeAccessIssue]
    n_microbatches: int,
    loss_fn: callable,  # type: ignore[reportGeneralTypeIssues]
    schedule: str = "1f1b",
):
    """Create a pipeline execution schedule.

    Args:
        stage: The PipelineStage for this rank.
        n_microbatches: Number of microbatches per training step.
            Must be >= pp_size for 1F1B to fill the pipeline.
        loss_fn: Loss function (applied on last stage only).
        schedule: Schedule type — "1f1b", "gpipe", or "interleaved_1f1b".
            Note: "interleaved_1f1b" requires multiple stages per rank
            (virtual pipeline stages). Pass a list of stages instead.

    Returns:
        A pipeline schedule object. Call schedule.step() in the training loop:
          - First stage: schedule.step(input_tensor, target=labels)
          - Other stages: schedule.step(target=labels) or schedule.step()
    """
    from torch.distributed.pipelining.schedules import (
        Schedule1F1B,
        ScheduleGPipe,
        ScheduleInterleaved1F1B,
    )

    if schedule == "interleaved_1f1b":
        if not isinstance(stage, (list, tuple)):
            raise ValueError(
                "interleaved_1f1b schedule requires a list of PipelineStage objects "
                "(multiple stages per rank for virtual pipeline stages)"
            )
        return ScheduleInterleaved1F1B(
            stages=list(stage),
            n_microbatches=n_microbatches,
            loss_fn=loss_fn,
        )

    schedules = {
        "1f1b": Schedule1F1B,
        "gpipe": ScheduleGPipe,
    }

    if schedule not in schedules:
        raise ValueError(
            f"Unknown PP schedule: {schedule!r}. "
            f"Choose from {list(schedules) + ['interleaved_1f1b']}"
        )

    return schedules[schedule](
        stage=stage,
        n_microbatches=n_microbatches,
        loss_fn=loss_fn,
    )
