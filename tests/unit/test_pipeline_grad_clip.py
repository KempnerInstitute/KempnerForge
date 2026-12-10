"""Gradient clipping and FSDP2 gradient sync across pipeline stages, on CPU over gloo."""

from __future__ import annotations

import math

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

from kempnerforge.distributed.utils import clip_grad_norm_
from tests.gloo_ranks import gloo_group, spawn

N_LAYERS = 8
DIM = 16
MAX_NORM = 1.0


def _model() -> nn.Sequential:
    """Linear layers whose gradients grow with depth, so every stage has its own norm."""
    torch.manual_seed(0)
    model = nn.Sequential(*(nn.Linear(DIM, DIM) for _ in range(N_LAYERS)))
    generator = torch.Generator().manual_seed(1)
    for depth, layer in enumerate(model):
        for p in layer.parameters():
            p.grad = torch.randn(p.shape, generator=generator) * (depth + 1) ** 2
    return model


def _stage(model: nn.Sequential, stage: int, n_stages: int) -> nn.Sequential:
    """The layers ``stage`` holds when ``n_stages`` split the model evenly."""
    per_stage = N_LAYERS // n_stages
    return model[stage * per_stage : (stage + 1) * per_stage]


def _reference(
    n_stages: int, no_grads: int | None, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, nn.Sequential]:
    """One process clipping the whole model, without the gradients of stage ``no_grads``.

    The gradients are rounded to ``dtype`` and clipped in fp32.
    """
    model = _model().to(dtype).float()
    if no_grads is not None:
        for p in _stage(model, no_grads, n_stages).parameters():
            p.grad = None
    return clip_grad_norm_(model, MAX_NORM), model


def _model_norm(stage: nn.Module) -> float:
    """The whole model's gradient norm, summed over every stage's gradients."""
    sq = torch.tensor(0.0)
    for p in stage.parameters():
        if p.grad is not None:
            sq = sq + p.grad.float().pow(2).sum()
    dist.all_reduce(sq)
    return sq.sqrt().item()


def _assert_grads_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """A clipped gradient against the fp32 reference, to the precision of its own dtype."""
    if actual.dtype == torch.float32:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    else:
        torch.testing.assert_close(actual, expected.to(actual.dtype))


def _check_stage(
    rank: int,
    world: int,
    port: int,
    with_group: bool,
    no_grads: int | None,
    dtype: torch.dtype = torch.float32,
) -> None:
    """Clip this rank's stage and compare with one process clipping the whole model."""
    with gloo_group(rank, world, port):
        ref_norm, reference = _reference(world, no_grads, dtype)
        stage = _stage(_model().to(dtype), rank, world)
        if rank == no_grads:
            for p in stage.parameters():
                p.grad = None
        norm = clip_grad_norm_(stage, MAX_NORM, pp_group=dist.group.WORLD if with_group else None)
        clipped_norm = _model_norm(stage)
        if not with_group:
            assert norm < ref_norm
            assert math.isclose(clipped_norm, math.sqrt(world) * MAX_NORM, rel_tol=1e-4)
            return
        torch.testing.assert_close(norm, ref_norm, rtol=1e-5, atol=0.0)
        assert math.isclose(clipped_norm, MAX_NORM, rel_tol=max(1e-4, torch.finfo(dtype).eps))
        expected = _stage(reference, rank, world).parameters()
        for p, q in zip(stage.parameters(), expected, strict=True):
            if q.grad is None:
                assert p.grad is None
            else:
                _assert_grads_close(p.grad, q.grad)


def _check_sharded_stage(
    rank: int, world: int, port: int, dtype: torch.dtype = torch.float32
) -> None:
    """pp=2 x dp_shard=2: each stage's parameters are row-sharded DTensors, as under FSDP2."""
    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("pp", "dp_shard"))
        pp_rank = mesh.get_local_rank("pp")
        ref_norm, reference = _reference(2, None, dtype)
        stage = _stage(_model().to(dtype), pp_rank, 2)
        for layer in stage:
            for name, p in list(layer.named_parameters()):
                sharded = nn.Parameter(
                    distribute_tensor(p.detach().clone(), mesh["dp_shard"], [Shard(0)])
                )
                sharded.grad = distribute_tensor(p.grad.clone(), mesh["dp_shard"], [Shard(0)])
                setattr(layer, name, sharded)
        norm = clip_grad_norm_(stage, MAX_NORM, pp_group=mesh["pp"].get_group())
        torch.testing.assert_close(norm, ref_norm, rtol=1e-5, atol=0.0)
        expected = _stage(reference, pp_rank, 2).parameters()
        for p, q in zip(stage.parameters(), expected, strict=True):
            _assert_grads_close(p.grad.full_tensor(), q.grad)


def _check_tp_stage(rank: int, world: int, port: int, pp: int, dtype: torch.dtype) -> None:
    """pp x tp=2: each stage's last two layers are Colwise and Rowwise on the tp mesh.

    The stage's other layers stay plain tensors, as norms and embeddings do under
    TP, so its gradients live on two meshes. With ``pp=1`` no group is passed.
    """
    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", (pp, 2), mesh_dim_names=("pp", "tp"))
        pp_rank = mesh.get_local_rank("pp")
        ref_norm, reference = _reference(pp, None, dtype)
        stage = _stage(_model().to(dtype), pp_rank, pp)
        grads = [p.grad for p in stage.parameters()]
        *_, colwise, rowwise = (name for name, _ in stage.named_children())
        parallelize_module(
            stage, mesh["tp"], {colwise: ColwiseParallel(), rowwise: RowwiseParallel()}
        )
        for p, g in zip(stage.parameters(), grads, strict=True):
            if isinstance(p, DTensor):
                p.grad = distribute_tensor(g, p.device_mesh, p.placements)
        group = mesh["pp"].get_group() if pp > 1 else None
        norm = clip_grad_norm_(stage, MAX_NORM, pp_group=group)
        torch.testing.assert_close(norm, ref_norm, rtol=1e-5, atol=0.0)
        expected = _stage(reference, pp_rank, pp).parameters()
        for p, q in zip(stage.parameters(), expected, strict=True):
            grad = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
            _assert_grads_close(grad, q.grad)


def _check_fp64_stage(rank: int, world: int, port: int) -> None:
    """fp64 gradients keep an fp64 norm, since ``vector_norm`` cannot narrow them to fp32."""
    with gloo_group(rank, world, port):
        stage = _stage(_model().double(), rank, world)
        norm_sq = torch.stack([p.grad.pow(2).sum() for p in stage.parameters()]).sum()
        dist.all_reduce(norm_sq)
        norm = clip_grad_norm_(stage, MAX_NORM, pp_group=dist.group.WORLD)
        assert norm.dtype == torch.float64
        torch.testing.assert_close(norm, norm_sq.sqrt())


def _check_pipeline_step(rank: int, world: int, port: int, with_ids: bool = False) -> None:
    """A real 1F1B step with FSDP2 on pp=2 x dp_shard=2, clipped, against one process.

    With ``with_ids`` each row packs two documents that each open with a group of four
    tokens, and every stage gets the ids as schedule kwargs, as ``pipeline_step`` passes them.
    """
    import torch.nn.functional as F
    from torch.distributed.fsdp import MixedPrecisionPolicy

    from kempnerforge.config.schema import ModelConfig
    from kempnerforge.distributed.parallel import apply_fsdp2
    from kempnerforge.distributed.pipeline_parallel import (
        build_pipeline_schedule,
        build_pipeline_stage,
        build_stage_module,
    )
    from kempnerforge.model.transformer import Transformer

    def loss_fn(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(out.flatten(0, 1).float(), target.flatten())

    n_micro, per_dp_batch, seq = 2, 4, 32
    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("pp", "dp_shard"))
        pp_rank, dp_rank = mesh.get_local_rank("pp"), mesh.get_local_rank("dp_shard")
        config = ModelConfig(dim=64, n_layers=4, n_heads=4, vocab_size=128, max_seq_len=seq)
        torch.manual_seed(0)
        reference = Transformer(config)
        stage_module = build_stage_module(config, pp_rank=pp_rank, pp_size=2)
        own = stage_module.state_dict()
        subset = {k: v for k, v in reference.state_dict().items() if k in own}
        stage_module.load_state_dict(subset, strict=True)
        fp32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
        apply_fsdp2(stage_module, mesh, mp_policy=fp32)
        stage = build_pipeline_stage(
            stage_module,
            mesh,
            torch.device("cpu"),
            batch_size=per_dp_batch // n_micro,
            seq_len=seq,
            param_dtype=torch.float32,
        )
        schedule = build_pipeline_schedule(
            stage, n_microbatches=n_micro, loss_fn=loss_fn, schedule="1f1b"
        )

        generator = torch.Generator().manual_seed(7)
        tokens = torch.randint(0, config.vocab_size, (2 * per_dp_batch, seq), generator=generator)
        labels = torch.randint(0, config.vocab_size, (2 * per_dp_batch, seq), generator=generator)
        ids: dict[str, torch.Tensor] = {}
        if with_ids:
            half = seq // 2
            doc_ids = torch.tensor([[0] * half + [1] * half] * (2 * per_dp_batch))
            groups = torch.full_like(doc_ids, -1)
            groups[:, :4] = 0
            groups[:, half : half + 4] = 1
            ids = {"doc_ids": doc_ids, "attention_group_ids": groups}
            with torch.no_grad():
                causal = reference(tokens, doc_ids=doc_ids)
                assert not torch.allclose(reference(tokens, **ids), causal, rtol=1e-3, atol=1e-3)
        rows = slice(dp_rank * per_dp_batch, (dp_rank + 1) * per_dp_batch)
        own_ids = {key: value[rows] for key, value in ids.items()}
        if pp_rank == 0:
            schedule.step(tokens[rows], target=labels[rows], losses=[], **own_ids)
        else:
            schedule.step(target=labels[rows], losses=[], **own_ids)
        norm = clip_grad_norm_(stage_module, 0.05, pp_group=mesh["pp"].get_group())

        loss_fn(reference(tokens, **ids), labels).backward()
        ref_norm = clip_grad_norm_(reference, 0.05)
        torch.testing.assert_close(norm, ref_norm, rtol=2e-4, atol=0.0)
        for name, p in stage_module.named_parameters():
            torch.testing.assert_close(
                p.grad.full_tensor(), reference.get_parameter(name).grad, rtol=2e-4, atol=2e-5
            )


def _check_compiled_stage_sync(rank: int, world: int, port: int, grad_reduce: str = "fp32") -> None:
    """``build_model``'s pp=2 x dp_shard=2 stage syncs as often compiled as eager.

    Each build runs three steps of four microbatches and counts its stage's FSDP2
    all-gathers and reduce-scatters in the two after the first, which also infers the
    stage's shapes. The schedule holds off FSDP2's reshard after each microbatch's
    backward only for a stage it sees as an ``FSDPModule``, and its reduce-scatter too
    unless ``grad_reduce``, the ``train.grad_reduce_dtype``, is ``"bf16"``, which builds
    a stage that reduce-scatters after every microbatch's backward. A backend that
    records each graph it is given and runs it as captured stands in for Inductor: what
    the schedule does depends on the stage's type, not on the code a backend generates,
    and the recorded graphs show the compiled build ran compiled code.
    """
    import functools
    from collections.abc import Callable
    from typing import Any
    from unittest import mock

    import torch.nn.functional as F
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group

    import kempnerforge.distributed.pipeline_parallel as pp
    from kempnerforge.config.schema import DistributedConfig, JobConfig, ModelConfig, TrainConfig
    from kempnerforge.training.entry import build_model
    from kempnerforge.training.runtime import RuntimeContext

    def loss_fn(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(out.flatten(0, 1).float(), target.flatten())

    graphs: list[torch.fx.GraphModule] = []
    stages: list[Any] = []
    build_stage = pp.build_pipeline_stage

    def record_graph(gm: torch.fx.GraphModule, example_inputs: list) -> Callable[..., Any]:
        """Keep the graph and run it as captured, as the ``eager`` backend does."""
        graphs.append(gm)
        return gm.forward

    def record_stage(*args: Any, **kwargs: Any) -> Any:
        """Build the pipeline stage and keep it, so its ``submod`` can be read."""
        stages.append(build_stage(*args, **kwargs))
        return stages[-1]

    micro, n_micro, seq = 2, 4, 32
    gather, reduce = _fsdp_param_group.foreach_all_gather, _fsdp_param_group.foreach_reduce
    with (
        gloo_group(rank, world, port),
        mock.patch.object(torch, "compile", functools.partial(torch.compile, backend=record_graph)),
        mock.patch.object(pp, "build_pipeline_stage", record_stage),
        mock.patch.object(_fsdp_param_group, "foreach_all_gather", wraps=gather) as all_gathers,
        mock.patch.object(_fsdp_param_group, "foreach_reduce", wraps=reduce) as reduce_scatters,
    ):
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("pp", "dp_shard"))
        runtime = RuntimeContext(
            rank=rank,
            local_rank=rank,
            world_size=world,
            device=torch.device("cpu"),
            device_mesh=mesh,
        )
        generator = torch.Generator().manual_seed(rank)
        per_step: dict[bool, list[tuple[int, int]]] = {}
        captured: dict[bool, int] = {}
        for compiled in (False, True):
            config = JobConfig(
                model=ModelConfig(dim=64, n_layers=4, n_heads=4, vocab_size=128, max_seq_len=seq),
                train=TrainConfig(
                    batch_size=micro,
                    seq_len=seq,
                    grad_accum_steps=n_micro,
                    compile_model=compiled,
                    compute_precision="fp32",
                    grad_reduce_dtype=grad_reduce,
                ),
                distributed=DistributedConfig(pp=2, dp_shard=2),
            )
            model, pipeline = build_model(config, runtime, loss_fn)
            assert pipeline is not None
            graphs.clear()
            counts = []
            for _ in range(3):
                tokens = torch.randint(0, 128, (micro * n_micro, seq), generator=generator)
                labels = torch.randint(0, 128, (micro * n_micro, seq), generator=generator)
                before = all_gathers.call_count, reduce_scatters.call_count
                if pipeline.rank == 0:
                    pipeline.schedule.step(tokens, target=labels, losses=[])
                else:
                    pipeline.schedule.step(target=labels, losses=[])
                counts.append(
                    (all_gathers.call_count - before[0], reduce_scatters.call_count - before[1])
                )
                model.zero_grad(set_to_none=True)
            per_step[compiled] = counts[1:]
            captured[compiled] = len(graphs)
        units = sum(isinstance(m, FSDPModule) for m in model.modules())
        reduces = units * (n_micro if grad_reduce == "bf16" else 1)
        assert per_step[True] == per_step[False] == [(units, reduces)] * 2, per_step
        assert captured[False] == 0 < captured[True], captured
        assert stages[-1].submod is model and isinstance(model, FSDPModule)
        assert isinstance(stages[-1], pp._ReduceEachMicrobatchStage) == (grad_reduce == "bf16")


class TestClipAcrossPipelineStages:
    @pytest.mark.parametrize("world", [2, 4])
    def test_every_stage_clips_with_the_whole_model_norm(self, world):
        """Each stage returns the model's norm, and the clipped model norm is ``max_norm``."""
        spawn(_check_stage, world, True, None)

    def test_without_the_group_each_stage_clips_alone(self):
        """Alone, each stage reaches ``max_norm``, so the model ends at sqrt(pp) times it."""
        spawn(_check_stage, 2, False, None)

    def test_a_stage_without_gradients_still_joins(self):
        """A stage with no gradients takes part in the sum instead of hanging the others."""
        spawn(_check_stage, 2, True, 1)

    def test_one_stage_matches_the_plain_path(self):
        spawn(_check_stage, 1, True, None)

    def test_row_sharded_stages_match_one_process(self):
        """With pp=2 x dp_shard=2 the norm is reduced over the shards and over the stages."""
        spawn(_check_sharded_stage, 4)

    def test_pipeline_step_with_fsdp2_matches_one_process(self):
        """Gradients from a real pipeline step with FSDP2 clip exactly as one process's do."""
        spawn(_check_pipeline_step, 4)

    def test_packed_pipeline_step_with_group_ids_matches_one_process(self):
        """Doc and group ids reach every stage as schedule kwargs, so the step's gradients
        match one process's given the same ids."""
        spawn(_check_pipeline_step, 4, True)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
    def test_half_precision_stages_clip_with_the_fp32_norm(self, dtype):
        """Stage norms far above 256 neither overflow in fp16 nor round in bf16."""
        spawn(_check_stage, 2, True, None, dtype)

    def test_half_precision_row_sharded_stages_clip_with_the_fp32_norm(self):
        """fp16 DTensor gradients reduce their partial norms in fp32 as well."""
        spawn(_check_sharded_stage, 4, torch.float16)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["fp32", "fp16"])
    @pytest.mark.parametrize("pp", [1, 2])
    def test_tp_sharded_stages_match_one_process(self, pp, dtype):
        """Colwise, Rowwise and plain gradients are reduced over tp, then over the stages.

        With ``pp=1`` there is no group, and the two meshes take the mixed-mesh path.
        """
        spawn(_check_tp_stage, 2 * pp, pp, dtype)

    def test_fp64_stages_keep_an_fp64_norm(self):
        """fp64 gradients clip with an fp64 norm instead of failing to narrow to fp32."""
        spawn(_check_fp64_stage, 2)


class TestCompiledStageSync:
    def test_a_compiled_stage_syncs_once_per_step_as_an_eager_one(self):
        """With ``train.compile_model`` the schedule still holds the FSDP2 stage, so each unit
        is all-gathered and reduce-scattered once per step, not once per microbatch."""
        spawn(_check_compiled_stage_sync, 4)

    def test_a_compiled_bf16_reduce_stage_reduces_each_microbatch_as_an_eager_one(self):
        """With ``train.grad_reduce_dtype = "bf16"`` a compiled stage is built as the stage
        that reduces every microbatch, as an eager one is: each unit is all-gathered once
        per step and reduce-scattered once per microbatch."""
        spawn(_check_compiled_stage_sync, 4, "bf16")
