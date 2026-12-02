"""``train.grad_reduce_dtype`` and ``vision_encoder.grad_reduce_dtype``.

The config fields, the refusals where FSDP2 wraps nothing to reduce, and, on gloo ranks on
CPU, the FSDP2 policies and pipeline stage the training build (``entry.build_model``) gives
each unit and which units ``maybe_no_sync`` turns the sync off for. That a bf16 policy reduces in
bf16, and that the running sum over micro-steps then stays in the master dtype, is checked on
GPUs in ``tests/distributed/test_fsdp.py`` and ``tests/distributed/test_pp.py``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch.distributed._composable.fsdp import FSDPModule, MixedPrecisionPolicy
from torch.distributed.device_mesh import init_device_mesh

from kempnerforge.config.adapter import AdapterConfig
from kempnerforge.config.distributed import DistributedConfig
from kempnerforge.config.job import JobConfig
from kempnerforge.config.model import ModelConfig
from kempnerforge.config.registry import registry
from kempnerforge.config.training import TrainConfig
from kempnerforge.config.vision import VisionEncoderConfig
from kempnerforge.config.vlm import FreezeSpec, VLMConfig
from kempnerforge.distributed.parallel import (
    _encoder_mp_policy,
    build_parallel_model,
    default_mp_policy,
)
from kempnerforge.model.vision import VisionEncoder
from kempnerforge.training.grad import maybe_no_sync
from kempnerforge.training.runtime import RuntimeContext
from tests.gloo_ranks import gloo_group, spawn

ENCODER = "test_grad_reduce_linear"
TOKENS = 4
TEXT_LEN = 8
MODEL = ModelConfig(dim=32, n_layers=2, n_heads=4, vocab_size=128, max_seq_len=32)


class _LinearEncoder(VisionEncoder):
    """Patch features from one Linear over flattened pixels."""

    def __init__(self) -> None:
        super().__init__()
        self.num_tokens = TOKENS
        self.feature_dim = 16
        self.proj = nn.Linear(3 * 4 * 4 // TOKENS, self.feature_dim)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.proj(pixel_values.flatten(1).view(pixel_values.shape[0], TOKENS, -1))


def _build_linear(path: str = "", **_: Any) -> VisionEncoder:
    return _LinearEncoder()


@pytest.fixture
def linear_encoder() -> Iterator[str]:
    registry.register("vision_encoder", ENCODER, _build_linear)
    yield ENCODER
    registry._get_store("vision_encoder").pop(ENCODER)


def _build(
    mesh,
    lm_reduce: torch.dtype,
    encoder: VisionEncoderConfig,
    frozen: bool = False,
    mp_policy: MixedPrecisionPolicy | None = None,
) -> nn.Module:
    torch.manual_seed(0)
    return build_parallel_model(
        MODEL,
        torch.device("cpu"),
        mesh,
        vision_config=encoder,
        adapter_config=AdapterConfig(),
        vlm_config=VLMConfig(
            max_text_len=TEXT_LEN,
            freeze=[FreezeSpec("vision_encoder", True)] if frozen else [],
        ),
        mp_policy=mp_policy or default_mp_policy(torch.bfloat16, lm_reduce),
        param_dtype=torch.float32,
    )


def _job(
    world: int,
    distributed: DistributedConfig,
    train_reduce: str = "fp32",
    encoder_reduce: str | None = None,
    encoder_type: str = "random",
) -> JobConfig:
    """A job config, text-only unless ``encoder_reduce`` is given, validated for ``world``."""
    vlm = encoder_reduce is not None
    config = JobConfig(
        model=MODEL,
        train=TrainConfig(
            batch_size=2,
            seq_len=16,
            compile_model=False,
            grad_reduce_dtype=train_reduce,  # type: ignore[arg-type]
        ),
        distributed=distributed,
        vision_encoder=(
            VisionEncoderConfig(
                type=encoder_type,
                feature_dim=16,
                num_tokens=TOKENS,
                grad_reduce_dtype=encoder_reduce,  # type: ignore[arg-type]
            )
            if vlm
            else None
        ),
        vlm=VLMConfig(max_text_len=TEXT_LEN, freeze=[]) if vlm else None,
    )
    config.validate(world)
    return config


def test_train_config_defaults_to_fp32_and_maps_bf16() -> None:
    assert TrainConfig().grad_reduce_dtype == "fp32"
    assert TrainConfig().reduce_dtype == torch.float32
    assert TrainConfig(grad_reduce_dtype="bf16").reduce_dtype == torch.bfloat16
    assert not TrainConfig().reduces_every_micro_step
    assert TrainConfig(grad_reduce_dtype="bf16").reduces_every_micro_step


def test_vision_config_defaults_to_fp32_and_maps_bf16() -> None:
    assert VisionEncoderConfig().grad_reduce_dtype == "fp32"
    assert VisionEncoderConfig().reduce_dtype == torch.float32
    assert VisionEncoderConfig(grad_reduce_dtype="bf16").reduce_dtype == torch.bfloat16


@pytest.mark.parametrize("value", ["fp16", "float32", ""])
def test_configs_refuse_other_values(value: str) -> None:
    with pytest.raises(ValueError, match="train.grad_reduce_dtype"):
        TrainConfig(grad_reduce_dtype=value)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="vision_encoder.grad_reduce_dtype"):
        VisionEncoderConfig(grad_reduce_dtype=value)  # type: ignore[arg-type]


def test_default_policy_is_unchanged() -> None:
    policy = default_mp_policy(torch.bfloat16)
    assert (policy.param_dtype, policy.reduce_dtype) == (torch.bfloat16, torch.float32)
    assert policy.cast_forward_inputs
    assert default_mp_policy(torch.bfloat16, torch.bfloat16).reduce_dtype == torch.bfloat16


@pytest.mark.parametrize(
    ("compute", "encoder_reduce", "lm_reduce", "expected"),
    [
        (None, "fp32", torch.float32, None),
        (None, "fp32", torch.bfloat16, None),
        (None, "bf16", torch.bfloat16, (torch.bfloat16, torch.bfloat16)),
        (None, "bf16", torch.float32, (torch.bfloat16, torch.bfloat16)),
        ("fp32", "fp32", torch.bfloat16, (torch.float32, torch.float32)),
        ("bf16", "bf16", torch.float32, (torch.bfloat16, torch.bfloat16)),
        ("fp32", "bf16", torch.float32, (torch.float32, torch.bfloat16)),
    ],
)
def test_encoder_policy_is_the_callers_unless_an_encoder_field_is_set(
    compute: str | None,
    encoder_reduce: str,
    lm_reduce: torch.dtype,
    expected: tuple[torch.dtype, torch.dtype] | None,
) -> None:
    """``build_parallel_model``'s own choice: ``None`` hands the encoder the caller's policy."""
    lm = default_mp_policy(torch.bfloat16, lm_reduce)
    config = VisionEncoderConfig(mixed_precision=compute, grad_reduce_dtype=encoder_reduce)  # type: ignore[arg-type]
    policy = _encoder_mp_policy(lm, config)
    if expected is None:
        assert policy is None
    else:
        assert policy is not None
        assert (policy.param_dtype, policy.reduce_dtype) == expected
        assert policy.cast_forward_inputs


@pytest.mark.parametrize(
    ("world", "distributed"),
    [(1, DistributedConfig()), (2, DistributedConfig(pp=2)), (4, DistributedConfig(pp=4))],
    ids=["one_gpu", "pp_only", "pp_only_4"],
)
def test_validate_refuses_a_bf16_train_reduce_without_a_data_parallel_mesh(
    world: int, distributed: DistributedConfig
) -> None:
    with pytest.raises(ValueError, match="train.grad_reduce_dtype = 'bf16' has no effect"):
        _job(world, distributed, "bf16")


def test_validate_refuses_a_bf16_encoder_reduce_on_one_gpu() -> None:
    with pytest.raises(ValueError, match="vision_encoder.grad_reduce_dtype = 'bf16' has no effect"):
        _job(1, DistributedConfig(), "fp32", "bf16")


@pytest.mark.parametrize(
    ("world", "distributed"),
    [
        (2, DistributedConfig()),
        (2, DistributedConfig(tp=2)),
        (2, DistributedConfig(dp_shard=1, dp_replicate=2)),
    ],
    ids=["dp_shard", "tp_only", "dp_replicate"],
)
def test_validate_takes_a_bf16_reduce_on_a_mesh_fsdp2_wraps(
    world: int, distributed: DistributedConfig
) -> None:
    """A tp-only mesh keeps a size-1 ``dp_shard`` dimension, so FSDP2 wraps it as well."""
    _job(world, distributed, "bf16")
    if distributed.tp == 1:
        _job(world, distributed, "bf16", "bf16")


def test_validate_takes_a_bf16_reduce_with_pipeline_and_data_parallelism() -> None:
    _job(4, DistributedConfig(pp=2, dp_shard=2), "bf16")


def test_validation_for_evaluation_takes_a_bf16_reduce_on_one_gpu() -> None:
    """``scripts/eval.py`` reduces no gradient, so it may evaluate a run's training config."""
    config = _job(2, DistributedConfig(), "bf16", "bf16")
    config.validate(1, training=False)
    with pytest.raises(ValueError, match="train.grad_reduce_dtype = 'bf16' and vision_encoder"):
        config.validate(1)


def test_validate_leaves_the_defaults_alone_on_one_gpu() -> None:
    _job(1, DistributedConfig())
    _job(1, DistributedConfig(), "fp32", "fp32")


def test_build_without_a_mesh_refuses_a_bf16_encoder_reduce(linear_encoder: str) -> None:
    with pytest.raises(ValueError, match="vision_encoder.grad_reduce_dtype = 'bf16' has no effect"):
        _build(
            None, torch.float32, VisionEncoderConfig(type=linear_encoder, grad_reduce_dtype="bf16")
        )


def _policies(model: nn.Module) -> dict[str, dict[str, str]]:
    """Each FSDP2 unit's policy, by the unit's module name."""
    out = {}
    for name, module in model.named_modules():
        if isinstance(module, FSDPModule):
            policy = module._get_fsdp_state()._mp_policy
            out[name or "<root>"] = {
                "param": str(policy.param_dtype),
                "reduce": str(policy.reduce_dtype),
                "output": str(policy.output_dtype),
                "cast": str(policy.cast_forward_inputs),
            }
    return out


def _sync_flags(model: nn.Module) -> dict[str, bool]:
    """Whether each FSDP2 unit reduces its gradients after this backward, by module name."""
    return {
        name or "<root>": all(
            group.reduce_grads for group in module._get_fsdp_state()._fsdp_param_groups
        )
        for name, module in model.named_modules()
        if isinstance(module, FSDPModule)
    }


def _sync_during_early_micro_step(
    wrapped: nn.Module, model: nn.Module | None = None
) -> dict[str, Any]:
    """Each unit's sync flag inside ``maybe_no_sync`` on the first of two micro-steps, and after."""
    model = model or wrapped
    with maybe_no_sync(wrapped, 0, 2):
        inside = _sync_flags(model)
    return {"inside": inside, "after": all(_sync_flags(model).values())}


def _runtime(rank: int, world: int, mesh) -> RuntimeContext:
    return RuntimeContext(
        rank=rank, local_rank=rank, world_size=world, device=torch.device("cpu"), device_mesh=mesh
    )


def _check_builds(rank: int, world: int, port: int, out: str) -> None:
    """Build through ``entry.build_model`` and ``build_parallel_model``; record the policies."""
    from kempnerforge.training.entry import build_model

    with gloo_group(rank, world, port):
        registry.register("vision_encoder", ENCODER, _build_linear)
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp_shard",))
        runtime = _runtime(rank, world, mesh)
        results: dict[str, Any] = {}
        jobs = {
            "text_fp32": ("fp32", None),
            "text_bf16": ("bf16", None),
            "vlm_default": ("fp32", "fp32"),
            "vlm_train_bf16": ("bf16", "fp32"),
            "vlm_encoder_bf16": ("fp32", "bf16"),
            "vlm_both_bf16": ("bf16", "bf16"),
        }
        for key, (train_reduce, encoder_reduce) in jobs.items():
            torch.manual_seed(0)
            config = _job(world, DistributedConfig(), train_reduce, encoder_reduce, ENCODER)
            model, pipeline = build_model(config, runtime, lambda logits, labels: logits.sum())
            assert pipeline is None
            results[key] = _policies(model)
            results[f"{key}_sync"] = _sync_during_early_micro_step(model)
            if key == "vlm_train_bf16":
                results[f"{key}_compiled_sync"] = _sync_during_early_micro_step(
                    torch.compile(model), model
                )
        probe = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, output_dtype=torch.float32
        )
        results["probe"] = _policies(
            _build(mesh, torch.bfloat16, VisionEncoderConfig(type=ENCODER), mp_policy=probe)
        )
        results["param_only_sync"] = _sync_during_early_micro_step(
            _build(
                mesh,
                torch.bfloat16,
                VisionEncoderConfig(type=ENCODER),
                mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16),
            )
        )
        results["no_cast_sync"] = _sync_during_early_micro_step(
            _build(
                mesh,
                torch.float32,
                VisionEncoderConfig(type=ENCODER),
                mp_policy=MixedPrecisionPolicy(),
            )
        )
        results["probe_expected"] = {
            "param": str(probe.param_dtype),
            "reduce": str(probe.reduce_dtype),
            "output": str(probe.output_dtype),
            "cast": str(probe.cast_forward_inputs),
        }
        try:
            _build(
                mesh,
                torch.float32,
                VisionEncoderConfig(type=ENCODER, grad_reduce_dtype="bf16"),
                frozen=True,
            )
            results["frozen"] = "built"
        except ValueError as error:
            results["frozen"] = str(error)
        if rank == 0:
            Path(out).write_text(json.dumps(results))


@pytest.fixture(scope="module")
def builds(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    out = tmp_path_factory.mktemp("grad_reduce") / "results.json"
    spawn(_check_builds, 2, str(out))
    return json.loads(out.read_text())


def _parts(result: dict[str, dict[str, str]]) -> dict[str, set[str]]:
    groups: dict[str, set[str]] = {}
    for name, policy in result.items():
        part = name.split(".")[0] if name.split(".")[0] in ("adapter", "vision_encoder") else "lm"
        groups.setdefault(part, set()).add(policy["reduce"])
    return groups


@pytest.mark.parametrize(
    ("case", "lm", "encoder"),
    [
        ("text_fp32", "torch.float32", None),
        ("text_bf16", "torch.bfloat16", None),
        ("vlm_default", "torch.float32", "torch.float32"),
        ("vlm_train_bf16", "torch.bfloat16", "torch.float32"),
        ("vlm_encoder_bf16", "torch.float32", "torch.bfloat16"),
        ("vlm_both_bf16", "torch.bfloat16", "torch.bfloat16"),
    ],
)
def test_training_build_gives_each_unit_its_reduce_dtype(
    builds: dict[str, Any], case: str, lm: str, encoder: str | None
) -> None:
    """``train.grad_reduce_dtype`` reaches the transformer and adapter, the encoder's field it."""
    parts = _parts(builds[case])
    assert parts["lm"] == {lm}
    if encoder is None:
        assert set(parts) == {"lm"}
    else:
        assert parts["adapter"] == {lm}
        assert parts["vision_encoder"] == {encoder}


@pytest.mark.parametrize(
    "case",
    [
        "text_fp32",
        "text_bf16",
        "vlm_default",
        "vlm_train_bf16",
        "vlm_encoder_bf16",
        "vlm_both_bf16",
    ],
)
def test_only_units_that_reduce_in_fp32_skip_the_sync(builds: dict[str, Any], case: str) -> None:
    """A unit that reduces in bf16 syncs on every micro-step; one that reduces in fp32 skips."""
    sync = builds[f"{case}_sync"]
    assert set(sync["inside"]) == set(builds[case])
    for name, synced in sync["inside"].items():
        assert synced == (builds[case][name]["reduce"] == "torch.bfloat16"), (name, synced)
    assert sync["after"]


def test_a_compiled_vlm_switches_its_units_one_by_one(builds: dict[str, Any]) -> None:
    assert builds["vlm_train_bf16_compiled_sync"] == builds["vlm_train_bf16_sync"]
    inside = builds["vlm_train_bf16_sync"]["inside"]
    assert not inside["vision_encoder"]
    assert inside["adapter"] and inside["transformer"]


def test_a_callers_policy_reaches_an_encoder_with_default_fields(builds: dict[str, Any]) -> None:
    """With both new fields at their defaults the encoder gets the caller's policy unchanged."""
    encoder = [policy for name, policy in builds["probe"].items() if name == "vision_encoder"]
    assert encoder == [builds["probe_expected"]]


def test_a_bf16_param_dtype_without_a_reduce_dtype_syncs_every_micro_step(
    builds: dict[str, Any],
) -> None:
    """FSDP2 reduces in ``param_dtype`` when ``reduce_dtype`` is unset, so that is a bf16 reduce."""
    assert all(builds["param_only_sync"]["inside"].values())
    assert not any(builds["no_cast_sync"]["inside"].values())


def test_frozen_encoder_refuses_a_bf16_reduce(builds: dict[str, Any]) -> None:
    assert "vision_encoder.grad_reduce_dtype = 'bf16' has no effect" in builds["frozen"]


def _check_pipeline_builds(rank: int, world: int, port: int, out: str) -> None:
    """Build a pp=2 x dp_shard=2 stage through ``entry.build_model`` with each reduce dtype."""
    from kempnerforge.distributed.pipeline_parallel import _ReduceEachMicrobatchStage
    from kempnerforge.training.entry import build_model

    with gloo_group(rank, world, port):
        distributed = DistributedConfig(pp=2, dp_shard=2)
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("pp", "dp_shard"))
        results: dict[str, Any] = {}
        for reduce in ("fp32", "bf16"):
            torch.manual_seed(0)
            config = _job(world, distributed, reduce)
            config.train.grad_accum_steps = 2
            model, pipeline = build_model(
                config, _runtime(rank, world, mesh), lambda logits, labels: logits.sum()
            )
            assert pipeline is not None
            stage = pipeline.schedule._stage
            results[reduce] = {
                "reduces": sorted({p["reduce"] for p in _policies(model).values()}),
                "per_microbatch": isinstance(stage, _ReduceEachMicrobatchStage),
            }
        if rank == 0:
            Path(out).write_text(json.dumps(results))


def test_pipeline_build_reduces_each_microbatch_only_in_bf16(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    out = tmp_path_factory.mktemp("grad_reduce_pp") / "results.json"
    spawn(_check_pipeline_builds, 4, str(out))
    results = json.loads(out.read_text())
    assert results["fp32"] == {"reduces": ["torch.float32"], "per_microbatch": False}
    assert results["bf16"] == {"reduces": ["torch.bfloat16"], "per_microbatch": True}


def _check_stage_backward(rank: int, world: int, port: int) -> None:
    """Run two microbatch backwards through each stage class's ``backward_maybe_with_nosync``
    and its ``perform_reduce_grad``: the per-microbatch stage reduce-scatters every FSDP2 unit
    in each backward and nothing at the end, the stock stage nothing until the end, and both
    leave the same gradients. The fp32 reduce keeps the collectives within what gloo runs; the
    stage class, not the dtype, sets when they run."""
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.pipelining import PipelineStage
    from torch.distributed.tensor.debug import CommDebugMode

    from kempnerforge.distributed.pipeline_parallel import _ReduceEachMicrobatchStage

    def reduce_scatters(comm: CommDebugMode) -> int:
        return sum(n for op, n in comm.get_comm_counts().items() if "reduce_scatter" in str(op))

    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp_shard",))
        policy = default_mp_policy(torch.bfloat16, torch.float32)
        grads = {}
        for cls in (PipelineStage, _ReduceEachMicrobatchStage):
            torch.manual_seed(0)
            model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4))
            fully_shard(model[0], mesh=mesh, mp_policy=policy)
            fully_shard(model, mesh=mesh, mp_policy=policy)
            stage = object.__new__(cls)
            stage.submod = model
            gen = torch.Generator().manual_seed(rank)
            per_backward = []
            for _ in range(2):
                inputs = torch.randn(4, 8, generator=gen, requires_grad=True)
                loss = model(inputs).float().square().mean()
                with CommDebugMode() as comm:
                    input_grads, _ = stage.backward_maybe_with_nosync(
                        "full",
                        {"stage_output": loss, "output_grads": None, "input_values": [inputs]},
                    )
                per_backward.append(reduce_scatters(comm))
                assert input_grads[0] is not None
            with CommDebugMode() as comm:
                stage.perform_reduce_grad(2)
            at_end = reduce_scatters(comm)
            if cls is _ReduceEachMicrobatchStage:
                assert (per_backward, at_end) == ([2, 2], 0), (per_backward, at_end)
            else:
                assert (per_backward, at_end) == ([0, 0], 2), (per_backward, at_end)
            grads[cls] = [p.grad.full_tensor() for p in model.parameters()]
        for each, once in zip(grads[_ReduceEachMicrobatchStage], grads[PipelineStage], strict=True):
            torch.testing.assert_close(each, once, rtol=1e-5, atol=1e-7)


def test_the_per_microbatch_stage_reduces_in_each_backward() -> None:
    spawn(_check_stage_backward, 2)


def test_the_per_microbatch_stage_defers_a_module_fsdp2_does_not_wrap() -> None:
    """Without an FSDP2 submodule the stage runs ``PipelineStage``'s own backward."""
    from kempnerforge.distributed.pipeline_parallel import _ReduceEachMicrobatchStage

    stage = object.__new__(_ReduceEachMicrobatchStage)
    stage.submod = nn.Linear(4, 2)
    inputs = torch.randn(3, 4, requires_grad=True)
    loss = stage.submod(inputs).square().mean()
    input_grads, _ = stage.backward_maybe_with_nosync(
        "full", {"stage_output": loss, "output_grads": None, "input_values": [inputs]}
    )
    assert input_grads[0] is not None
    assert all(p.grad is not None for p in stage.submod.parameters())
