"""``train.grad_reduce_dtype`` and ``vision_encoder.grad_reduce_dtype``.

The config fields, the FSDP2 policies the VLM build gives each unit (two gloo ranks on CPU),
and the refusals where FSDP2 wraps nothing to reduce. That a bf16 policy reduces in bf16 is
checked on GPUs in ``tests/distributed/test_fsdp.py``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch.distributed._composable.fsdp import FSDPModule
from torch.distributed.device_mesh import init_device_mesh

from kempnerforge.config.adapter import AdapterConfig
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
from kempnerforge.training.entry import _refuse_unused_grad_reduce_dtype
from tests.gloo_ranks import gloo_group, spawn

ENCODER = "test_grad_reduce_linear"
TOKENS = 4
TEXT_LEN = 8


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
) -> nn.Module:
    torch.manual_seed(0)
    return build_parallel_model(
        ModelConfig(dim=32, n_layers=2, n_heads=4, vocab_size=128, max_seq_len=32),
        torch.device("cpu"),
        mesh,
        vision_config=encoder,
        adapter_config=AdapterConfig(),
        vlm_config=VLMConfig(
            max_text_len=TEXT_LEN,
            freeze=[FreezeSpec("vision_encoder", True)] if frozen else [],
        ),
        mp_policy=default_mp_policy(torch.bfloat16, lm_reduce),
        param_dtype=torch.float32,
    )


def test_train_config_defaults_to_fp32_and_maps_bf16() -> None:
    assert TrainConfig().grad_reduce_dtype == "fp32"
    assert TrainConfig().reduce_dtype == torch.float32
    assert TrainConfig(grad_reduce_dtype="bf16").reduce_dtype == torch.bfloat16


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
        (None, "bf16", torch.bfloat16, None),
        (None, "fp32", torch.bfloat16, (torch.bfloat16, torch.float32)),
        (None, "bf16", torch.float32, (torch.bfloat16, torch.bfloat16)),
        ("fp32", "fp32", torch.bfloat16, (torch.float32, torch.float32)),
        ("bf16", "bf16", torch.float32, (torch.bfloat16, torch.bfloat16)),
        ("fp32", "bf16", torch.float32, (torch.float32, torch.bfloat16)),
    ],
)
def test_encoder_policy_reduces_in_its_own_dtype(
    compute: str | None,
    encoder_reduce: str,
    lm_reduce: torch.dtype,
    expected: tuple[torch.dtype, torch.dtype] | None,
) -> None:
    """The encoder reduces in its own dtype; it shares the LM's policy only when nothing differs."""
    lm = default_mp_policy(torch.bfloat16, lm_reduce)
    config = VisionEncoderConfig(mixed_precision=compute, grad_reduce_dtype=encoder_reduce)  # type: ignore[arg-type]
    policy = _encoder_mp_policy(lm, config)
    if expected is None:
        assert policy is None
    else:
        assert policy is not None
        assert (policy.param_dtype, policy.reduce_dtype) == expected
        assert policy.cast_forward_inputs


def test_unwrapped_model_refuses_a_bf16_reduce() -> None:
    _refuse_unused_grad_reduce_dtype("fp32", nn.Linear(2, 2))
    with pytest.raises(ValueError, match="train.grad_reduce_dtype = 'bf16' has no effect"):
        _refuse_unused_grad_reduce_dtype("bf16", nn.Linear(2, 2))


def test_build_without_a_mesh_refuses_a_bf16_encoder_reduce(linear_encoder: str) -> None:
    with pytest.raises(ValueError, match="vision_encoder.grad_reduce_dtype = 'bf16' has no effect"):
        _build(
            None, torch.float32, VisionEncoderConfig(type=linear_encoder, grad_reduce_dtype="bf16")
        )


def _reduce_dtypes(model: nn.Module) -> dict[str, str]:
    """Each FSDP2 unit's policy reduce dtype, by the unit's module name."""
    return {
        name: str(module._get_fsdp_state()._mp_policy.reduce_dtype)  # type: ignore[attr-defined]
        for name, module in model.named_modules()
        if isinstance(module, FSDPModule)
    }


def _check_policies(rank: int, world: int, port: int, out: str) -> None:
    with gloo_group(rank, world, port):
        registry.register("vision_encoder", ENCODER, _build_linear)
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp_shard",))
        results: dict[str, Any] = {}
        cases = {
            "default": (torch.float32, VisionEncoderConfig(type=ENCODER)),
            "lm_bf16": (torch.bfloat16, VisionEncoderConfig(type=ENCODER)),
            "both_bf16": (
                torch.bfloat16,
                VisionEncoderConfig(type=ENCODER, mixed_precision="bf16", grad_reduce_dtype="bf16"),
            ),
            "encoder_fp32_lm_bf16": (
                torch.bfloat16,
                VisionEncoderConfig(type=ENCODER, mixed_precision="fp32"),
            ),
        }
        for key, (lm_reduce, encoder) in cases.items():
            results[key] = _reduce_dtypes(_build(mesh, lm_reduce, encoder))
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
def policies(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    out = tmp_path_factory.mktemp("grad_reduce") / "results.json"
    spawn(_check_policies, 2, str(out))
    return json.loads(out.read_text())


def _parts(result: dict[str, str]) -> dict[str, set[str]]:
    groups: dict[str, set[str]] = {"transformer": set(), "adapter": set(), "vision_encoder": set()}
    for name, dtype in result.items():
        groups[name.split(".")[0]].add(dtype)
    return groups


@pytest.mark.parametrize(
    ("case", "lm", "encoder"),
    [
        ("default", "torch.float32", "torch.float32"),
        ("lm_bf16", "torch.bfloat16", "torch.float32"),
        ("both_bf16", "torch.bfloat16", "torch.bfloat16"),
        ("encoder_fp32_lm_bf16", "torch.bfloat16", "torch.float32"),
    ],
)
def test_build_gives_each_unit_its_reduce_dtype(
    policies: dict[str, Any], case: str, lm: str, encoder: str
) -> None:
    """The transformer and adapter reduce in the train dtype, the encoder in its own."""
    parts = _parts(policies[case])
    assert parts["transformer"] == {lm}
    assert parts["adapter"] == {lm}
    assert parts["vision_encoder"] == {encoder}


def test_frozen_encoder_refuses_a_bf16_reduce(policies: dict[str, Any]) -> None:
    assert "vision_encoder.grad_reduce_dtype = 'bf16' has no effect" in policies["frozen"]
