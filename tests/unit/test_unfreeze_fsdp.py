"""How the build treats a vision encoder by what the freeze specs and stages let it train."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from kempnerforge.config.registry import registry
from kempnerforge.model.vision import VisionEncoder
from tests.gloo_ranks import gloo_group, spawn

_ENCODER = "trainable_for_unfreeze_tests"


class _TrainableEncoder(VisionEncoder):
    """Pools the image to a square grid and projects each cell's channels with one Linear."""

    def __init__(self, num_tokens: int, feature_dim: int) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.feature_dim = feature_dim
        self._side = int(num_tokens**0.5)
        self.proj = nn.Linear(3, feature_dim)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = F.adaptive_avg_pool2d(pixel_values.to(self.proj.weight.dtype), self._side)
        return self.proj(x.flatten(2).transpose(1, 2))


def _build_encoder(
    path: str = "", num_tokens: int | None = None, feature_dim: int | None = None, **_: Any
) -> VisionEncoder:
    return _TrainableEncoder(num_tokens or 4, feature_dim or 16)


def _register_encoder() -> None:
    if _ENCODER not in registry.list_vision_encoders():
        registry.register_vision_encoder(_ENCODER)(_build_encoder)


def _vlm_model(device_mesh: Any, vlm_config: Any, mp_policy: Any = None) -> nn.Module:
    from kempnerforge.config.adapter import AdapterConfig
    from kempnerforge.config.schema import ModelConfig
    from kempnerforge.config.vision import VisionEncoderConfig
    from kempnerforge.distributed.parallel import build_parallel_model

    _register_encoder()
    torch.manual_seed(0)
    return build_parallel_model(
        ModelConfig(dim=32, n_layers=1, n_heads=2, n_kv_heads=2, vocab_size=64, max_seq_len=16),
        torch.device("cpu"),
        device_mesh,
        vision_config=VisionEncoderConfig(type=_ENCODER, feature_dim=16, num_tokens=4),
        adapter_config=AdapterConfig(),
        vlm_config=vlm_config,
        mp_policy=mp_policy,
        param_dtype=torch.float32,
    )


def _batch(rank: int, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(100 * rank + step)
    pixels = torch.rand(1, 3, 8, 8, generator=generator) * 4 - 2 + 3 * rank
    return pixels, torch.randint(0, 64, (1, 8), generator=generator)


def _loss(model: nn.Module, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    pixels, tokens = batch
    logits, _ = model(pixels, tokens, tokens)
    return logits.float().square().mean()


def _live_grads(model: nn.Module) -> dict[str, torch.Tensor]:
    """A copy of each gradient the model's parameters hold, gathered whole from a DTensor."""
    from torch.distributed.tensor import DTensor

    return {
        name: (p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad).clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }


def _check_unfreeze(rank: int, world: int, port: int, unfreeze: bool) -> None:
    """Build a VLM whose encoder the build freezes, with bf16 compute over fp32 storage.

    Without a stage that unfreezes it, the encoder stays an unwrapped replica in eval mode.
    With one, it is FSDP2-wrapped and a step leaves it as it is. The stage runs where the
    training loop runs it, after the optimizer step and before ``zero_grad``:
    ``refresh_fsdp_dtypes`` unshards only the units that manage the parameters it gets and
    leaves every gradient the step left as it was. The next step's encoder gradients are
    fp32 and match an unsharded reference fed every rank's batch, which one rank's own
    batch would not.
    """
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy
    from torch.distributed.tensor import DTensor

    from kempnerforge.config.optimizer import OptimizerConfig
    from kempnerforge.config.vlm import FreezeSpec, FreezeStage, VLMConfig
    from kempnerforge.distributed.parallel import refresh_fsdp_dtypes
    from kempnerforge.training.freeze import apply_freeze_specs, trainable_for_the_run
    from kempnerforge.training.optimizer import build_optimizer

    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp_shard",))
        stage = FreezeStage(2, (FreezeSpec("vision_encoder", False),))
        vlm = VLMConfig(
            max_text_len=8,
            freeze=[FreezeSpec("vision_encoder")],
            freeze_schedule=[stage] if unfreeze else [],
        )
        bf16 = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        model = _vlm_model(mesh, vlm, bf16)
        encoder = list(model.vision_encoder.parameters())
        if not unfreeze:
            assert not any(isinstance(p, DTensor) for p in encoder)
            assert not model.vision_encoder.training
            return
        assert all(isinstance(p, DTensor) for p in encoder)
        with trainable_for_the_run(model, vlm):
            optimizer = build_optimizer(model, OptimizerConfig(lr=1e-2, fused=False))
        before = [p.full_tensor().clone() for p in encoder]

        _loss(model, _batch(rank, 0)).backward()
        optimizer.step()
        assert all(torch.equal(p.full_tensor(), b) for p, b in zip(encoder, before, strict=True))
        held = _live_grads(model)
        assert any(name.startswith("transformer") for name in held)

        apply_freeze_specs(model, stage.specs, vlm.module_patterns)
        unsharded: list = []
        unshard = FSDPModule.unshard

        def recording_unshard(self, *args, **kwargs):
            unsharded.append(self)
            return unshard(self, *args, **kwargs)

        block = next(
            m
            for m in model.transformer.modules()
            if isinstance(m, FSDPModule) and m is not model.transformer
        )
        FSDPModule.unshard = recording_unshard
        try:
            refresh_fsdp_dtypes(model, encoder)
            refresh_fsdp_dtypes(model, list(block.parameters()))
        finally:
            FSDPModule.unshard = unshard
        assert unsharded == [model.vision_encoder, block]
        after = _live_grads(model)
        assert after.keys() == held.keys()
        assert [name for name in held if not torch.equal(after[name], held[name])] == []
        optimizer.zero_grad()

        weights = {
            name: (p.full_tensor() if isinstance(p, DTensor) else p).detach().clone()
            for name, p in model.named_parameters()
        }
        _loss(model, _batch(rank, 1)).backward()
        grads = [p.grad.full_tensor() for p in encoder]

        reference = _vlm_model(None, vlm)
        reference.load_state_dict(weights, strict=False)
        reference.requires_grad_(True)
        (sum(_loss(reference, _batch(r, 1)) for r in range(world)) / world).backward()
        expected = [p.grad.clone() for p in reference.vision_encoder.parameters()]
        reference.zero_grad()
        _loss(reference, _batch(rank, 1)).backward()
        local = [p.grad.clone() for p in reference.vision_encoder.parameters()]
        for grad, mean, own in zip(grads, expected, local, strict=True):
            assert grad.dtype == torch.float32
            assert (grad - mean).norm() <= 0.05 * mean.norm()
            assert (own - mean).norm() > 0.2 * mean.norm()

        optimizer.step()
        assert not any(
            torch.equal(p.full_tensor(), b) for p, b in zip(encoder, before, strict=True)
        )


class TestUnfreezeUnderFSDP2:
    @pytest.mark.parametrize("unfreeze", [True, False])
    def test_an_encoder_a_stage_unfreezes_is_sharded_and_trains_in_step(self, unfreeze):
        spawn(_check_unfreeze, 2, unfreeze)


def _build(freeze: list, schedule: list | None = None) -> nn.Module:
    from kempnerforge.config.vlm import VLMConfig

    return _vlm_model(
        None, VLMConfig(max_text_len=8, freeze=freeze, freeze_schedule=schedule or [])
    )


class TestEncoderMode:
    def test_an_encoder_frozen_for_the_whole_run_is_put_in_eval_mode(self):
        from kempnerforge.config.vlm import FreezeSpec

        model = _build([FreezeSpec("vision_encoder")])
        assert not model.vision_encoder.training

    def test_a_partly_unfrozen_encoder_stays_in_train_mode(self):
        from kempnerforge.config.vlm import FreezeSpec

        freeze = [FreezeSpec("vision_encoder"), FreezeSpec("vision_encoder.proj.bias", False)]
        model = _build(freeze)
        assert model.vision_encoder.training
        assert [p.requires_grad for p in model.vision_encoder.parameters()] == [False, True]

    def test_an_encoder_a_stage_unfreezes_starts_in_eval_mode(self):
        from kempnerforge.config.vlm import FreezeSpec, FreezeStage

        stage = FreezeStage(5, (FreezeSpec("vision_encoder", False),))
        model = _build([FreezeSpec("vision_encoder")], [stage])
        assert not model.vision_encoder.training
        assert model.training and model.adapter.training and model.transformer.training
        assert not any(p.requires_grad for p in model.vision_encoder.parameters())
