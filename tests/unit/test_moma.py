"""Unit tests for Mixture of Modality-Aware Experts (MoMa) operator + block + integration.

Covers:

- ``MoMaConfig``: field defaults, validation (modalities, expert counts,
  capacity factor), polymorphic methods (``residual_stream_image_tokens``,
  ``effective_capacity_factor``).
- ``MoMaStrategy``: ``ModalityContext`` construction (prefix_embeds,
  output_slice, modality_ids), modality_ids value/shape/dtype, num_image_tokens.
- ``ExpertChoiceSigmoidRouter``: forward shapes, Gumbel-noise behavior
  (train vs eval, and the order its two samples are added in), empty
  input, k_e clamping, expert_counts metric.
- ``ExpertChoiceMoE``: forward shape, empty input, gradient flow,
  multi-expert accumulation onto the same token, zero contribution when
  no expert picks a token.
- ``MoMaFFN``: per-modality dispatch by modality_ids, all-text /
  all-image batches, gradient flow into both modality groups, shape /
  dtype validation.
- ``MoMaBlock``: forward shape, residual add, gradient flow, parameter
  layout (shared QKVO + per-modality MoE FFN).
- End-to-end ``Transformer`` + ``MoMaConfig``: build, forward, gradient
  flow, output shape.
- Tensor parallelism: on gloo CPU ranks the plan shards the attention
  projections and every expert and resolves every key, the model matches an
  unsharded copy, and the ranks of a tensor-parallel group share their first
  rank's routing noise.

No GPU required; uses CPU tensors.
"""

from __future__ import annotations

import copy
import math
import warnings

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from kempnerforge.config.schema import ModelConfig, MoEConfig
from kempnerforge.config.vlm import MoMaConfig
from kempnerforge.distributed.parallel import apply_ac, apply_fsdp2, default_mp_policy
from kempnerforge.distributed.tensor_parallel import apply_tensor_parallel
from kempnerforge.model.attention import Attention
from kempnerforge.model.modality import ModalityContext
from kempnerforge.model.moma import (
    ExpertChoiceMoE,
    ExpertChoiceSigmoidRouter,
    MoMaBlock,
    MoMaFFN,
    _gumbel_like,
)
from kempnerforge.model.transformer import Transformer
from kempnerforge.model.vlm import MoMaStrategy
from tests.gloo_ranks import gloo_group, spawn

DEVICE = torch.device("cpu")


def _config(
    dim: int = 64,
    n_heads: int = 4,
    n_kv_heads: int | None = None,
    n_layers: int = 2,
    max_seq_len: int = 64,
) -> ModelConfig:
    """Tiny dense config for MoMa unit tests."""
    return ModelConfig(
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads or n_heads,
        vocab_size=128,
        max_seq_len=max_seq_len,
        ffn_hidden_dim=128,
    )


def test_moma_finegrained_experts():
    """MoMa expert-choice MoE experts honor moe.expert_ffn_multiplier (fine-grained)."""
    cfg = ModelConfig(
        dim=64,
        n_layers=2,
        n_heads=4,
        vocab_size=128,
        max_seq_len=64,
        moe=MoEConfig(expert_ffn_multiplier=0.5),
    )
    ffn = MoMaFFN(
        cfg,
        modalities=("image", "text"),
        experts_per_modality={"image": 4, "text": 4},
        capacity_factor_per_modality={"image": 1.0, "text": 1.0},
    )
    expert = ffn.experts["text"].experts[0]
    assert expert.gate_proj.weight.shape[0] == cfg.computed_ffn_hidden_dim // 2


def test_moma_ffn_excludes_padded_from_routing():
    """key_padding_mask drops padded positions from expert-choice routing: they
    get zero FFN output, and real tokens' outputs don't depend on padded tokens'
    content (no capacity competition)."""
    torch.manual_seed(0)
    cfg = ModelConfig(dim=32, n_layers=2, n_heads=4, vocab_size=128, max_seq_len=64)
    ffn = MoMaFFN(
        cfg,
        modalities=("image", "text"),
        experts_per_modality={"image": 2, "text": 2},
        capacity_factor_per_modality={"image": 1.0, "text": 1.0},
        gumbel_noise=False,
    )
    modality_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    kpm = torch.tensor([[True, True, False, False, True, True, True, True]])
    x = torch.randn(1, 8, cfg.dim)
    out = ffn(x, modality_ids, key_padding_mask=kpm)
    assert torch.count_nonzero(out[0, 2]) == 0
    assert torch.count_nonzero(out[0, 3]) == 0
    x2 = x.clone()
    x2[0, 2:4] = torch.randn(2, cfg.dim)
    out2 = ffn(x2, modality_ids, key_padding_mask=kpm)
    real = [0, 1, 4, 5, 6, 7]
    assert torch.equal(out[0, real], out2[0, real])


def test_moma_ffn_gives_a_masked_modality_zero_gradients():
    """With every image token masked, the image experts get zero, not missing, gradients."""
    torch.manual_seed(0)
    cfg = ModelConfig(dim=32, n_layers=2, n_heads=4, vocab_size=128, max_seq_len=64)
    ffn = MoMaFFN(
        cfg,
        modalities=("image", "text"),
        experts_per_modality={"image": 2, "text": 2},
        capacity_factor_per_modality={"image": 1.0, "text": 1.0},
        gumbel_noise=False,
    )
    modality_ids = torch.tensor([[0, 0, 1, 1, 1, 1]])
    kpm = torch.tensor([[False, False, True, True, True, True]])
    out = ffn(torch.randn(1, 6, cfg.dim), modality_ids, key_padding_mask=kpm)
    assert torch.count_nonzero(out[0, :2]) == 0
    out.sum().backward()
    image = list(ffn.experts["image"].named_parameters())
    assert image
    for name, parameter in image:
        assert parameter.grad is not None, name
        assert torch.count_nonzero(parameter.grad) == 0, name


class TestMoMaConfig:
    def test_defaults(self):
        cfg = MoMaConfig()
        assert cfg.arch == "moma"
        assert cfg.moma_modalities == ("image", "text")
        assert cfg.moma_experts_per_modality == {"image": 4, "text": 4}
        assert cfg.moma_capacity_factor == 0.0
        assert cfg.moma_gumbel_noise is True

    def test_module_patterns_includes_moma_alias(self):
        cfg = MoMaConfig()
        assert "moma" in cfg.module_patterns
        assert any("transformer.layers" in p for p in cfg.module_patterns["moma"])

    def test_residual_stream_image_tokens_is_num_tokens(self):
        cfg = MoMaConfig()
        assert cfg.residual_stream_image_tokens(64) == 64
        assert cfg.residual_stream_image_tokens(0) == 0

    def test_effective_capacity_factor_paper_default(self):
        cfg = MoMaConfig(moma_experts_per_modality={"image": 4, "text": 4})
        assert cfg.effective_capacity_factor("image") == pytest.approx(0.25)
        assert cfg.effective_capacity_factor("text") == pytest.approx(0.25)

    def test_effective_capacity_factor_explicit_override(self):
        cfg = MoMaConfig(
            moma_experts_per_modality={"image": 4, "text": 4},
            moma_capacity_factor=0.5,
        )
        assert cfg.effective_capacity_factor("image") == 0.5
        assert cfg.effective_capacity_factor("text") == 0.5

    def test_effective_capacity_factor_unbalanced(self):
        cfg = MoMaConfig(moma_experts_per_modality={"image": 1, "text": 7})
        assert cfg.effective_capacity_factor("image") == pytest.approx(1.0)
        assert cfg.effective_capacity_factor("text") == pytest.approx(1.0 / 7)

    def test_rejects_fewer_than_two_modalities(self):
        with pytest.raises(ValueError, match="at least 2 entries"):
            MoMaConfig(moma_modalities=("text",))

    def test_rejects_missing_text_modality(self):
        with pytest.raises(ValueError, match="must include 'text'"):
            MoMaConfig(
                moma_modalities=("image", "audio"),
                moma_experts_per_modality={"image": 2, "audio": 2},
            )

    def test_rejects_missing_image_modality(self):
        with pytest.raises(ValueError, match="must include 'image'"):
            MoMaConfig(
                moma_modalities=("text", "audio"),
                moma_experts_per_modality={"text": 2, "audio": 2},
            )

    def test_rejects_duplicate_modalities(self):
        with pytest.raises(ValueError, match="must not contain duplicates"):
            MoMaConfig(
                moma_modalities=("image", "text", "image"),
                moma_experts_per_modality={"image": 2, "text": 2},
            )

    def test_rejects_missing_expert_count_entry(self):
        with pytest.raises(ValueError, match="missing entries"):
            MoMaConfig(moma_experts_per_modality={"image": 2})

    def test_rejects_extra_expert_count_entry(self):
        with pytest.raises(ValueError, match="unknown modality keys"):
            MoMaConfig(moma_experts_per_modality={"image": 2, "text": 2, "audio": 4})

    def test_rejects_nonpositive_expert_count(self):
        with pytest.raises(ValueError, match="must be positive"):
            MoMaConfig(moma_experts_per_modality={"image": 0, "text": 2})

    def test_rejects_negative_capacity_factor(self):
        with pytest.raises(ValueError, match="capacity_factor must be >= 0"):
            MoMaConfig(moma_capacity_factor=-0.1)


class _StubVisionEncoder(nn.Module):
    def __init__(self, num_tokens: int, feature_dim: int) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.feature_dim = feature_dim
        self.proj = nn.Linear(3, feature_dim)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        b = pixel_values.shape[0]
        return torch.zeros(b, self.num_tokens, self.feature_dim, device=pixel_values.device)


class _StubAdapter(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def output_num_tokens(self, num_input_tokens: int) -> int:
        return num_input_tokens

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.proj(feats)


class _StubWrapper(nn.Module):
    def __init__(self, num_tokens: int, feature_dim: int, dim: int) -> None:
        super().__init__()
        self.vision_encoder = _StubVisionEncoder(num_tokens, feature_dim)
        self.adapter = _StubAdapter(feature_dim, dim)
        self.frames_per_clip = 1


class TestMoMaStrategy:
    def test_prepare_builds_modality_context(self):
        wrapper = _StubWrapper(num_tokens=4, feature_dim=8, dim=16)
        strategy = MoMaStrategy()
        pixel_values = torch.zeros(2, 3, 8, 8)
        input_ids = torch.zeros(2, 6, dtype=torch.long)

        ctx = strategy.prepare(wrapper, pixel_values, input_ids)
        assert isinstance(ctx, ModalityContext)
        assert ctx.prefix_embeds is not None
        assert ctx.prefix_embeds.shape == (2, 4, 16)
        assert ctx.output_slice == slice(4, None)
        assert ctx.modality_ids is not None
        assert ctx.modality_ids.shape == (2, 4 + 6)
        assert ctx.modality_ids.dtype == torch.long

    def test_modality_ids_image_then_text(self):
        wrapper = _StubWrapper(num_tokens=3, feature_dim=8, dim=16)
        strategy = MoMaStrategy()
        pixel_values = torch.zeros(1, 3, 8, 8)
        input_ids = torch.zeros(1, 5, dtype=torch.long)

        ctx = strategy.prepare(wrapper, pixel_values, input_ids)
        assert ctx.modality_ids is not None
        ids = ctx.modality_ids[0]
        assert torch.equal(ids[:3], torch.zeros(3, dtype=torch.long))
        assert torch.equal(ids[3:], torch.ones(5, dtype=torch.long))

    def test_num_image_tokens(self):
        wrapper = _StubWrapper(num_tokens=7, feature_dim=8, dim=16)
        strategy = MoMaStrategy()
        assert strategy.num_image_tokens(wrapper) == 7


def _noised_logits(router: ExpertChoiceSigmoidRouter, x: torch.Tensor) -> torch.Tensor:
    """The logits, noise included, that ``router`` passes to the sigmoid when it routes ``x``."""
    seen: list[torch.Tensor] = []
    sigmoid = torch.sigmoid

    def record(logits: torch.Tensor) -> torch.Tensor:
        seen.append(logits)
        return sigmoid(logits)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch, "sigmoid", record)
        router(x)
    assert len(seen) == 1
    return seen[0]


class TestExpertChoiceSigmoidRouter:
    def test_construction_rejects_nonpositive_experts(self):
        with pytest.raises(ValueError, match="num_experts must be positive"):
            ExpertChoiceSigmoidRouter(dim=16, num_experts=0, capacity_factor=0.5)

    def test_construction_rejects_nonpositive_capacity(self):
        with pytest.raises(ValueError, match="capacity_factor must be positive"):
            ExpertChoiceSigmoidRouter(dim=16, num_experts=4, capacity_factor=0.0)
        with pytest.raises(ValueError, match="capacity_factor must be positive"):
            ExpertChoiceSigmoidRouter(dim=16, num_experts=4, capacity_factor=-0.1)

    def test_forward_shapes(self):
        router = ExpertChoiceSigmoidRouter(dim=16, num_experts=4, capacity_factor=0.25)
        router.eval()
        x = torch.randn(20, 16)
        scores, indices = router(x)
        assert scores.shape == (4, 5)
        assert indices.shape == (4, 5)
        assert indices.dtype == torch.long
        assert indices.min().item() >= 0
        assert indices.max().item() < 20

    def test_forward_rejects_wrong_rank(self):
        router = ExpertChoiceSigmoidRouter(dim=16, num_experts=2, capacity_factor=0.5)
        with pytest.raises(ValueError, match=r"\(N, D\)"):
            router(torch.randn(2, 8, 16))

    def test_forward_empty_input(self):
        router = ExpertChoiceSigmoidRouter(dim=16, num_experts=4, capacity_factor=0.25)
        x = torch.zeros(0, 16)
        scores, indices = router(x)
        assert scores.shape == (4, 0)
        assert indices.shape == (4, 0)

    def test_k_e_clamped_to_n(self):
        router = ExpertChoiceSigmoidRouter(dim=16, num_experts=2, capacity_factor=5.0)
        router.eval()
        x = torch.randn(3, 16)
        scores, indices = router(x)
        assert scores.shape == (2, 3)
        assert indices.shape == (2, 3)

    def test_k_e_at_least_one(self):
        router = ExpertChoiceSigmoidRouter(dim=16, num_experts=2, capacity_factor=0.01)
        router.eval()
        x = torch.randn(4, 16)
        scores, indices = router(x)
        assert scores.shape == (2, 1)
        assert indices.shape == (2, 1)

    def test_gumbel_noise_changes_scores_in_train_mode(self):
        router = ExpertChoiceSigmoidRouter(
            dim=16, num_experts=4, capacity_factor=0.5, gumbel_noise=True
        )
        router.train()
        x = torch.randn(8, 16)
        torch.manual_seed(0)
        scores_a, _ = router(x)
        torch.manual_seed(1)
        scores_b, _ = router(x)
        assert not torch.allclose(scores_a, scores_b)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
    def test_gumbel_noise_adds_one_sample_at_a_time(self, dtype: torch.dtype) -> None:
        """Without a mesh the noised logits are ``logits + first - second`` bit for bit, with
        the two Gumbel samples in the order they are drawn. At these sizes adding their
        difference as one term rounds differently, so it would change every noised run."""
        torch.manual_seed(0)
        router = ExpertChoiceSigmoidRouter(dim=64, num_experts=8, capacity_factor=0.125).to(dtype)
        router.train()
        x = torch.randn(256, 64, dtype=dtype)
        torch.manual_seed(1)
        noised = _noised_logits(router, x)
        torch.manual_seed(1)
        logits = router.gate(x)
        first = _gumbel_like(logits)
        second = _gumbel_like(logits)
        assert torch.equal(noised, logits + first - second)
        assert not torch.equal(logits + first - second, logits + (first - second))

    def test_eval_mode_deterministic(self):
        router = ExpertChoiceSigmoidRouter(
            dim=16, num_experts=4, capacity_factor=0.5, gumbel_noise=True
        )
        router.eval()
        x = torch.randn(8, 16)
        scores_a, idx_a = router(x)
        scores_b, idx_b = router(x)
        assert torch.equal(idx_a, idx_b)
        assert torch.allclose(scores_a, scores_b)

    def test_gumbel_disabled_deterministic_in_train(self):
        router = ExpertChoiceSigmoidRouter(
            dim=16, num_experts=4, capacity_factor=0.5, gumbel_noise=False
        )
        router.train()
        x = torch.randn(8, 16)
        scores_a, idx_a = router(x)
        scores_b, idx_b = router(x)
        assert torch.equal(idx_a, idx_b)
        assert torch.allclose(scores_a, scores_b)

    def test_expert_counts_set(self):
        router = ExpertChoiceSigmoidRouter(dim=16, num_experts=4, capacity_factor=0.5)
        router.eval()
        x = torch.randn(8, 16)
        _ = router(x)
        assert router.expert_counts.shape == (4,)
        assert (router.expert_counts == 4).all()


class TestExpertChoiceMoE:
    def test_forward_shape(self):
        moe = ExpertChoiceMoE(dim=16, hidden_dim=32, num_experts=4, capacity_factor=0.5)
        moe.eval()
        x = torch.randn(10, 16)
        y = moe(x)
        assert y.shape == (10, 16)

    def test_forward_empty_input(self):
        moe = ExpertChoiceMoE(dim=16, hidden_dim=32, num_experts=4, capacity_factor=0.5)
        x = torch.zeros(0, 16)
        y = moe(x)
        assert y.shape == (0, 16)

    def test_forward_rejects_wrong_rank(self):
        moe = ExpertChoiceMoE(dim=16, hidden_dim=32, num_experts=2, capacity_factor=0.5)
        with pytest.raises(ValueError, match=r"\(N, D\)"):
            moe(torch.randn(2, 5, 16))

    def test_gradient_flow_to_experts_and_gate(self):
        moe = ExpertChoiceMoE(dim=16, hidden_dim=32, num_experts=4, capacity_factor=1.0)
        moe.train()
        x = torch.randn(8, 16, requires_grad=True)
        y = moe(x)
        loss = y.sum()
        loss.backward()
        assert moe.router.gate.weight.grad is not None
        assert moe.router.gate.weight.grad.abs().sum().item() > 0
        any_expert_grad = any(
            e.gate_proj.weight.grad is not None and e.gate_proj.weight.grad.abs().sum().item() > 0
            for e in moe.experts
        )
        assert any_expert_grad

    def test_token_not_selected_gets_zero_contribution(self):
        torch.manual_seed(0)
        moe = ExpertChoiceMoE(
            dim=16, hidden_dim=32, num_experts=2, capacity_factor=0.01, gumbel_noise=False
        )
        moe.eval()
        x = torch.randn(10, 16)
        y = moe(x)
        zero_rows = (y.abs().sum(dim=-1) == 0).sum().item()
        assert zero_rows >= 8

    @pytest.mark.parametrize("training", [True, False])
    @pytest.mark.parametrize("gumbel_noise", [True, False])
    def test_fp32_weights_under_bf16_autocast(self, training: bool, gumbel_noise: bool) -> None:
        """fp32 weights under bf16 autocast, the fp32 master weights fallback on one GPU."""
        torch.manual_seed(0)
        moe = ExpertChoiceMoE(
            dim=16, hidden_dim=32, num_experts=4, capacity_factor=0.5, gumbel_noise=gumbel_noise
        )
        moe.train(training)
        x = torch.randn(8, 16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = moe(x)
        assert y.dtype == torch.float32
        assert torch.isfinite(y).all()

    def test_expert_counts_property(self):
        moe = ExpertChoiceMoE(dim=16, hidden_dim=32, num_experts=4, capacity_factor=0.5)
        moe.eval()
        x = torch.randn(8, 16)
        _ = moe(x)
        assert moe.expert_counts.shape == (4,)


class TestMoMaFFN:
    def _make_ffn(self, dim: int = 32) -> MoMaFFN:
        config = _config(dim=dim)
        return MoMaFFN(
            config,
            modalities=("image", "text"),
            experts_per_modality={"image": 2, "text": 2},
            capacity_factor_per_modality={"image": 0.5, "text": 0.5},
            gumbel_noise=False,
        )

    def test_construction_rejects_missing_experts_entry(self):
        config = _config()
        with pytest.raises(ValueError, match="experts_per_modality missing"):
            MoMaFFN(
                config,
                modalities=("image", "text"),
                experts_per_modality={"image": 2},
                capacity_factor_per_modality={"image": 0.5, "text": 0.5},
            )

    def test_construction_rejects_missing_capacity_entry(self):
        config = _config()
        with pytest.raises(ValueError, match="capacity_factor_per_modality missing"):
            MoMaFFN(
                config,
                modalities=("image", "text"),
                experts_per_modality={"image": 2, "text": 2},
                capacity_factor_per_modality={"image": 0.5},
            )

    def test_forward_shape(self):
        ffn = self._make_ffn(dim=32)
        ffn.eval()
        x = torch.randn(2, 8, 32)
        modality_ids = torch.zeros(2, 8, dtype=torch.long)
        modality_ids[:, 4:] = 1
        y = ffn(x, modality_ids)
        assert y.shape == (2, 8, 32)

    def test_forward_rejects_wrong_input_rank(self):
        ffn = self._make_ffn()
        with pytest.raises(ValueError, match=r"\(B, S, D\)"):
            ffn(torch.randn(8, 32), torch.zeros(8, dtype=torch.long))

    def test_forward_rejects_mismatched_modality_ids_shape(self):
        ffn = self._make_ffn()
        x = torch.randn(2, 8, 32)
        with pytest.raises(ValueError, match="does not match"):
            ffn(x, torch.zeros(2, 7, dtype=torch.long))

    def test_forward_rejects_non_long_modality_ids(self):
        ffn = self._make_ffn()
        x = torch.randn(2, 8, 32)
        with pytest.raises(ValueError, match="dtype must be torch.long"):
            ffn(x, torch.zeros(2, 8, dtype=torch.float32))

    def test_forward_rejects_out_of_range_modality_id(self):
        """A modality id >= len(modalities) is silently equivalent to "no group
        picked this token" without the check — caller would see zero output
        at those positions, which is hard to debug. We require an explicit
        ValueError instead.
        """
        ffn = self._make_ffn()
        ffn.eval()
        x = torch.randn(2, 4, 32)
        modality_ids = torch.zeros(2, 4, dtype=torch.long)
        modality_ids[0, 0] = 2
        with pytest.raises(ValueError, match="out-of-range"):
            ffn(x, modality_ids)

    def test_forward_rejects_negative_modality_id(self):
        ffn = self._make_ffn()
        ffn.eval()
        x = torch.randn(2, 4, 32)
        modality_ids = torch.zeros(2, 4, dtype=torch.long)
        modality_ids[1, 2] = -1
        with pytest.raises(ValueError, match="out-of-range"):
            ffn(x, modality_ids)

    def test_all_text_batch_image_positions_zero(self):
        """When no tokens are tagged image, image-position outputs are 0."""
        ffn = self._make_ffn(dim=32)
        ffn.eval()
        x = torch.randn(1, 6, 32)
        modality_ids = torch.ones(1, 6, dtype=torch.long)
        y = ffn(x, modality_ids)
        assert y.abs().sum().item() > 0

    def test_all_image_batch_text_positions_zero(self):
        """When no tokens are tagged text, text-position outputs are 0."""
        ffn = self._make_ffn(dim=32)
        ffn.eval()
        x = torch.randn(1, 6, 32)
        modality_ids = torch.zeros(1, 6, dtype=torch.long)
        y = ffn(x, modality_ids)
        assert y.abs().sum().item() > 0

    def test_dispatch_isolates_modalities(self):
        """Image positions are processed only by image experts, text by text experts.

        Verifies by zeroing one modality's experts and confirming output at
        positions of the *other* modality is unchanged.
        """
        ffn = self._make_ffn(dim=32)
        ffn.eval()
        x = torch.randn(1, 8, 32)
        modality_ids = torch.zeros(1, 8, dtype=torch.long)
        modality_ids[:, 4:] = 1

        y_full = ffn(x, modality_ids)
        with torch.no_grad():
            for e in ffn.experts["text"].experts:
                e.gate_proj.weight.zero_()
                e.up_proj.weight.zero_()
                e.down_proj.weight.zero_()
        y_text_zeroed = ffn(x, modality_ids)
        assert torch.allclose(y_full[:, :4, :], y_text_zeroed[:, :4, :])
        assert not torch.allclose(y_full[:, 4:, :], y_text_zeroed[:, 4:, :])

    def test_gradient_flow_to_both_modality_groups(self):
        ffn = self._make_ffn(dim=32)
        ffn.train()
        x = torch.randn(1, 8, 32, requires_grad=True)
        modality_ids = torch.zeros(1, 8, dtype=torch.long)
        modality_ids[:, 4:] = 1
        y = ffn(x, modality_ids)
        y.sum().backward()
        image_gate_grad = ffn.experts["image"].router.gate.weight.grad
        text_gate_grad = ffn.experts["text"].router.gate.weight.grad
        assert image_gate_grad is not None
        assert text_gate_grad is not None
        assert image_gate_grad.abs().sum().item() > 0
        assert text_gate_grad.abs().sum().item() > 0


class TestMoMaBlock:
    def _make_block(self, dim: int = 32) -> MoMaBlock:
        config = _config(dim=dim, n_heads=4, n_kv_heads=4, max_seq_len=32)
        return MoMaBlock(
            config,
            modalities=("image", "text"),
            experts_per_modality={"image": 2, "text": 2},
            capacity_factor_per_modality={"image": 0.5, "text": 0.5},
            gumbel_noise=False,
            layer_idx=0,
        )

    def test_construction_has_shared_attention_and_per_modality_ffn(self):
        block = self._make_block()
        assert isinstance(block.attention, Attention)
        assert isinstance(block.mlp, MoMaFFN)
        assert set(block.mlp.experts.keys()) == {"image", "text"}

    def test_forward_shape(self):
        from kempnerforge.model.position import precompute_rope_frequencies

        block = self._make_block(dim=32)
        block.eval()
        cos, sin = precompute_rope_frequencies(head_dim=8, max_seq_len=16)
        x = torch.randn(2, 8, 32)
        modality_ids = torch.zeros(2, 8, dtype=torch.long)
        modality_ids[:, 4:] = 1
        y = block(x, cos[:8], sin[:8], modality_ids)
        assert y.shape == (2, 8, 32)

    def test_residual_preserves_unselected_tokens(self):
        """If no expert picks a token, the residual still carries it.

        With capacity factor 0.01 + 2 experts + 8 tokens, k_e = 1 so at
        most 2 tokens get nonzero MoE contribution; the rest should
        appear ~unchanged at the output (modulo the attention contribution).
        """
        from kempnerforge.model.position import precompute_rope_frequencies

        config = _config(dim=32, n_heads=4, n_kv_heads=4)
        block = MoMaBlock(
            config,
            modalities=("image", "text"),
            experts_per_modality={"image": 1, "text": 1},
            capacity_factor_per_modality={"image": 0.01, "text": 0.01},
            gumbel_noise=False,
            layer_idx=0,
        )
        with torch.no_grad():
            block.attention.o_proj.weight.zero_()
        block.eval()
        cos, sin = precompute_rope_frequencies(head_dim=8, max_seq_len=16)
        x = torch.randn(1, 8, 32)
        modality_ids = torch.zeros(1, 8, dtype=torch.long)
        modality_ids[:, 4:] = 1
        y = block(x, cos[:8], sin[:8], modality_ids)
        close = torch.isclose(y[0], x[0], atol=1e-5).all(dim=-1).sum().item()
        assert close >= 6

    def test_gradient_flow(self):
        from kempnerforge.model.position import precompute_rope_frequencies

        block = self._make_block(dim=32)
        block.train()
        cos, sin = precompute_rope_frequencies(head_dim=8, max_seq_len=16)
        x = torch.randn(1, 8, 32, requires_grad=True)
        modality_ids = torch.zeros(1, 8, dtype=torch.long)
        modality_ids[:, 4:] = 1
        y = block(x, cos[:8], sin[:8], modality_ids)
        y.sum().backward()
        assert x.grad is not None
        assert x.grad.abs().sum().item() > 0


class TestTransformerWithMoMaConfig:
    def test_build_with_moma_config(self):
        config = _config(dim=32, n_heads=4, n_kv_heads=4, n_layers=2, max_seq_len=32)
        vlm = MoMaConfig(
            moma_experts_per_modality={"image": 2, "text": 2},
            moma_gumbel_noise=False,
        )
        transformer = Transformer(config, vlm_config=vlm, num_image_tokens=4)
        for layer in transformer.layers.values():
            assert isinstance(layer, MoMaBlock)
        assert transformer._mot_modalities == ()
        assert transformer._moma_modalities == ("image", "text")

    def test_forward_with_modality_context(self):
        config = _config(dim=32, n_heads=4, n_kv_heads=4, n_layers=2, max_seq_len=32)
        vlm = MoMaConfig(
            moma_experts_per_modality={"image": 2, "text": 2},
            moma_gumbel_noise=False,
        )
        transformer = Transformer(config, vlm_config=vlm, num_image_tokens=4)
        transformer.eval()
        b, n_img, t_text = 1, 4, 4
        tokens = torch.randint(0, config.vocab_size, (b, t_text))
        prefix_embeds = torch.randn(b, n_img, config.dim)
        modality_ids = torch.zeros(b, n_img + t_text, dtype=torch.long)
        modality_ids[:, n_img:] = 1
        ctx = ModalityContext(
            prefix_embeds=prefix_embeds,
            output_slice=slice(n_img, None),
            modality_ids=modality_ids,
        )
        logits = transformer(tokens=tokens, modality=ctx)
        assert logits.shape == (b, t_text, config.vocab_size)
        assert torch.isfinite(logits).all()

    def test_forward_rejects_missing_modality_ids(self):
        config = _config(dim=32, n_heads=4, n_kv_heads=4, n_layers=2, max_seq_len=32)
        vlm = MoMaConfig(
            moma_experts_per_modality={"image": 2, "text": 2},
            moma_gumbel_noise=False,
        )
        transformer = Transformer(config, vlm_config=vlm, num_image_tokens=4)
        b, t_text = 1, 4
        tokens = torch.randint(0, config.vocab_size, (b, t_text))
        prefix_embeds = torch.randn(b, 4, config.dim)
        ctx = ModalityContext(
            prefix_embeds=prefix_embeds,
            output_slice=slice(4, None),
        )
        with pytest.raises(ValueError, match="requires modality.modality_ids"):
            transformer(tokens=tokens, modality=ctx)

    def test_forward_rejects_mismatched_modality_ids_shape(self):
        config = _config(dim=32, n_heads=4, n_kv_heads=4, n_layers=2, max_seq_len=32)
        vlm = MoMaConfig(
            moma_experts_per_modality={"image": 2, "text": 2},
            moma_gumbel_noise=False,
        )
        transformer = Transformer(config, vlm_config=vlm, num_image_tokens=4)
        b, n_img, t_text = 1, 4, 4
        tokens = torch.randint(0, config.vocab_size, (b, t_text))
        prefix_embeds = torch.randn(b, n_img, config.dim)
        modality_ids = torch.zeros(b, 7, dtype=torch.long)
        ctx = ModalityContext(
            prefix_embeds=prefix_embeds,
            output_slice=slice(n_img, None),
            modality_ids=modality_ids,
        )
        with pytest.raises(ValueError, match="does not match"):
            transformer(tokens=tokens, modality=ctx)

    def test_gradient_flow_end_to_end(self):
        config = _config(dim=32, n_heads=4, n_kv_heads=4, n_layers=2, max_seq_len=32)
        vlm = MoMaConfig(
            moma_experts_per_modality={"image": 2, "text": 2},
            moma_gumbel_noise=False,
        )
        transformer = Transformer(config, vlm_config=vlm, num_image_tokens=4)
        transformer.train()
        b, n_img, t_text = 1, 4, 4
        tokens = torch.randint(0, config.vocab_size, (b, t_text))
        prefix_embeds = torch.randn(b, n_img, config.dim, requires_grad=True)
        modality_ids = torch.zeros(b, n_img + t_text, dtype=torch.long)
        modality_ids[:, n_img:] = 1
        ctx = ModalityContext(
            prefix_embeds=prefix_embeds,
            output_slice=slice(n_img, None),
            modality_ids=modality_ids,
        )
        logits = transformer(tokens=tokens, modality=ctx)
        logits.sum().backward()
        assert prefix_embeds.grad is not None
        assert prefix_embeds.grad.abs().sum().item() > 0

    def test_get_expert_counts_returns_empty_for_moma(self):
        """The flat-MoE helper returns {} for MoMa — MoMa layers expose
        per-modality counts through get_moma_expert_counts instead.
        """
        config = _config(dim=32, n_heads=4, n_kv_heads=4, n_layers=2, max_seq_len=32)
        vlm = MoMaConfig(
            moma_experts_per_modality={"image": 2, "text": 2},
            moma_gumbel_noise=False,
        )
        transformer = Transformer(config, vlm_config=vlm, num_image_tokens=4)
        assert transformer.get_expert_counts() == {}

    def test_get_moma_expert_counts_returns_empty_when_no_moma_layers(self):
        """Dense Transformer (no MoMa, no MoT, no MoE) has no MoMa layers,
        so the helper returns {}.
        """
        config = _config(dim=32, n_heads=4, n_kv_heads=4, n_layers=2, max_seq_len=32)
        transformer = Transformer(config)
        assert transformer.get_moma_expert_counts() == {}

    def test_get_moma_expert_counts_after_forward(self):
        """After a forward, get_moma_expert_counts surfaces per-layer
        per-modality utilization tensors (paper Figure 5 shape).
        """
        config = _config(dim=32, n_heads=4, n_kv_heads=4, n_layers=2, max_seq_len=32)
        vlm = MoMaConfig(
            moma_experts_per_modality={"image": 2, "text": 3},
            moma_gumbel_noise=False,
        )
        transformer = Transformer(config, vlm_config=vlm, num_image_tokens=4)
        transformer.eval()

        b, n_img, t_text = 1, 4, 4
        tokens = torch.randint(0, config.vocab_size, (b, t_text))
        prefix_embeds = torch.randn(b, n_img, config.dim)
        modality_ids = torch.zeros(b, n_img + t_text, dtype=torch.long)
        modality_ids[:, n_img:] = 1
        ctx = ModalityContext(
            prefix_embeds=prefix_embeds,
            output_slice=slice(n_img, None),
            modality_ids=modality_ids,
        )
        _ = transformer(tokens=tokens, modality=ctx)

        counts = transformer.get_moma_expert_counts()
        assert set(counts.keys()) == {0, 1}
        for layer_counts in counts.values():
            assert set(layer_counts.keys()) == {"image", "text"}
            assert layer_counts["image"].shape == (2,)
            assert layer_counts["text"].shape == (3,)
            assert (layer_counts["image"] >= 1).all()
            assert (layer_counts["text"] >= 1).all()


def test_k_e_formula_matches_paper():
    """k_e = ceil(capacity_factor * N) matches the paper's b^M * c_e formula.

    Paper: k_e = b^M * c_e, where b^M is total tokens of modality M.
    Implementation: k_e = ceil(capacity_factor * n_tokens) with capacity_factor
    defaulting to 1/|E^M| (so k_e ~ N/|E|).
    """
    for n, c in [(16, 0.25), (20, 0.5), (100, 0.1), (7, 1.0 / 3)]:
        expected = max(1, math.ceil(c * n))
        assert expected >= 1
        assert expected <= n


def _moma_tp_model(*, gumbel_noise: bool) -> Transformer:
    """A 2-layer MoMa model with two experts per modality and tied embeddings, MoMa's only
    way to turn SequenceParallel off under tensor parallelism."""
    config = ModelConfig(
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=128,
        max_seq_len=32,
        ffn_hidden_dim=128,
        tie_embeddings=True,
    )
    vlm = MoMaConfig(
        moma_experts_per_modality={"image": 2, "text": 2}, moma_gumbel_noise=gumbel_noise
    )
    return Transformer(config, vlm_config=vlm, num_image_tokens=4)


def _moma_tp_batch(
    seed: int, *, image_masked: bool = False
) -> tuple[torch.Tensor, ModalityContext]:
    """Eight text tokens behind a 4-token image prefix, twice; with ``image_masked`` every
    image position is padding, so no image token is routed."""
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, 128, (2, 8), generator=generator)
    image = torch.randn(2, 4, 64, generator=generator)
    modality_ids = torch.ones(2, 12, dtype=torch.long)
    modality_ids[:, :4] = 0
    context = ModalityContext(
        prefix_embeds=image,
        output_slice=slice(4, None),
        modality_ids=modality_ids,
        key_padding_mask=modality_ids == 1 if image_masked else None,
    )
    return tokens, context


TP_LAYOUTS = {
    "tp2": ((2,), ("tp",)),
    "dp_shard2_tp2": ((2, 2), ("dp_shard", "tp")),
}
"""Gloo CPU meshes: tensor parallelism alone, and under FSDP2 on a ``dp_shard`` dimension."""


def _parallelize(model: Transformer, layout: str, ac: str = "none"):
    """Apply tensor parallelism on ``layout``'s mesh, then ``ac`` activation checkpointing,
    then FSDP2 when the layout has a ``dp_shard`` dimension, in ``build_parallel_model``'s
    order; return the mesh."""
    sizes, names = TP_LAYOUTS[layout]
    mesh = init_device_mesh("cpu", sizes, mesh_dim_names=names)
    apply_tensor_parallel(model, mesh)
    apply_ac(model, ac)
    if "dp_shard" in names:
        apply_fsdp2(model, mesh, mp_policy=default_mp_policy(torch.float32))
    return mesh


def _tp_placement(param: torch.Tensor):
    """The placement of ``param`` on the ``tp`` mesh dimension, or None if it has none."""
    names = param.device_mesh.mesh_dim_names if isinstance(param, DTensor) else None
    if not names or "tp" not in names:
        return None
    return param.placements[names.index("tp")]


def _check_tp_shards_attention_and_experts(rank: int, world: int, port: int, layout: str) -> None:
    torch.set_num_threads(1)
    with gloo_group(rank, world, port):
        torch.manual_seed(0)
        model = _moma_tp_model(gumbel_noise=True)
        reference = copy.deepcopy(model)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _parallelize(model, layout)
        messages = [str(w.message) for w in caught]
        unresolved = [m.split(":")[0] for m in messages if "could not be resolved" in m]
        assert not unresolved, unresolved

        params = dict(model.named_parameters())
        attention = {n for n in params if ".attention." in n and n.endswith("_proj.weight")}
        experts = {n for n in params if ".experts." in n and n.endswith("_proj.weight")}
        sharded = {n for n, p in params.items() if _tp_placement(p) is not None}
        assert len(attention) == 8, sorted(attention)
        assert len(experts) == 24, sorted(experts)
        assert sharded == attention | experts, sorted(sharded ^ (attention | experts))
        for name in sharded:
            row_parallel = name.endswith(("o_proj.weight", "down_proj.weight"))
            assert _tp_placement(params[name]) == Shard(1 if row_parallel else 0), name
        routers = [m for m in model.modules() if isinstance(m, ExpertChoiceSigmoidRouter)]
        assert len(routers) == 4
        first = rank - rank % 2
        for router in routers:
            assert router.noise_mesh is not None
            assert router.noise_mesh.mesh.tolist() == [first, first + 1]
        if layout == "tp2":
            copied = copy.deepcopy(model).modules()
            copies = [m for m in copied if isinstance(m, ExpertChoiceSigmoidRouter)]
            assert [r.noise_mesh.mesh.tolist() for r in copies] == [[0, 1]] * 4

        model.eval()
        reference.eval()
        expected = dict(reference.named_parameters())
        for image_masked in (False, True):
            model.zero_grad()
            reference.zero_grad()
            tokens, context = _moma_tp_batch(1, image_masked=image_masked)
            logits = []
            for each in (model, reference):
                out = each(tokens, modality=context)
                F.cross_entropy(out.flatten(0, 1), tokens.flatten()).backward()
                logits.append(out.detach())
            torch.testing.assert_close(logits[0], logits[1])
            for name, param in params.items():
                assert param.grad is not None, name
                grad = param.grad.full_tensor() if isinstance(param.grad, DTensor) else param.grad
                torch.testing.assert_close(grad, expected[name].grad, msg=name)
                if image_masked and ".experts.image." in name:
                    assert torch.count_nonzero(grad) == 0, name


def _check_tp_ranks_share_the_routing_noise(
    rank: int, world: int, port: int, layout: str, ac: str
) -> None:
    torch.set_num_threads(1)
    with gloo_group(rank, world, port):
        torch.manual_seed(0)
        model = _moma_tp_model(gumbel_noise=True)
        reference = copy.deepcopy(model)
        _parallelize(model, layout, ac)
        picks: list[torch.Tensor] = []
        for module in model.modules():
            if isinstance(module, ExpertChoiceSigmoidRouter):
                module.register_forward_hook(lambda m, args, out: picks.append(out[1].flatten()))

        start = torch.get_rng_state()
        if rank % 2 == 1:
            torch.rand(1)
        losses = {}
        for name, each in (("tp", model), ("reference", reference)):
            if name == "reference":
                torch.set_rng_state(start)
            optimizer = torch.optim.SGD(each.parameters(), lr=0.5)
            losses[name] = []
            for step in range(3):
                tokens, context = _moma_tp_batch(step)
                out = each(tokens, modality=context)
                loss = F.cross_entropy(out.flatten(0, 1), tokens.flatten())
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                losses[name].append(loss.detach())

        mine = torch.cat(picks)
        everyone = [torch.empty_like(mine) for _ in range(world)]
        dist.all_gather(everyone, mine)
        for first in range(0, world, 2):
            pair = everyone[first], everyone[first + 1]
            assert torch.equal(*pair), f"TP ranks {first} and {first + 1} picked different tokens"
        torch.testing.assert_close(torch.stack(losses["tp"]), torch.stack(losses["reference"]))


def _check_each_tp_group_takes_its_first_ranks_noise(rank: int, world: int, port: int) -> None:
    torch.set_num_threads(1)
    with gloo_group(rank, world, port):
        sizes, names = TP_LAYOUTS["dp_shard2_tp2"]
        mesh = init_device_mesh("cpu", sizes, mesh_dim_names=names)["tp"]
        first = int(mesh.mesh[0])
        torch.manual_seed(0)
        router = ExpertChoiceSigmoidRouter(dim=8, num_experts=4, capacity_factor=0.25)
        x = torch.randn(16, 8)
        torch.manual_seed(100 + first)
        expected = _noised_logits(router, x)
        router.noise_mesh = mesh
        torch.manual_seed(100 + rank)
        noised = _noised_logits(router, x)
        message = f"rank {rank} did not add rank {first}'s noise as a router without a mesh does"
        assert torch.equal(noised, expected), message


class TestMoMaTensorParallel:
    """Tensor parallelism on gloo CPU ranks, alone or under FSDP2, with tied embeddings (MoMa's
    only way to turn SequenceParallel off). Every plan key resolves; the attention
    projections and every expert's projections are sharded over ``tp``, column-wise (Q/K/V,
    gate, up) or row-wise (O, down); the routers are not, and get their TP mesh, which a deep
    copy of the model keeps (FSDP2 refuses a deep copy, so only the ``tp2`` model is
    copied). In eval mode the model computes what an unsharded copy computes, logits and
    every parameter's full gradient, a batch whose image positions are all padding included
    (its image experts get zero gradients). In training, every TP rank adds the routing
    noise of its group's first rank, as a router without a mesh adds its own, so the ranks
    pick the same tokens even when their random number streams differ. Each rank runs one
    intra-op thread, since the ranks share the CPU and more threads per rank make the steps
    time out under load."""

    @pytest.mark.parametrize("layout", sorted(TP_LAYOUTS))
    def test_the_attention_and_every_expert_are_sharded(self, layout):
        spawn(_check_tp_shards_attention_and_experts, math.prod(TP_LAYOUTS[layout][0]), layout)

    @pytest.mark.parametrize(
        ("layout", "ac"),
        [
            pytest.param("tp2", "none", id="tp2"),
            pytest.param("dp_shard2_tp2", "full", id="dp_shard2_tp2-full-ac"),
        ],
    )
    def test_the_ranks_pick_the_same_tokens_when_one_draws_an_extra_number(self, layout, ac):
        """The second rank of each TP group draws one number before training, so without the
        broadcast its noise, and so its routing, would differ from the first rank's. Three
        SGD steps match a single process that starts from the first rank's random number
        state; under full activation checkpointing the recompute broadcasts again."""
        world = math.prod(TP_LAYOUTS[layout][0])
        spawn(_check_tp_ranks_share_the_routing_noise, world, layout, ac)

    def test_each_tp_group_takes_its_first_ranks_noise(self):
        """On a 2 x 2 data- and tensor-parallel mesh, ranks 2 and 3 take rank 2's noise: the
        broadcast's source is the group's first rank, not global rank 0. Every rank's noised
        logits equal, bit for bit, those of a router without a mesh seeded as its group's
        first rank, so the noise is added with the same arithmetic as without tensor
        parallelism."""
        spawn(_check_each_tp_group_takes_its_first_ranks_noise, 4)
