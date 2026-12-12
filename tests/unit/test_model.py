"""Unit tests for KempnerForge model components."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor
from torch.nn.attention.flex_attention import BlockMask, create_block_mask

from kempnerforge.config.adapter import AdapterConfig
from kempnerforge.config.schema import ModelConfig, MoEConfig
from kempnerforge.config.vision import VisionEncoderConfig
from kempnerforge.config.vlm import JointDecoderConfig, MoTConfig
from kempnerforge.distributed.parallel import apply_fsdp2, build_parallel_model
from kempnerforge.distributed.pipeline_parallel import PipelineStageModule
from kempnerforge.distributed.tensor_parallel import apply_tensor_parallel
from kempnerforge.model.attention import Attention, KVCache
from kempnerforge.model.embedding import OutputHead, TokenEmbedding
from kempnerforge.model.init import init_weights
from kempnerforge.model.mlp import StandardMLP, SwiGLUMLP, build_mlp
from kempnerforge.model.modality import ModalityContext
from kempnerforge.model.moe import MoEMLP
from kempnerforge.model.norm import RMSNorm, build_norm
from kempnerforge.model.position import apply_rope, precompute_rope_frequencies
from kempnerforge.model.transformer import Transformer, TransformerBlock
from tests.gloo_ranks import gloo_group, spawn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TestRMSNorm:
    def test_output_shape(self):
        norm = RMSNorm(64).to(DEVICE)
        x = torch.randn(2, 16, 64, device=DEVICE)
        assert norm(x).shape == (2, 16, 64)

    def test_preserves_dtype(self):
        norm = RMSNorm(64).to(DEVICE)
        x = torch.randn(2, 16, 64, device=DEVICE, dtype=torch.bfloat16)
        assert norm(x).dtype == torch.bfloat16

    def test_unit_rms(self):
        """After RMSNorm, the RMS of each vector should be approximately 1."""
        norm = RMSNorm(256, eps=1e-5).to(DEVICE)
        x = torch.randn(4, 32, 256, device=DEVICE)
        out = norm(x).float()
        rms = out.pow(2).mean(-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=0.05)


class TestBuildNorm:
    def test_rmsnorm(self):
        assert isinstance(build_norm("rmsnorm", 64), RMSNorm)

    def test_layernorm(self):
        assert isinstance(build_norm("layernorm", 64), torch.nn.LayerNorm)

    def test_unknown(self):
        with pytest.raises(KeyError, match="Unknown norm"):
            build_norm("batchnorm", 64)


class TestRoPE:
    def test_frequency_shape(self):
        cos, sin = precompute_rope_frequencies(head_dim=128, max_seq_len=256, theta=10000.0)
        assert cos.shape == (256, 64)
        assert sin.shape == (256, 64)

    def test_real_dtype(self):
        cos, sin = precompute_rope_frequencies(head_dim=64, max_seq_len=16)
        assert cos.is_floating_point()
        assert sin.is_floating_point()

    def test_unit_magnitude(self):
        """cos² + sin² should equal 1 for all entries."""
        cos, sin = precompute_rope_frequencies(head_dim=64, max_seq_len=128)
        assert torch.allclose(cos.pow(2) + sin.pow(2), torch.ones_like(cos), atol=1e-5)

    def test_position_zero_is_identity(self):
        """At position 0, rotation should be by angle 0 → cos=1, sin=0."""
        cos, sin = precompute_rope_frequencies(head_dim=64, max_seq_len=16)
        assert torch.allclose(cos[0], torch.ones(32), atol=1e-5)
        assert torch.allclose(sin[0], torch.zeros(32), atol=1e-5)

    def test_apply_rope_shape(self):
        cos, sin = precompute_rope_frequencies(head_dim=64, max_seq_len=128)
        x = torch.randn(2, 8, 128, 64)
        out = apply_rope(x, cos, sin)
        assert out.shape == x.shape

    def test_apply_rope_preserves_dtype(self):
        cos, sin = precompute_rope_frequencies(head_dim=64, max_seq_len=32)
        x = torch.randn(1, 4, 32, 64, dtype=torch.bfloat16)
        out = apply_rope(x, cos, sin)
        assert out.dtype == torch.bfloat16

    def test_position_zero_is_identity_in_practice(self):
        """At position 0, apply_rope should not change the input."""
        cos, sin = precompute_rope_frequencies(head_dim=64, max_seq_len=4)
        x = torch.randn(1, 1, 1, 64)
        out = apply_rope(x, cos[:1], sin[:1])
        assert torch.allclose(out, x, atol=1e-5)


class TestAttention:
    def test_mha_output_shape(self):
        attn = Attention(dim=256, n_heads=8, n_kv_heads=8).to(DEVICE)
        cos, sin = precompute_rope_frequencies(32, 64)
        cos, sin = cos.to(DEVICE), sin.to(DEVICE)
        x = torch.randn(2, 64, 256, device=DEVICE)
        out = attn(x, cos, sin)
        assert out.shape == (2, 64, 256)

    def test_gqa_output_shape(self):
        attn = Attention(dim=256, n_heads=8, n_kv_heads=2).to(DEVICE)
        cos, sin = precompute_rope_frequencies(32, 32)
        cos, sin = cos.to(DEVICE), sin.to(DEVICE)
        x = torch.randn(1, 32, 256, device=DEVICE)
        out = attn(x, cos, sin)
        assert out.shape == (1, 32, 256)

    def test_mqa_output_shape(self):
        attn = Attention(dim=256, n_heads=8, n_kv_heads=1).to(DEVICE)
        cos, sin = precompute_rope_frequencies(32, 16)
        cos, sin = cos.to(DEVICE), sin.to(DEVICE)
        x = torch.randn(1, 16, 256, device=DEVICE)
        out = attn(x, cos, sin)
        assert out.shape == (1, 16, 256)

    def test_qk_norm_output_shape(self):
        """QK-Norm should not change output shape."""
        attn = Attention(dim=256, n_heads=8, n_kv_heads=8, qk_norm=True).to(DEVICE)
        cos, sin = precompute_rope_frequencies(32, 32)
        cos, sin = cos.to(DEVICE), sin.to(DEVICE)
        x = torch.randn(2, 32, 256, device=DEVICE)
        out = attn(x, cos, sin)
        assert out.shape == (2, 32, 256)

    def test_qk_norm_creates_norm_layers(self):
        attn = Attention(dim=128, n_heads=4, n_kv_heads=4, qk_norm=True)
        assert attn.q_norm is not None
        assert attn.k_norm is not None
        assert attn.q_norm.weight.shape == (32,)

    def test_qk_norm_disabled_by_default(self):
        attn = Attention(dim=128, n_heads=4, n_kv_heads=4)
        assert attn.q_norm is None
        assert attn.k_norm is None

    def test_qk_norm_eps(self):
        default = Attention(dim=128, n_heads=4, n_kv_heads=4, qk_norm=True)
        custom = Attention(dim=128, n_heads=4, n_kv_heads=4, qk_norm=True, norm_eps=1e-6)
        assert (default.q_norm.eps, default.k_norm.eps) == (1e-5, 1e-5)
        assert (custom.q_norm.eps, custom.k_norm.eps) == (1e-6, 1e-6)

    def test_qk_norm_bounds_attention_logits(self):
        """QK-Norm should produce bounded Q/K regardless of input scale."""
        attn_norm = Attention(dim=128, n_heads=4, n_kv_heads=4, qk_norm=True).to(DEVICE)
        cos, sin = precompute_rope_frequencies(32, 16)
        cos, sin = cos.to(DEVICE), sin.to(DEVICE)

        x = torch.randn(1, 16, 128, device=DEVICE) * 100.0
        out_norm = attn_norm(x, cos, sin)

        assert out_norm.isfinite().all()

    def test_qk_norm_with_gqa(self):
        """QK-Norm should work with grouped-query attention."""
        attn = Attention(dim=256, n_heads=8, n_kv_heads=2, qk_norm=True).to(DEVICE)
        cos, sin = precompute_rope_frequencies(32, 32)
        cos, sin = cos.to(DEVICE), sin.to(DEVICE)
        x = torch.randn(1, 32, 256, device=DEVICE)
        out = attn(x, cos, sin)
        assert out.shape == (1, 32, 256)

    def test_sdpa_backend_defaults_to_auto(self):
        attn = Attention(dim=128, n_heads=4, n_kv_heads=4)
        assert attn.sdpa_backend == "auto"

    def test_sdpa_backend_stored_on_module(self):
        attn = Attention(dim=128, n_heads=4, n_kv_heads=4, sdpa_backend="math")
        assert attn.sdpa_backend == "math"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_flash_refuses_a_dense_mask_on_cuda_before_running_sdpa(self):
        """PyTorch's CUDA flash kernel takes no mask; the refusal says so instead of its error."""
        device = torch.device("cuda")
        attn = Attention(dim=64, n_heads=4, n_kv_heads=2, sdpa_backend="flash").to(device)
        cos, sin = precompute_rope_frequencies(16, 16, device=device)
        mask = torch.ones(1, 1, 8, 8, dtype=torch.bool, device=device).tril()
        x = torch.randn(1, 8, 64, device=device)
        match = "sdpa_backend='flash' cannot run a forward with an attention mask"
        with pytest.raises(ValueError, match=match):
            attn(x, cos[:8], sin[:8], attn_mask=mask)

    def test_flash_refuses_a_dense_mask_on_a_query_that_reports_cuda(self, monkeypatch):
        """The refusal follows the query's is_cuda, so a CPU query that reports CUDA reaches it."""
        attn = Attention(dim=64, n_heads=4, n_kv_heads=2, sdpa_backend="flash")
        cos, sin = precompute_rope_frequencies(16, 16)
        mask = torch.ones(1, 1, 8, 8, dtype=torch.bool).tril()
        x = torch.randn(1, 8, 64)
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        match = "sdpa_backend='flash' cannot run a forward with an attention mask"
        with pytest.raises(ValueError, match=match):
            attn(x, cos[:8], sin[:8], attn_mask=mask)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("past", [0, 4])
    def test_flash_refuses_a_cached_mask_on_cuda_before_writing_the_cache(self, past):
        device = torch.device("cuda")
        attn = Attention(dim=64, n_heads=4, n_kv_heads=2, sdpa_backend="flash")
        attn = attn.to(device=device, dtype=torch.bfloat16)
        cos, sin = precompute_rope_frequencies(16, 16, device=device)
        cache = KVCache(
            batch_size=1,
            max_seq_len=16,
            n_kv_heads=2,
            head_dim=16,
            dtype=torch.bfloat16,
            device=device,
        )
        with torch.no_grad():
            if past:
                attn(
                    torch.randn(1, past, 64, device=device, dtype=torch.bfloat16),
                    cos[:past],
                    sin[:past],
                    kv_cache=cache,
                )
            before = (cache.k.clone(), cache.v.clone())
            mask = torch.ones(1, 1, 3, past + 3, dtype=torch.bool, device=device)
            with pytest.raises(ValueError, match="sdpa_backend='flash' cannot run"):
                attn(
                    torch.randn(1, 3, 64, device=device, dtype=torch.bfloat16),
                    cos[past : past + 3],
                    sin[past : past + 3],
                    kv_cache=cache,
                    attn_mask=mask,
                )
        assert cache.seq_len == past
        assert torch.equal(cache.k, before[0]) and torch.equal(cache.v, before[1])

    def test_flash_runs_a_dense_mask_on_cpu(self):
        """PyTorch's CPU flash kernel takes the mask, so the refusal is for CUDA alone."""
        attn = Attention(dim=64, n_heads=4, n_kv_heads=2, sdpa_backend="flash")
        cos, sin = precompute_rope_frequencies(16, 16)
        mask = torch.ones(1, 1, 8, 8, dtype=torch.bool).tril()
        assert attn(torch.randn(1, 8, 64), cos[:8], sin[:8], attn_mask=mask).shape == (1, 8, 64)

    @pytest.mark.parametrize("capture", [False, True])
    @pytest.mark.parametrize("past", [0, 4])
    def test_a_mask_not_over_the_cached_keys_is_refused_before_writing_the_cache(
        self, capture, past
    ):
        attn = Attention(dim=64, n_heads=4, n_kv_heads=2)
        attn.capture_attention_weights = capture
        cos, sin = precompute_rope_frequencies(16, 16)
        cache = KVCache(
            batch_size=1,
            max_seq_len=16,
            n_kv_heads=2,
            head_dim=16,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        with torch.no_grad():
            if past:
                attn(torch.randn(1, past, 64), cos[:past], sin[:past], kv_cache=cache)
            x = torch.randn(1, 3, 64)
            short = torch.ones(1, 1, 3, past + 2, dtype=torch.bool)
            long = torch.ones(1, 1, 3, past + 4, dtype=torch.bool)
            flat = torch.ones(3, past + 3, dtype=torch.bool)
            wrongs: list[torch.Tensor | BlockMask] = [short, long, flat]
            if past:
                wrongs.append(
                    create_block_mask(lambda b, h, q, kv: q >= kv, 1, 1, 3, 3, device="cpu")
                )
            for wrong in wrongs:
                with pytest.raises(ValueError, match="cannot be combined with kv_cache"):
                    attn(
                        x,
                        cos[past : past + 3],
                        sin[past : past + 3],
                        kv_cache=cache,
                        attn_mask=wrong,
                    )
                assert cache.seq_len == past

    @pytest.mark.parametrize("capture", [False, True])
    def test_a_mask_over_the_cached_keys_matches_the_uncached_forward(self, capture):
        """A prefill mask on an empty cache, then a rectangular one, give the full masked output."""
        torch.manual_seed(0)
        attn = Attention(dim=64, n_heads=4, n_kv_heads=2, sdpa_backend="math")
        attn.capture_attention_weights = capture
        cos, sin = precompute_rope_frequencies(16, 16)
        x = torch.randn(2, 8, 64)
        mask = torch.ones(8, 8, dtype=torch.bool).tril().expand(2, 1, 8, 8).clone()
        mask[0, :, :, 2] = False
        mask[1, :, 1:3, :3] = True
        cache = KVCache(
            batch_size=2,
            max_seq_len=16,
            n_kv_heads=2,
            head_dim=16,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        with torch.no_grad():
            full = attn(x, cos[:8], sin[:8], attn_mask=mask)
            prefill = attn(x[:, :5], cos[:5], sin[:5], kv_cache=cache, attn_mask=mask[..., :5, :5])
            rest = attn(x[:, 5:], cos[5:8], sin[5:8], kv_cache=cache, attn_mask=mask[..., 5:, :])
        torch.testing.assert_close(torch.cat([prefill, rest], dim=1), full)

    @pytest.mark.parametrize("capture", [False, True])
    def test_a_layer_on_its_own_appends_tokens_under_a_pinned_kernel(self, capture):
        """Without a mask from the transformer, a layer derives the lower-right one itself."""
        torch.manual_seed(0)
        attn = Attention(dim=64, n_heads=4, n_kv_heads=2, sdpa_backend="math")
        attn.capture_attention_weights = capture
        cos, sin = precompute_rope_frequencies(16, 16)
        x = torch.randn(1, 8, 64)
        cache = KVCache(
            batch_size=1,
            max_seq_len=16,
            n_kv_heads=2,
            head_dim=16,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        with torch.no_grad():
            full = attn(x, cos[:8], sin[:8])
            prefill = attn(x[:, :4], cos[:4], sin[:4], kv_cache=cache)
            appended = attn(x[:, 4:7], cos[4:7], sin[4:7], kv_cache=cache)
            last = attn(x[:, 7:], cos[7:8], sin[7:8], kv_cache=cache)
        torch.testing.assert_close(torch.cat([prefill, appended, last], dim=1), full)
        if capture:
            assert attn.last_attention_weights is not None
            assert attn.last_attention_weights.shape == (1, 4, 1, 8)


class TestMLP:
    def test_swiglu_shape(self):
        mlp = SwiGLUMLP(256, 512).to(DEVICE)
        x = torch.randn(2, 32, 256, device=DEVICE)
        assert mlp(x).shape == (2, 32, 256)

    def test_standard_shape(self):
        mlp = StandardMLP(256, 512, activation="gelu").to(DEVICE)
        x = torch.randn(2, 32, 256, device=DEVICE)
        assert mlp(x).shape == (2, 32, 256)

    def test_build_mlp_silu_is_swiglu(self):
        assert isinstance(build_mlp(256, 512, "silu"), SwiGLUMLP)

    def test_build_mlp_gelu_is_standard(self):
        assert isinstance(build_mlp(256, 512, "gelu"), StandardMLP)

    def test_swiglu_has_three_matrices(self):
        mlp = SwiGLUMLP(256, 512)
        params = list(mlp.parameters())
        assert len(params) == 3


class TestEmbedding:
    def test_token_embedding_shape(self):
        emb = TokenEmbedding(1000, 256).to(DEVICE)
        tokens = torch.randint(0, 1000, (2, 32), device=DEVICE)
        assert emb(tokens).shape == (2, 32, 256)

    def test_output_head_shape(self):
        head = OutputHead(256, 1000).to(DEVICE)
        x = torch.randn(2, 32, 256, device=DEVICE)
        assert head(x).shape == (2, 32, 1000)

    def test_weight_tying(self):
        emb = TokenEmbedding(1000, 256)
        head = OutputHead(256, 1000)
        head.tie_weights(emb)
        assert head.proj.weight is emb.embedding.weight


class TestTransformerBlock:
    def test_output_shape(self):
        config = ModelConfig(dim=256, n_layers=1, n_heads=4, vocab_size=1000, max_seq_len=64)
        block = TransformerBlock(config, layer_idx=0).to(DEVICE)
        cos, sin = precompute_rope_frequencies(64, 32)
        cos, sin = cos.to(DEVICE), sin.to(DEVICE)
        x = torch.randn(2, 32, 256, device=DEVICE)
        assert block(x, cos, sin).shape == (2, 32, 256)

    def test_residual_connection(self):
        """Output should differ from input (attention + MLP do something)."""
        config = ModelConfig(dim=256, n_layers=1, n_heads=4, vocab_size=1000, max_seq_len=64)
        block = TransformerBlock(config, layer_idx=0).to(DEVICE)
        cos, sin = precompute_rope_frequencies(64, 16)
        cos, sin = cos.to(DEVICE), sin.to(DEVICE)
        x = torch.randn(1, 16, 256, device=DEVICE)
        out = block(x, cos, sin)
        assert not torch.allclose(out, x)


class TestTransformer:
    @pytest.fixture
    def small_config(self):
        return ModelConfig(
            dim=256, n_layers=4, n_heads=4, n_kv_heads=4, vocab_size=1000, max_seq_len=128
        )

    def test_forward_shape(self, small_config):
        model = Transformer(small_config).to(DEVICE)
        tokens = torch.randint(0, 1000, (2, 64), device=DEVICE)
        with torch.no_grad():
            out = model(tokens)
        assert out.shape == (2, 64, 1000)

    def test_param_count_matches_estimate(self, small_config):
        model = Transformer(small_config)
        actual = sum(p.numel() for p in model.parameters())
        assert actual == small_config.num_params_estimate

    def test_bf16_no_warnings(self, small_config):
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings("error")
            model = Transformer(small_config).to(DEVICE).to(torch.bfloat16)
            tokens = torch.randint(0, 1000, (1, 32), device=DEVICE)
            with torch.no_grad():
                out = model(tokens)
            assert out.dtype == torch.bfloat16

    def test_meta_device(self, small_config):
        with torch.device("meta"):
            model = Transformer(small_config)
        assert all(p.device.type == "meta" for p in model.parameters())

    def test_llama_7b_param_count(self):
        config = ModelConfig(
            dim=4096,
            n_layers=32,
            n_heads=32,
            n_kv_heads=32,
            vocab_size=32000,
            ffn_hidden_dim=11008,
        )
        with torch.device("meta"):
            model = Transformer(config)
        total = sum(p.numel() for p in model.parameters())
        assert 6.5e9 < total < 7.0e9

    def test_gqa_forward(self):
        config = ModelConfig(
            dim=256, n_layers=2, n_heads=8, n_kv_heads=2, vocab_size=1000, max_seq_len=64
        )
        model = Transformer(config).to(DEVICE)
        tokens = torch.randint(0, 1000, (1, 32), device=DEVICE)
        with torch.no_grad():
            out = model(tokens)
        assert out.shape == (1, 32, 1000)

    def test_weight_tying(self):
        config = ModelConfig(
            dim=256,
            n_layers=2,
            n_heads=4,
            vocab_size=1000,
            max_seq_len=64,
            tie_embeddings=True,
        )
        model = Transformer(config)
        assert model.output_head.proj.weight is model.token_embedding.embedding.weight

    def test_layer_keys_are_string_indices(self, small_config):
        model = Transformer(small_config)
        assert list(model.layers.keys()) == ["0", "1", "2", "3"]

    def test_qk_norm_forward(self):
        config = ModelConfig(
            dim=128,
            n_layers=2,
            n_heads=4,
            vocab_size=256,
            max_seq_len=64,
            qk_norm=True,
        )
        model = Transformer(config).to(DEVICE)
        tokens = torch.randint(0, 256, (1, 16), device=DEVICE)
        with torch.no_grad():
            out = model(tokens)
        assert out.shape == (1, 16, 256)

    def test_qk_norm_false_is_no_op(self):
        """qk_norm=False should produce identical model to default."""
        config_default = ModelConfig(dim=128, n_layers=2, n_heads=4, vocab_size=256, max_seq_len=64)
        config_explicit = ModelConfig(
            dim=128,
            n_layers=2,
            n_heads=4,
            vocab_size=256,
            max_seq_len=64,
            qk_norm=False,
        )
        m1 = Transformer(config_default)
        m2 = Transformer(config_explicit)
        assert m1.layers["0"].attention.q_norm is None
        assert m2.layers["0"].attention.q_norm is None
        assert sum(p.numel() for p in m1.parameters()) == sum(p.numel() for p in m2.parameters())


_BLOCK_KEYS = (
    "attention_norm.weight",
    "attention.q_proj.weight",
    "attention.k_proj.weight",
    "attention.v_proj.weight",
    "attention.o_proj.weight",
    "mlp_norm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)
_EMBEDDING_KEY = "token_embedding.embedding.weight"
_HEAD_KEY = "output_head.proj.weight"


def _expected_keys(n_layers: int, *, embedding: bool = True, head: bool = True) -> set[str]:
    keys = {f"layers.{i}.{k}" for i in range(n_layers) for k in _BLOCK_KEYS} | {"norm.weight"}
    if embedding:
        keys.add(_EMBEDDING_KEY)
    if head:
        keys.add(_HEAD_KEY)
    return keys


class _UntouchedMesh:
    """DeviceMesh stand-in that fails the test on any attribute access."""

    def __getattr__(self, name):
        raise AssertionError(f"device mesh accessed: {name}")


class TestTransformerOptionalModules:
    """Constructor knobs include_token_embedding / include_output_head."""

    @pytest.fixture
    def small_config(self):
        return ModelConfig(
            dim=128, n_layers=2, n_heads=4, n_kv_heads=4, vocab_size=256, max_seq_len=64
        )

    @pytest.fixture
    def full(self, small_config):
        return Transformer(small_config).to(DEVICE).eval()

    @staticmethod
    def _sharing_weights(full, config, **knobs):
        """A knob-built model holding ``full``'s weights for every module it keeps."""
        model = Transformer(config, **knobs).to(DEVICE).eval()
        kept = model.state_dict().keys()
        model.load_state_dict({k: v for k, v in full.state_dict().items() if k in kept})
        return model

    def test_no_embedding_accepts_inputs_embeds(self, small_config, full):
        model = self._sharing_weights(full, small_config, include_token_embedding=False)
        assert model.token_embedding is None
        tokens = torch.randint(0, 256, (2, 16), device=DEVICE)
        with torch.no_grad():
            out = model(modality=ModalityContext(inputs_embeds=full.token_embedding(tokens)))
            expected = full(tokens)
        assert out.shape == (2, 16, 256)
        assert torch.equal(out, expected)

    def test_no_embedding_rejects_tokens(self, small_config):
        model = Transformer(small_config, include_token_embedding=False).to(DEVICE)
        tokens = torch.randint(0, 256, (1, 8), device=DEVICE)
        with pytest.raises(
            ValueError, match=r"include_token_embedding=False.*modality\.inputs_embeds"
        ):
            model(tokens)

    def test_no_head_returns_hidden_states(self, small_config, full):
        model = self._sharing_weights(full, small_config, include_output_head=False)
        assert model.output_head is None
        tokens = torch.randint(0, 256, (2, 16), device=DEVICE)
        with torch.no_grad():
            hidden = model(tokens)
            logits = full(tokens)
            sliced = model(tokens, modality=ModalityContext(output_slice=slice(10, None)))
        assert hidden.shape == (2, 16, 128)
        assert sliced.shape == (2, 6, 128)
        assert torch.equal(full.output_head(hidden), logits)

    def test_both_absent(self, small_config, full):
        model = self._sharing_weights(
            full, small_config, include_token_embedding=False, include_output_head=False
        )
        assert model.token_embedding is None
        assert model.output_head is None
        tokens = torch.randint(0, 256, (2, 16), device=DEVICE)
        with torch.no_grad():
            hidden = model(modality=ModalityContext(inputs_embeds=full.token_embedding(tokens)))
            logits = full(tokens)
        assert hidden.shape == (2, 16, 128)
        assert torch.equal(full.output_head(hidden), logits)
        with pytest.raises(ValueError, match="include_token_embedding=False"):
            model(tokens)

    @pytest.mark.parametrize(("embedding", "head"), [(False, True), (True, False), (False, False)])
    def test_tie_embeddings_requires_both_modules(self, embedding, head):
        config = ModelConfig(
            dim=128, n_layers=2, n_heads=4, vocab_size=256, max_seq_len=64, tie_embeddings=True
        )
        with pytest.raises(ValueError, match="tie_embeddings=True requires both"):
            Transformer(config, include_token_embedding=embedding, include_output_head=head)

    @pytest.mark.parametrize(
        ("embedding", "head"), [(True, True), (False, True), (True, False), (False, False)]
    )
    def test_omitted_modules_have_no_keys_or_parameters(self, small_config, embedding, head):
        model = Transformer(
            small_config, include_token_embedding=embedding, include_output_head=head
        )
        assert set(model.state_dict()) == _expected_keys(2, embedding=embedding, head=head)
        omitted = (0 if embedding else 256 * 128) + (0 if head else 256 * 128)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params == small_config.num_params_estimate - omitted

    def test_defaults_unchanged(self, small_config):
        torch.manual_seed(0)
        default = Transformer(small_config).to(DEVICE).eval()
        torch.manual_seed(0)
        explicit = (
            Transformer(small_config, include_token_embedding=True, include_output_head=True)
            .to(DEVICE)
            .eval()
        )
        assert set(default.state_dict()) == _expected_keys(2)
        assert set(explicit.state_dict()) == _expected_keys(2)
        tokens = torch.randint(0, 256, (2, 16), device=DEVICE)
        with torch.no_grad():
            assert torch.equal(default(tokens), explicit(tokens))

    @pytest.mark.parametrize(
        "omitted",
        [("token_embedding",), ("output_head",), ("token_embedding", "output_head")],
    )
    def test_tensor_parallel_rejected_before_mesh_or_module_changes(self, small_config, omitted):
        model = Transformer(small_config, **{f"include_{name}": False for name in omitted})
        with pytest.raises(ValueError, match="tensor parallelism") as exc_info:
            apply_tensor_parallel(model, _UntouchedMesh())
        message = str(exc_info.value)
        for name in ("token_embedding", "output_head"):
            assert (f"include_{name}=True" in message) == (name in omitted)
        assert not any(module._forward_hooks for module in model.modules())

    def test_tensor_parallel_check_spares_complete_and_stage_models(self, small_config):
        stage = PipelineStageModule(small_config, stage_id=1, num_stages=3, layer_range=(0, 1))
        assert stage.token_embedding is None
        assert stage.output_head is None
        no_tp_mesh = SimpleNamespace(mesh_dim_names=("dp",))
        for model in (Transformer(small_config), stage):
            apply_tensor_parallel(model, no_tp_mesh)


_EPS_VALUES = (1e-6, 1e-3)
_N_IMAGE = 4
_NORM_COUNTS = {
    "text": 9,
    "joint_decoder": 9,
    "cross_attention": 13,
    "mot": 19,
    "moma": 9,
    "pp_stage": 8,
    "adapter": 1,
}


def _norm_eps_model(arch: str, eps: float) -> torch.nn.Module:
    """Two-layer qk_norm model with ``norm_eps=eps``; ``pp_stage`` is the first of two stages.

    ``adapter`` is an ``mlp_2layer`` vision adapter with a pre-norm, the one norm
    that lives outside the transformer.

    The small ``init_std`` keeps every norm's input near the eps scale, where the tested
    eps values and the 1e-5 default give clearly different norm outputs.
    """
    from kempnerforge.config.vlm import (
        CrossAttentionConfig,
        JointDecoderConfig,
        MoMaConfig,
        MoTConfig,
    )
    from kempnerforge.distributed.pipeline_parallel import PipelineStageModule

    if arch == "adapter":
        from kempnerforge.config.adapter import AdapterConfig
        from kempnerforge.model.adapter import build_adapter

        return build_adapter(
            AdapterConfig(type="mlp_2layer", pre_norm="rmsnorm"),
            in_dim=64,
            out_dim=64,
            norm_eps=eps,
        )

    cfg = ModelConfig(
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=128,
        max_seq_len=32,
        ffn_hidden_dim=128,
        qk_norm=True,
        norm_eps=eps,
        init_std=1e-3,
    )
    if arch == "pp_stage":
        return PipelineStageModule(cfg, stage_id=0, num_stages=2, layer_range=(0, 2))
    vlm_config = {
        "text": None,
        "joint_decoder": JointDecoderConfig(max_text_len=8),
        "cross_attention": CrossAttentionConfig(cross_attention_every_n_layers=1, max_text_len=8),
        "mot": MoTConfig(max_text_len=8),
        "moma": MoMaConfig(
            max_text_len=8,
            moma_experts_per_modality={"image": 2, "text": 2},
            moma_gumbel_noise=False,
        ),
    }[arch]
    return Transformer(cfg, vlm_config=vlm_config, num_image_tokens=_N_IMAGE)


def _norm_eps_forward(model: torch.nn.Module, arch: str) -> None:
    b, t = 2, 8
    tokens = torch.randint(0, 128, (b, t), device=DEVICE)
    image = torch.randn(b, _N_IMAGE, 64, device=DEVICE) * 1e-3
    if arch == "adapter":
        model(image)
    elif arch == "cross_attention":
        model(tokens, modality=ModalityContext(image_features=image))
    elif arch in ("mot", "moma"):
        ids = torch.ones(b, _N_IMAGE + t, dtype=torch.long, device=DEVICE)
        ids[:, :_N_IMAGE] = 0
        ctx = ModalityContext(
            prefix_embeds=image, output_slice=slice(_N_IMAGE, None), modality_ids=ids
        )
        model(tokens, modality=ctx)
    else:
        model(tokens)


def _norms(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, RMSNorm | torch.nn.LayerNorm)
    }


class TestNormEps:
    """Every norm of the text, VLM, pipeline-stage and adapter models uses ``model.norm_eps``."""

    @pytest.mark.parametrize("eps", _EPS_VALUES)
    @pytest.mark.parametrize("arch", list(_NORM_COUNTS))
    def test_every_norm_uses_norm_eps(self, arch, eps):
        norms = _norms(_norm_eps_model(arch, eps))
        assert len(norms) == _NORM_COUNTS[arch]
        assert {name: norm.eps for name, norm in norms.items()} == dict.fromkeys(norms, eps)

    @pytest.mark.parametrize("eps", _EPS_VALUES)
    @pytest.mark.parametrize("arch", list(_NORM_COUNTS))
    def test_norm_output_matches_reference_rmsnorm(self, arch, eps):
        model = _norm_eps_model(arch, eps).to(DEVICE).eval()
        calls = []
        for norm in _norms(model).values():
            norm.register_forward_hook(lambda m, args, out: calls.append((m.weight, args[0], out)))
        with torch.no_grad():
            _norm_eps_forward(model, arch)
        assert len(calls) == _NORM_COUNTS[arch] - (1 if arch == "mot" else 0)
        for weight, x, out in calls:
            ref = F.rms_norm(x, (x.shape[-1],), weight, eps=eps)
            old = F.rms_norm(x, (x.shape[-1],), weight, eps=1e-5)
            assert (ref - old).abs().max() > 1e-2
            torch.testing.assert_close(out, ref)


_KWARG_CONFIG = ModelConfig(dim=128, n_layers=2, n_heads=4, vocab_size=256, max_seq_len=64)


class TestInputsEmbeds:
    def test_both_none_raises(self):
        model = Transformer(_KWARG_CONFIG).to(DEVICE)
        with pytest.raises(ValueError, match="exactly one of tokens or modality.inputs_embeds"):
            model()

    def test_both_set_raises(self):
        model = Transformer(_KWARG_CONFIG).to(DEVICE)
        tokens = torch.randint(0, 256, (1, 8), device=DEVICE)
        embeds = torch.randn(1, 8, 128, device=DEVICE)
        with pytest.raises(ValueError, match="exactly one of tokens or modality.inputs_embeds"):
            model(tokens, modality=ModalityContext(inputs_embeds=embeds))

    def test_inputs_embeds_matches_tokens(self):
        """inputs_embeds path is bit-equal to the tokens path when embeds
        come from the model's own token_embedding."""
        model = Transformer(_KWARG_CONFIG).to(DEVICE).eval()
        tokens = torch.randint(0, 256, (2, 16), device=DEVICE)
        with torch.no_grad():
            out_tokens = model(tokens)
            embeds = model.token_embedding(tokens)
            out_embeds = model(modality=ModalityContext(inputs_embeds=embeds))
        assert torch.equal(out_tokens, out_embeds)

    def test_inputs_embeds_backward(self):
        """Gradients should flow through an externally-provided inputs_embeds."""
        model = Transformer(_KWARG_CONFIG).to(DEVICE)
        embeds = torch.randn(1, 8, 128, device=DEVICE, requires_grad=True)
        out = model(modality=ModalityContext(inputs_embeds=embeds))
        out.sum().backward()
        assert embeds.grad is not None
        assert torch.isfinite(embeds.grad).all()

    def test_inputs_embeds_shape(self):
        model = Transformer(_KWARG_CONFIG).to(DEVICE)
        embeds = torch.randn(3, 12, 128, device=DEVICE)
        with torch.no_grad():
            out = model(modality=ModalityContext(inputs_embeds=embeds))
        assert out.shape == (3, 12, 256)


class TestOutputSlice:
    def test_output_slice_trims_logits(self):
        model = Transformer(_KWARG_CONFIG).to(DEVICE).eval()
        tokens = torch.randint(0, 256, (2, 20), device=DEVICE)
        with torch.no_grad():
            full = model(tokens)
            sliced = model(tokens, modality=ModalityContext(output_slice=slice(5, None)))
        assert full.shape == (2, 20, 256)
        assert sliced.shape == (2, 15, 256)
        assert torch.equal(sliced, full[:, 5:, :])

    def test_output_slice_none_matches_full(self):
        model = Transformer(_KWARG_CONFIG).to(DEVICE).eval()
        tokens = torch.randint(0, 256, (1, 10), device=DEVICE)
        with torch.no_grad():
            a = model(tokens)
            b = model(tokens, modality=ModalityContext(output_slice=None))
        assert torch.equal(a, b)

    def test_output_slice_full_range_matches_full(self):
        model = Transformer(_KWARG_CONFIG).to(DEVICE).eval()
        tokens = torch.randint(0, 256, (1, 10), device=DEVICE)
        with torch.no_grad():
            a = model(tokens)
            b = model(tokens, modality=ModalityContext(output_slice=slice(None, None)))
        assert torch.equal(a, b)

    def test_output_slice_with_kv_caches_raises(self):
        from kempnerforge.model.attention import KVCache

        model = Transformer(_KWARG_CONFIG).to(DEVICE)
        kv = [
            KVCache(
                batch_size=1,
                max_seq_len=32,
                n_kv_heads=4,
                head_dim=32,
                dtype=torch.float32,
                device=DEVICE,
            )
            for _ in range(_KWARG_CONFIG.n_layers)
        ]
        tokens = torch.randint(0, 256, (1, 4), device=DEVICE)
        with pytest.raises(ValueError, match="modality.output_slice is training-only"):
            model(
                tokens,
                modality=ModalityContext(output_slice=slice(1, None)),
                kv_caches=kv,
            )


class TestPrefixEmbeds:
    """prefix_embeds field: image/soft-prompt prefix concatenated to the
    left of the token embeddings. Entry point is VLMWrapper but the
    behavior is unit-tested here directly so a Transformer regression
    surfaces without needing a VLM build."""

    def test_basic_shape(self):
        """prefix_embeds=(B, N, D) + tokens=(B, T) -> logits (B, N+T, V)."""
        model = Transformer(_KWARG_CONFIG).to(DEVICE).eval()
        tokens = torch.randint(0, 256, (2, 10), device=DEVICE)
        prefix = torch.randn(2, 6, 128, device=DEVICE)
        with torch.no_grad():
            out = model(tokens, modality=ModalityContext(prefix_embeds=prefix))
        assert out.shape == (2, 16, 256)

    def test_matches_manual_concat(self):
        """The prefix_embeds path is bit-equal to the manual
        inputs_embeds=cat([prefix, embed(tokens)], 1) path (sanity check
        that prefix is placed on the left, not the right)."""
        model = Transformer(_KWARG_CONFIG).to(DEVICE).eval()
        tokens = torch.randint(0, 256, (1, 8), device=DEVICE)
        prefix = torch.randn(1, 4, 128, device=DEVICE)
        with torch.no_grad():
            txt_embeds = model.token_embedding(tokens)
            manual = model(
                modality=ModalityContext(inputs_embeds=torch.cat([prefix, txt_embeds], dim=1))
            )
            prefixed = model(tokens, modality=ModalityContext(prefix_embeds=prefix))
        assert torch.equal(manual, prefixed)

    def test_inputs_embeds_and_prefix_embeds_mutually_exclusive(self):
        """ModalityContext.__post_init__ rejects setting both inputs_embeds
        and prefix_embeds (mutually exclusive residual-stream routes)."""
        embeds = torch.randn(1, 8, 128, device=DEVICE)
        prefix = torch.randn(1, 4, 128, device=DEVICE)
        with pytest.raises(ValueError, match="mutually exclusive"):
            ModalityContext(inputs_embeds=embeds, prefix_embeds=prefix)

    def test_dtype_promotion_cast(self):
        """prefix in fp32 while the transformer is bf16: the cast happens
        inside Transformer.forward before the concat, output dtype matches
        the transformer."""
        model = Transformer(_KWARG_CONFIG).to(DEVICE).to(torch.bfloat16)
        tokens = torch.randint(0, 256, (1, 4), device=DEVICE)
        prefix = torch.randn(1, 3, 128, device=DEVICE, dtype=torch.float32)
        with torch.no_grad():
            out = model(tokens, modality=ModalityContext(prefix_embeds=prefix))
        assert out.dtype == torch.bfloat16
        assert out.shape == (1, 7, 256)

    def test_with_kv_caches_raises(self):
        """prefix_embeds is training-only; combining with kv_caches would
        cause the RoPE offset to double-count the prefix at every decode
        step. Guard rejects it."""
        from kempnerforge.model.attention import KVCache

        model = Transformer(_KWARG_CONFIG).to(DEVICE)
        kv = [
            KVCache(
                batch_size=1,
                max_seq_len=32,
                n_kv_heads=4,
                head_dim=32,
                dtype=torch.float32,
                device=DEVICE,
            )
            for _ in range(_KWARG_CONFIG.n_layers)
        ]
        tokens = torch.randint(0, 256, (1, 4), device=DEVICE)
        prefix = torch.randn(1, 2, 128, device=DEVICE)
        with pytest.raises(ValueError, match="modality.prefix_embeds is training-only"):
            model(tokens, modality=ModalityContext(prefix_embeds=prefix), kv_caches=kv)


class TestModalityIdsCrossArgs:
    """modality_ids cross-arg invariants on Transformer.forward.

    Intra-context invariants live in test_modality_context.py; here we
    test the forward-arg interactions: dtype check, kv_caches forbids
    modality_ids (training-only).
    """

    def test_modality_ids_wrong_dtype_raises(self):
        model = Transformer(_KWARG_CONFIG).to(DEVICE)
        tokens = torch.randint(0, 256, (1, 8), device=DEVICE)
        prefix = torch.randn(1, 4, 128, device=DEVICE)
        bad_ids = torch.zeros(1, 12, dtype=torch.int32, device=DEVICE)
        with pytest.raises(ValueError, match="modality_ids.dtype must be torch.long"):
            model(
                tokens,
                modality=ModalityContext(prefix_embeds=prefix, modality_ids=bad_ids),
            )

    def test_modality_ids_with_kv_caches_raises(self):
        from kempnerforge.model.attention import KVCache

        model = Transformer(_KWARG_CONFIG).to(DEVICE)
        kv = [
            KVCache(
                batch_size=1,
                max_seq_len=32,
                n_kv_heads=4,
                head_dim=32,
                dtype=torch.float32,
                device=DEVICE,
            )
            for _ in range(_KWARG_CONFIG.n_layers)
        ]
        embeds = torch.randn(1, 4, 128, device=DEVICE)
        ids = torch.zeros(1, 4, dtype=torch.long, device=DEVICE)
        with pytest.raises(ValueError, match="modality_ids is training-only"):
            model(
                None,
                modality=ModalityContext(inputs_embeds=embeds, modality_ids=ids),
                kv_caches=kv,
            )

    def test_modality_ids_correct_dtype_no_raise_yet(self):
        """Long-dtype modality_ids passes the dtype check at the top of
        forward. Non-MoT Transformer with modality_ids set in the context
        just no-ops it for the residual stream — pin that behavior."""
        model = Transformer(_KWARG_CONFIG).to(DEVICE)
        tokens = torch.randint(0, 256, (1, 8), device=DEVICE)
        prefix = torch.randn(1, 4, 128, device=DEVICE)
        ids = torch.zeros(1, 12, dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            out = model(
                tokens,
                modality=ModalityContext(prefix_embeds=prefix, modality_ids=ids),
            )
        assert out.shape == (1, 12, 256)


def _mot_setup(
    dim: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int | None = None,
    num_tokens: int = 8,
    max_text_len: int = 16,
    mot_image_n_heads: int = 0,
    mot_image_n_kv_heads: int = 0,
):
    """Tiny MoT-backed (model_config, vlm_config, num_image_tokens, max_text_len)."""
    from kempnerforge.config.vlm import MoTConfig

    mc = ModelConfig(
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads or n_heads,
        vocab_size=256,
        max_seq_len=num_tokens + max_text_len,
        ffn_hidden_dim=128,
    )
    lc = MoTConfig(
        max_text_len=max_text_len,
        mot_image_n_heads=mot_image_n_heads,
        mot_image_n_kv_heads=mot_image_n_kv_heads,
    )
    return mc, lc, num_tokens, max_text_len


def _mot_transformer(**kwargs) -> Transformer:
    mc, lc, n_image, _ = _mot_setup(**kwargs)
    return Transformer(mc, vlm_config=lc, num_image_tokens=n_image)


class TestMoT:
    """MoTConfig-backed Transformer: per-modality blocks + global SDPA."""

    def test_layers_are_mot_blocks_when_mot(self):
        from kempnerforge.model.mot import MoTBlock

        model = _mot_transformer().to(DEVICE)
        assert all(isinstance(layer, MoTBlock) for layer in model.layers.values())
        assert model._mot_modalities == ("image", "text")
        assert model._mot_n_image == 8
        assert set(model.mot_norms.keys()) == {"image", "text"}

    def test_layers_are_transformer_blocks_when_not_mot(self):
        """Regression: text-only path keeps TransformerBlock structure."""
        cfg = ModelConfig(dim=128, n_layers=2, n_heads=4, vocab_size=256, max_seq_len=32)
        model = Transformer(cfg).to(DEVICE)
        assert all(isinstance(layer, TransformerBlock) for layer in model.layers.values())
        assert model._mot_modalities == ()
        assert model._mot_n_image == 0
        assert len(model.mot_norms) == 0

    def test_unequal_image_n_heads_raises(self):
        """v1 enforces equal head counts across modalities."""
        with pytest.raises(ValueError, match="equal head counts"):
            _mot_transformer(mot_image_n_heads=2)

    def test_unequal_image_n_kv_heads_raises(self):
        with pytest.raises(ValueError, match="equal head counts"):
            _mot_transformer(mot_image_n_kv_heads=2)

    def test_modality_ids_required_when_mot_active(self):
        mc, lc, n_image, max_text_len = _mot_setup()
        model = Transformer(mc, vlm_config=lc, num_image_tokens=n_image).to(DEVICE).eval()
        tokens = torch.randint(0, 256, (1, max_text_len), device=DEVICE)
        prefix = torch.randn(1, n_image, mc.dim, device=DEVICE)
        with pytest.raises(ValueError, match="MoT model requires modality.modality_ids"):
            model(tokens, modality=ModalityContext(prefix_embeds=prefix))

    def test_modality_ids_shape_mismatch_raises(self):
        mc, lc, n_image, max_text_len = _mot_setup()
        model = Transformer(mc, vlm_config=lc, num_image_tokens=n_image).to(DEVICE).eval()
        tokens = torch.randint(0, 256, (1, max_text_len), device=DEVICE)
        prefix = torch.randn(1, n_image, mc.dim, device=DEVICE)
        bad_ids = torch.zeros(1, 5, dtype=torch.long, device=DEVICE)
        with pytest.raises(ValueError, match="modality.modality_ids shape"):
            model(
                tokens,
                modality=ModalityContext(prefix_embeds=prefix, modality_ids=bad_ids),
            )

    def test_forward_output_shape(self):
        mc, lc, n_image, n_text = _mot_setup()
        model = Transformer(mc, vlm_config=lc, num_image_tokens=n_image).to(DEVICE).eval()
        total = n_image + n_text
        tokens = torch.randint(0, 256, (1, n_text), device=DEVICE)
        prefix = torch.randn(1, n_image, mc.dim, device=DEVICE)
        ids = torch.zeros(1, total, dtype=torch.long, device=DEVICE)
        ids[:, n_image:] = 1
        with torch.no_grad():
            out = model(
                tokens,
                modality=ModalityContext(prefix_embeds=prefix, modality_ids=ids),
            )
        assert out.shape == (1, total, mc.vocab_size)
        assert torch.isfinite(out).all()

    def test_forward_output_slice_works(self):
        """output_slice composes with the MoT path: trim image tokens off the head input."""
        mc, lc, n_image, n_text = _mot_setup()
        model = Transformer(mc, vlm_config=lc, num_image_tokens=n_image).to(DEVICE).eval()
        tokens = torch.randint(0, 256, (1, n_text), device=DEVICE)
        prefix = torch.randn(1, n_image, mc.dim, device=DEVICE)
        ids = torch.zeros(1, n_image + n_text, dtype=torch.long, device=DEVICE)
        ids[:, n_image:] = 1
        with torch.no_grad():
            out = model(
                tokens,
                modality=ModalityContext(
                    prefix_embeds=prefix,
                    modality_ids=ids,
                    output_slice=slice(n_image, None),
                ),
            )
        assert out.shape == (1, n_text, mc.vocab_size)

    def test_state_dict_contains_per_modality_keys(self):
        model = _mot_transformer().to(DEVICE)
        keys = set(model.state_dict().keys())
        assert "layers.0.attn.q_proj.image.weight" in keys
        assert "layers.0.attn.q_proj.text.weight" in keys
        assert "layers.0.attn.o_proj.image.weight" in keys
        assert "layers.0.attn.o_proj.text.weight" in keys
        assert "layers.0.attn_norm.image.weight" in keys
        assert "layers.0.mlp_norm.text.weight" in keys
        assert "layers.0.mlp.image.gate_proj.weight" in keys
        assert "layers.0.mlp.text.down_proj.weight" in keys
        assert "mot_norms.image.weight" in keys
        assert "mot_norms.text.weight" in keys
        assert not any(".attention.q_proj.weight" in k for k in keys)

    def test_backward_through_mot_path(self):
        """Backward flows through per-modality projections after a non-zero
        o_proj re-init (zero-init residual blocks gradient to upstream
        Q/K/V via the residual chain rule)."""
        mc, lc, n_image, n_text = _mot_setup()
        model = Transformer(mc, vlm_config=lc, num_image_tokens=n_image).to(DEVICE)
        with torch.no_grad():
            for layer in model.layers.values():
                for m in layer.modalities:
                    torch.nn.init.normal_(layer.attn.o_proj[m].weight, std=0.01)
                    torch.nn.init.normal_(layer.mlp[m].down_proj.weight, std=0.01)
        tokens = torch.randint(0, 256, (1, n_text), device=DEVICE)
        prefix = torch.randn(1, n_image, mc.dim, device=DEVICE)
        ids = torch.zeros(1, n_image + n_text, dtype=torch.long, device=DEVICE)
        ids[:, n_image:] = 1
        out = model(
            tokens,
            modality=ModalityContext(prefix_embeds=prefix, modality_ids=ids),
        )
        out.sum().backward()
        for m in ("image", "text"):
            assert model.layers["0"].attn.q_proj[m].weight.grad is not None  # type: ignore[union-attr]
            assert model.layers["0"].attn.q_proj[m].weight.grad.abs().sum() > 0  # type: ignore[union-attr]


def _ca_setup(n_layers: int, cadence: int):
    """Tiny CrossAttentionConfig setup -> (model_config, vlm_config, num_image_tokens)."""
    from kempnerforge.config.vlm import CrossAttentionConfig

    mc = ModelConfig(
        dim=64,
        n_layers=n_layers,
        n_heads=4,
        vocab_size=256,
        max_seq_len=128,
    )
    lc = CrossAttentionConfig(cross_attention_every_n_layers=cadence, max_text_len=64)
    return mc, lc, 8


def _ca_transformer(n_layers: int, cadence: int) -> Transformer:
    mc, lc, n_image = _ca_setup(n_layers, cadence)
    return Transformer(mc, vlm_config=lc, num_image_tokens=n_image)


class TestCrossAttentionInterleaving:
    def test_n28_cadence4_yields_7_ca_blocks(self):
        """Paper baseline: 28 layers, cadence 4 -> 7 CA blocks."""
        model = _ca_transformer(n_layers=28, cadence=4)
        assert len(model.cross_attention_layers) == 7
        assert model._ca_cadence == 4

    def test_n32_cadence4_yields_8_ca_blocks(self):
        """Default 7B backbone: 32 layers, cadence 4 -> 8 CA blocks."""
        model = _ca_transformer(n_layers=32, cadence=4)
        assert len(model.cross_attention_layers) == 8

    def test_n28_cadence4_attaches_at_paper_positions(self):
        """CA fires after text block i iff (i+1) % cadence == 0.
        For 28/4 the firing indices are {3, 7, 11, 15, 19, 23, 27}.
        We exercise the boundary by counting CA invocations."""
        from kempnerforge.config.vlm import CrossAttentionConfig
        from kempnerforge.model.cross_attention import CrossAttentionBlock

        mc, lc, n_image = _ca_setup(n_layers=28, cadence=4)
        assert isinstance(lc, CrossAttentionConfig)

        model = Transformer(mc, vlm_config=lc, num_image_tokens=n_image).to(DEVICE).eval()
        invocations: list[int] = []
        original = CrossAttentionBlock.forward

        def counting_forward(self, x, image_features, image_mask=None):
            invocations.append(len(invocations))
            return original(self, x, image_features, image_mask)

        CrossAttentionBlock.forward = counting_forward  # type: ignore[method-assign]
        try:
            tokens = torch.randint(0, 256, (1, 8), device=DEVICE)
            img = torch.randn(1, 8, 64, device=DEVICE)
            with torch.no_grad():
                model(tokens, modality=ModalityContext(image_features=img))
        finally:
            CrossAttentionBlock.forward = original  # type: ignore[method-assign]
        assert invocations == list(range(7))

    def test_text_only_path_bit_equal_when_no_vlm(self):
        """Without a VLM config, cross_attention_layers is empty and the
        forward-loop's inner branch is dead -> output bit-equal to a
        Transformer built before this commit (text-only path).
        """
        config = ModelConfig(dim=64, n_layers=4, n_heads=4, vocab_size=256, max_seq_len=32)
        model = Transformer(config).to(DEVICE).eval()
        assert len(model.cross_attention_layers) == 0
        assert model._ca_cadence == 0
        tokens = torch.randint(0, 256, (1, 8), device=DEVICE)
        with torch.no_grad():
            out = model(tokens)
        assert out.shape == (1, 8, 256)

    def test_old_jd_checkpoint_loads_with_empty_cross_attention_layers(self):
        """A state dict from a Transformer built before this commit (no
        cross_attention_layers keys) loads cleanly into a Transformer
        with an empty cross_attention_layers ModuleDict (strict=True).
        """
        config = ModelConfig(dim=64, n_layers=4, n_heads=4, vocab_size=256, max_seq_len=32)
        model_a = Transformer(config)
        state = {k: v for k, v in model_a.state_dict().items()}
        assert not any(k.startswith("cross_attention_layers.") for k in state)
        model_b = Transformer(config)
        missing_keys, unexpected_keys = model_b.load_state_dict(state, strict=True)
        assert missing_keys == []
        assert unexpected_keys == []

    def test_cadence_change_in_state_dict_load(self):
        """A checkpoint saved with cadence=4 (n_layers=8 -> 2 CA blocks)
        does not load into a model built with cadence=2 (n_layers=8 ->
        4 CA blocks): strict=True raises with a missing-keys error
        mentioning cross_attention_layers.
        """
        model_4 = _ca_transformer(n_layers=8, cadence=4)
        model_2 = _ca_transformer(n_layers=8, cadence=2)
        state_4 = model_4.state_dict()
        with pytest.raises(RuntimeError, match="cross_attention_layers"):
            model_2.load_state_dict(state_4, strict=True)

    def test_ca_preserves_text_causality(self):
        """Text token at position t produces a bit-equal hidden state
        regardless of text tokens at positions > t, even with CA blocks
        interleaved. Two inputs that agree on [0..t-1] and differ on
        [t..end] must produce equal logits on positions [0..t-1].
        """
        torch.manual_seed(0)
        model = _ca_transformer(n_layers=8, cadence=4).to(DEVICE).eval()
        img = torch.randn(1, 8, 64, device=DEVICE)
        seq_len = 12

        for t in [1, 4, 7, 10]:
            tokens_a = torch.randint(0, 256, (1, seq_len), device=DEVICE)
            tokens_b = tokens_a.clone()
            tokens_b[:, t:] = (tokens_b[:, t:] + 1) % 256
            with torch.no_grad():
                out_a = model(tokens_a, modality=ModalityContext(image_features=img))
                out_b = model(tokens_b, modality=ModalityContext(image_features=img))
            torch.testing.assert_close(out_a[:, :t, :], out_b[:, :t, :], atol=1e-5, rtol=1e-5)

    def test_ca_zero_init_residual_at_construction(self):
        """At construction (before any optimizer step), CA blocks are
        identity. So a CA-built Transformer's forward output equals a
        text-only Transformer's forward output for the same text tokens
        and same backbone weights.
        """
        torch.manual_seed(0)
        mc_ca, lc_ca, n_image = _ca_setup(n_layers=4, cadence=2)
        text_config = ModelConfig(
            dim=mc_ca.dim,
            n_layers=mc_ca.n_layers,
            n_heads=mc_ca.n_heads,
            vocab_size=mc_ca.vocab_size,
            max_seq_len=mc_ca.max_seq_len,
        )
        ca_model = Transformer(mc_ca, vlm_config=lc_ca, num_image_tokens=n_image).to(DEVICE).eval()
        text_model = Transformer(text_config).to(DEVICE).eval()
        text_state = {
            k: v for k, v in ca_model.state_dict().items() if "cross_attention_layers" not in k
        }
        text_model.load_state_dict(text_state, strict=True)
        tokens = torch.randint(0, 256, (1, 8), device=DEVICE)
        img = torch.randn(1, 8, 64, device=DEVICE)
        with torch.no_grad():
            out_ca = ca_model(tokens, modality=ModalityContext(image_features=img))
            out_text = text_model(tokens)
        torch.testing.assert_close(out_ca, out_text, atol=1e-5, rtol=1e-5)

    def test_image_features_required_when_ca_layers_present(self):
        """Forward without image_features raises a clear error when
        CA layers are configured."""
        model = _ca_transformer(n_layers=4, cadence=2).to(DEVICE).eval()
        tokens = torch.randint(0, 256, (1, 8), device=DEVICE)
        with pytest.raises(ValueError, match="image_features is None"):
            model(tokens)

    def test_image_features_with_kv_caches_raises(self):
        """Cross-arg invariant: image_features is training-only."""
        from kempnerforge.model.attention import KVCache

        mc, lc, n_image = _ca_setup(n_layers=4, cadence=2)
        config = mc
        model = Transformer(mc, vlm_config=lc, num_image_tokens=n_image).to(DEVICE)
        kv = [
            KVCache(
                batch_size=1,
                max_seq_len=32,
                n_kv_heads=4,
                head_dim=16,
                dtype=torch.float32,
                device=DEVICE,
            )
            for _ in range(config.n_layers)
        ]
        tokens = torch.randint(0, 256, (1, 4), device=DEVICE)
        img = torch.randn(1, 8, 64, device=DEVICE)
        with pytest.raises(ValueError, match="image_features is training-only"):
            model(tokens, modality=ModalityContext(image_features=img), kv_caches=kv)


_INIT_CONFIG = ModelConfig(dim=128, n_layers=4, n_heads=4, vocab_size=256, max_seq_len=32)


class TestInitWeights:
    def test_linear_weights_are_normal(self):
        """init_weights should set linear weights to ~N(0, init_std)."""
        model = Transformer(_INIT_CONFIG)
        init_weights(model, _INIT_CONFIG)
        for name, p in model.named_parameters():
            if (
                p.dim() >= 2
                and "norm" not in name
                and not name.endswith(("o_proj.weight", "down_proj.weight"))
            ):
                assert abs(p.std().item() - _INIT_CONFIG.init_std) < 0.015, (
                    f"{name}: std={p.std().item():.4f}, expected ~{_INIT_CONFIG.init_std}"
                )

    def test_residual_projections_are_scaled(self):
        """o_proj and down_proj should have std = init_std / sqrt(2 * n_layers)."""
        model = Transformer(_INIT_CONFIG)
        init_weights(model, _INIT_CONFIG)
        expected_std = _INIT_CONFIG.init_std / math.sqrt(2.0 * _INIT_CONFIG.n_layers)
        for name, p in model.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                assert abs(p.std().item() - expected_std) < 0.01, (
                    f"{name}: std={p.std().item():.4f}, expected ~{expected_std:.4f}"
                )

    def test_norm_weights_unchanged(self):
        """Norm weights should remain at 1.0 (default)."""
        model = Transformer(_INIT_CONFIG)
        init_weights(model, _INIT_CONFIG)
        for name, p in model.named_parameters():
            if "norm" in name and "weight" in name:
                assert torch.allclose(p, torch.ones_like(p)), f"{name} should be all ones"

    def test_custom_init_std(self):
        """Custom init_std should be respected."""
        config = ModelConfig(
            dim=128, n_layers=4, n_heads=4, vocab_size=256, max_seq_len=32, init_std=0.01
        )
        model = Transformer(config)
        init_weights(model, config)
        stds = [
            p.std().item()
            for n, p in model.named_parameters()
            if p.dim() >= 2
            and "norm" not in n
            and not n.endswith(("o_proj.weight", "down_proj.weight"))
        ]
        assert all(abs(s - 0.01) < 0.01 for s in stds)

    @pytest.mark.parametrize(
        "overrides",
        [
            {},
            {"qk_norm": True},
            {"norm_type": "layernorm"},
            {"moe": MoEConfig(num_experts=4, top_k=2, frequency=1, router="sigmoid_topk")},
        ],
        ids=["dense", "qk_norm", "layernorm", "sigmoid_router"],
    )
    def test_materialized_state_matches_a_constructed_model(self, overrides):
        """A meta build must end up where a direct build starts.

        ``to_empty`` replaces every parameter and buffer with uninitialized
        memory. Anything set in a constructor rather than by ``init_weights``
        -- norm weights, the sigmoid router's bias, its utilization buffer --
        keeps that memory unless something restores it.

        The poison step is load-bearing. Freed blocks often still hold the
        values that were just in them, so an allocator handing back ones makes
        the naive version of this test pass while the bug is present.
        """
        config = replace(_INIT_CONFIG, **overrides)

        reference = Transformer(config)
        reference.init_weights_and_freqs()

        with torch.device("meta"):
            model = Transformer(config)
        model.to_empty(device="cpu")
        for tensor in (*model.parameters(), *model.buffers()):
            tensor.detach().fill_(float("nan") if tensor.is_floating_point() else -1)
        model.init_weights_and_freqs()

        for name, param in model.named_parameters():
            assert torch.isfinite(param).all(), f"{name} left uninitialized"
        for name, buf in model.named_buffers():
            assert torch.isfinite(buf).all(), f"buffer {name} left uninitialized"

        ref_params = dict(reference.named_parameters())
        for name, param in model.named_parameters():
            if param.dim() < 2:
                assert torch.equal(param, ref_params[name]), name
        ref_bufs = dict(reference.named_buffers())
        for name, buf in model.named_buffers():
            assert torch.equal(buf, ref_bufs[name]), f"buffer {name}"

    def test_skips_meta_parameters(self):
        """init_weights should skip parameters on meta device without error."""
        with torch.device("meta"):
            model = Transformer(_INIT_CONFIG)
        init_weights(model, _INIT_CONFIG)


_PACKED_INIT = dict(dim=64, n_layers=8, n_heads=4, vocab_size=128, max_seq_len=16)
_PACKED_EXPERTS = dict(num_experts=4, top_k=2)
_PACKED_PROJECTIONS = {"gate_w": "gate_proj", "up_w": "up_proj", "down_w": "down_proj"}
_LAYOUT_CASES = pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"activation": "gelu"},
        {"moe": {"router": "sigmoid_topk"}},
        {"moe": {"shared_experts": 1}},
        {"moe": {"frequency": 2}},
    ],
    ids=["swiglu", "gelu", "sigmoid_router", "shared_expert", "every_other_layer"],
)


def _both_layouts(
    *, meta: bool = False, vlm_config: MoTConfig | None = None, **overrides
) -> tuple[Transformer, Transformer]:
    """An unpacked and a packed model, each built from seed 0; the ``moe`` table of
    ``overrides`` sets ``MoEConfig`` fields.

    With ``meta``, each is built on the meta device, materialized with ``to_empty``, filled
    with NaN so a weight that init skips shows, and initialized with ``init_weights_and_freqs``.
    """
    extra = {"vlm_config": vlm_config, "num_image_tokens": 4} if vlm_config else {}
    models = []
    for packed in (False, True):
        experts = {**_PACKED_EXPERTS, **overrides.get("moe", {}), "packed_experts": packed}
        rest = {key: value for key, value in overrides.items() if key != "moe"}
        config = ModelConfig(**{**_PACKED_INIT, **rest}, moe=MoEConfig(**experts))
        torch.manual_seed(0)
        if not meta:
            models.append(Transformer(config, **extra))
            continue
        with torch.device("meta"):
            model = Transformer(config, **extra)
        model.to_empty(device="cpu")
        with torch.no_grad():
            for param in model.parameters():
                param.fill_(float("nan"))
        model.init_weights_and_freqs()
        models.append(model)
    return models[0], models[1]


def _moe_layers(model: Transformer) -> list[tuple[str, MoEMLP]]:
    return [(name, m) for name, m in model.named_modules() if isinstance(m, MoEMLP)]


def _assert_same_weights(unpacked: Transformer, packed: Transformer) -> None:
    """Each expert's slice of a packed weight is that unpacked expert's weight transposed,
    and every other parameter is equal."""
    reference = dict(unpacked.named_parameters())
    for name, param in packed.named_parameters():
        layer, _, attr = name.rpartition(".")
        if attr not in _PACKED_PROJECTIONS:
            assert torch.equal(param, reference[name]), name
            continue
        for expert in range(param.shape[0]):
            weight = reference[f"{layer}.experts.{expert}.{_PACKED_PROJECTIONS[attr]}.weight"]
            assert torch.equal(param[expert], weight.t()), f"{name}[{expert}]"


def _drawn_in_module_order(model: Transformer, seed: int) -> dict[str, torch.Tensor]:
    """Each weight of the unpacked ``model`` drawn from ``seed`` without ``init_weights``.

    One parameter at a time in ``named_parameters`` order, by the documented rules:
    ``normal(0, init_std)``, and ``init_std / sqrt(2 * n_layers)`` for a name ending in
    ``o_proj.weight`` or ``down_proj.weight``. A parameter below 2 dims is not drawn.
    """
    config = model.config
    residual = config.init_std / math.sqrt(2.0 * config.n_layers)
    generator = torch.Generator().manual_seed(seed)
    drawn = {}
    for name, param in model.named_parameters():
        if param.dim() < 2:
            continue
        std = residual if name.endswith(("o_proj.weight", "down_proj.weight")) else config.init_std
        drawn[name] = torch.empty_like(param).normal_(0.0, std, generator=generator)
    return drawn


def _check_sharded_meta_build(rank: int, world: int, port: int) -> None:
    with gloo_group(rank, world, port):
        torch.manual_seed(0)
        config = ModelConfig(**_PACKED_INIT, moe=MoEConfig(**_PACKED_EXPERTS, packed_experts=True))
        with torch.device("meta"):
            model = Transformer(config)
        apply_fsdp2(model, init_device_mesh("cpu", (world,), mesh_dim_names=("dp_shard",)))
        model.to_empty(device="cpu")
        model.init_weights_and_freqs()
        residual = config.init_std / math.sqrt(2.0 * config.n_layers)
        for name, moe in _moe_layers(model):
            assert moe._is_swiglu, name
            for attr in _PACKED_PROJECTIONS:
                weight = getattr(moe, attr)
                assert isinstance(weight, DTensor), f"{name}.{attr}"
                expected = residual if attr == "down_w" else config.init_std
                std = weight.full_tensor().std().item()
                assert std == pytest.approx(expected, rel=0.05), f"{name}.{attr}"


class TestPackedExpertInit:
    """Packed experts start as the unpacked experts they stack (#779): the same draws, one
    expert at a time after the layer's router and shared expert, with ``down_w`` at the
    residual std ``init_std / sqrt(2 * n_layers)`` that each unpacked ``down_proj`` gets."""

    @_LAYOUT_CASES
    def test_down_w_gets_the_residual_std(self, overrides):
        unpacked, packed = _both_layouts(**overrides)
        config = packed.config
        residual = config.init_std / math.sqrt(2.0 * config.n_layers)
        layers = zip(_moe_layers(packed), _moe_layers(unpacked), strict=True)
        for (name, moe), (_, reference) in layers:
            down_proj = torch.stack([e.down_proj.weight for e in reference.experts])
            assert down_proj.std().item() == pytest.approx(residual, rel=0.05), name
            for attr in _PACKED_PROJECTIONS:
                if hasattr(moe, attr):
                    expected = residual if attr == "down_w" else config.init_std
                    std = getattr(moe, attr).std().item()
                    assert std == pytest.approx(expected, rel=0.05), f"{name}.{attr}"

    @_LAYOUT_CASES
    def test_one_seed_gives_both_layouts_the_same_weights(self, overrides):
        _assert_same_weights(*_both_layouts(**overrides))

    @_LAYOUT_CASES
    def test_both_layouts_draw_in_module_order(self, overrides):
        """Pins the draw order of a build without EP against weights drawn outside
        ``init_weights``: from one seed, the unpacked layout gets them parameter by parameter
        in ``named_parameters`` order, which puts each layer's experts after its router and
        shared expert, expert by expert, and each packed weight holds those experts' weights,
        transposed and stacked."""
        unpacked, packed = _both_layouts(**overrides)
        drawn = _drawn_in_module_order(unpacked, seed=1)
        for model in (unpacked, packed):
            torch.manual_seed(1)
            init_weights(model, model.config)
        for name, param in unpacked.named_parameters():
            if param.dim() >= 2:
                assert torch.equal(param, drawn[name]), name
        for name, param in packed.named_parameters():
            layer, _, attr = name.rpartition(".")
            if attr in _PACKED_PROJECTIONS:
                projection = _PACKED_PROJECTIONS[attr]
                stacked = [
                    drawn[f"{layer}.experts.{expert}.{projection}.weight"].t()
                    for expert in range(param.shape[0])
                ]
                assert torch.equal(param, torch.stack(stacked)), name
            elif param.dim() >= 2:
                assert torch.equal(param, drawn[name]), name

    def test_a_meta_build_gets_the_same_weights(self):
        """An unsharded meta-device build: ``to_empty``, then ``init_weights_and_freqs``."""
        unpacked, packed = _both_layouts(
            meta=True, moe={"router": "sigmoid_topk", "shared_experts": 1}
        )
        _assert_same_weights(unpacked, packed)
        residual = packed.config.init_std / math.sqrt(2.0 * packed.config.n_layers)
        for name, moe in _moe_layers(packed):
            assert moe.down_w.std().item() == pytest.approx(residual, rel=0.05), f"{name}.down_w"

    def test_mot_experts_get_the_same_weights(self):
        """A MoT layer holds one ``MoEMLP`` per modality."""
        _assert_same_weights(*_both_layouts(vlm_config=MoTConfig(max_text_len=8)))

    def test_a_meta_model_stays_on_the_meta_device(self):
        with torch.device("meta"):
            experts = MoEConfig(**_PACKED_EXPERTS, packed_experts=True)
            model = Transformer(ModelConfig(**_PACKED_INIT, moe=experts))
        init_weights(model, model.config)
        assert all(p.is_meta for p in model.parameters())

    def test_a_sharded_meta_build_draws_down_w_at_the_residual_std(self):
        """FSDP2 shards a meta build before init, as the build under tensor parallelism does,
        so each packed weight is a DTensor that init draws whole: ``down_w`` at the residual
        std, ``gate_w`` and ``up_w`` at ``init_std``."""
        spawn(_check_sharded_meta_build, 2)


_EP_INIT = dict(dim=64, n_layers=4, n_heads=4, vocab_size=128, max_seq_len=32)
_EP_EXPERTS = dict(num_experts=4, top_k=2)
_UNPACKED_EXPERT = re.compile(r"(.*)\.experts\.(\d+)\.(.*)")
_VLM_BUILD = dict(
    vision_config=VisionEncoderConfig(type="random", feature_dim=96, num_tokens=8),
    adapter_config=AdapterConfig(),
    vlm_config=JointDecoderConfig(max_text_len=16),
)


def _seeded_build(
    config: ModelConfig, names: tuple[str, ...], sizes: tuple[int, ...], vlm: bool
) -> tuple[torch.nn.Module, DeviceMesh]:
    """``build_parallel_model`` in fp32 from seed 0 on a gloo CPU mesh, and the mesh."""
    mesh = init_device_mesh("cpu", sizes, mesh_dim_names=names)
    torch.manual_seed(0)
    model = build_parallel_model(
        config, torch.device("cpu"), mesh, param_dtype=torch.float32, **(_VLM_BUILD if vlm else {})
    )
    return model, mesh


def _full(tensor: torch.Tensor) -> torch.Tensor:
    return (tensor.full_tensor() if isinstance(tensor, DTensor) else tensor).detach().contiguous()


def _experts_without_ep(
    model: torch.nn.Module, name: str, expected: dict[str, torch.Tensor]
) -> torch.Tensor | None:
    """What the build without EP holds where ``name`` holds this rank's routed experts:
    the unpacked expert at its global index, or the packed weight's rows of this rank's
    experts. None for a parameter outside the routed experts."""
    unpacked = _UNPACKED_EXPERT.fullmatch(name)
    layer, _, attr = name.rpartition(".")
    if unpacked is None and attr not in _PACKED_PROJECTIONS:
        return None
    moe = model.get_submodule(unpacked.group(1) if unpacked else layer)
    assert isinstance(moe, MoEMLP), name
    start = moe.local_expert_start
    if unpacked is None:
        return expected[name][start : start + moe.num_local_experts]
    prefix, local, rest = unpacked.groups()
    return expected[f"{prefix}.experts.{start + int(local)}.{rest}"]


def _copies(local: torch.Tensor, group: dist.ProcessGroup) -> list[torch.Tensor]:
    """Every rank's ``local`` in ``group``, this rank's included."""
    copies = [torch.empty_like(local) for _ in range(dist.get_world_size(group))]
    dist.all_gather(copies, local, group=group)
    return copies


def _check_ep_init(rank, world, port, names, sizes, overrides, vlm) -> None:
    """For both layouts, the EP ranks' experts differ and are those of the same build
    without EP, and every other parameter is that build's on every rank.

    The build without EP runs on the same mesh with ``ep`` renamed, which
    ``build_parallel_model`` ignores, so every rank holds all experts and keeps the
    placements its parameters have in the EP build. ``overrides`` set ``ModelConfig``
    fields, and its ``moe`` table ``MoEConfig`` fields.
    """
    without_ep = tuple("replica" if name == "ep" else name for name in names)
    with gloo_group(rank, world, port):
        for packed in (False, True):
            moe = {**_EP_EXPERTS, **overrides.get("moe", {}), "packed_experts": packed}
            rest = {key: value for key, value in overrides.items() if key != "moe"}
            config = ModelConfig(**{**_EP_INIT, **rest}, moe=MoEConfig(**moe))
            model, mesh = _seeded_build(config, names, sizes, vlm)
            reference, _ = _seeded_build(config, without_ep, sizes, vlm)
            expected = {name: _full(param) for name, param in reference.named_parameters()}
            got = {name: _full(param) for name, param in model.named_parameters()}
            experts = {name: _experts_without_ep(model, name, expected) for name in got}
            for name, local in got.items():
                if experts[name] is not None:
                    copies = _copies(local, mesh["ep"].get_group())
                    equal = sum(torch.equal(copy, local) for copy in copies)
                    assert equal == 1, f"{name}: EP ranks start with the same experts"
            for name, local in got.items():
                if experts[name] is None:
                    copies = _copies(local, dist.group.WORLD)
                    assert all(torch.equal(c, local) for c in copies), f"{name} differs by rank"
                want = expected[name] if experts[name] is None else experts[name]
                assert torch.equal(local, want), f"{name} differs from the build without EP"


class TestExpertParallelInit:
    """Under expert parallelism each rank draws every expert of a layer and keeps its own
    (#786). A build under tensor parallelism initializes after ``apply_expert_parallel``
    slices the experts, which gave every EP rank the same ones; now, in both layouts, each
    rank's experts are those of the same build without EP at their global index, and every
    other parameter, the routers and shared experts included, is that build's on every
    rank. A build without tensor parallelism initializes the whole model before the
    slicing, which gives the same result."""

    @pytest.mark.parametrize(
        ("names", "sizes", "overrides"),
        [
            pytest.param(("dp_shard", "ep", "tp"), (1, 2, 2), {}, id="ep2_tp2"),
            pytest.param(
                ("dp_shard", "ep", "tp"),
                (1, 2, 2),
                {
                    "activation": "gelu",
                    "moe": {"shared_experts": 1, "router": "sigmoid_topk", "frequency": 2},
                },
                id="ep2_tp2_gelu_shared_sigmoid_every_other_layer",
            ),
            pytest.param(("ep", "tp"), (2, 2), {}, id="ep2_tp2_without_fsdp"),
            pytest.param(("dp_shard", "ep"), (1, 2), {}, id="ep2_without_tp"),
            pytest.param(
                ("dp_shard", "ep", "tp"),
                (1, 2, 2),
                {"moe": {"type": "latent", "latent_dim": 32, "shared_experts": 1}},
                id="ep2_tp2_latent_shared",
            ),
        ],
    )
    def test_ep_ranks_start_with_the_experts_of_the_build_without_ep(self, names, sizes, overrides):
        spawn(_check_ep_init, math.prod(sizes), names, sizes, overrides, False)

    def test_the_vlm_build_under_tp_gives_each_ep_rank_its_own_experts(self):
        spawn(_check_ep_init, 4, ("dp_shard", "ep", "tp"), (1, 2, 2), {}, True)


_LATENT = {"type": "latent", "latent_dim": 32}


def _drawn_with_experts_after_the_layer(model: Transformer, seed: int) -> dict[str, torch.Tensor]:
    """Each weight of the unpacked ``model`` drawn from ``seed`` without ``init_weights``.

    In ``named_parameters`` order, except that each MoE layer's routed experts are drawn
    after the layer's last parameter, one expert at a time, by the documented rules:
    ``normal(0, init_std)``, and ``init_std / sqrt(2 * n_layers)`` for a name ending in
    ``o_proj.weight``, ``down_proj.weight`` or ``latent_up.weight``.
    """
    config = model.config
    residual = config.init_std / math.sqrt(2.0 * config.n_layers)
    generator = torch.Generator().manual_seed(seed)
    params = dict(model.named_parameters())
    layers = {id(list(moe.parameters())[-1]): name for name, moe in _moe_layers(model)}
    drawn = {}

    def draw(name: str) -> None:
        residual_name = name.endswith(("o_proj.weight", "down_proj.weight", "latent_up.weight"))
        std = residual if residual_name else config.init_std
        drawn[name] = torch.empty_like(params[name]).normal_(0.0, std, generator=generator)

    for name, param in params.items():
        if param.dim() >= 2 and ".experts." not in name:
            draw(name)
        layer = layers.get(id(param))
        if layer is not None:
            for expert_name in params:
                if expert_name.startswith(f"{layer}.experts."):
                    draw(expert_name)
    return drawn


class TestLatentMoEInit:
    """A latent MoE layer draws ``latent_down`` at ``init_std`` and ``latent_up``, which
    writes into the residual stream, at the residual std ``init_std / sqrt(2 * n_layers)``.
    Its routed experts are drawn after both projections, in either layout."""

    @pytest.mark.parametrize("meta", [False, True], ids=["eager", "meta"])
    def test_latent_up_gets_the_residual_std(self, meta):
        _, model = _both_layouts(meta=meta, moe=_LATENT)
        config = model.config
        residual = config.init_std / math.sqrt(2.0 * config.n_layers)
        layers = [moe for _, moe in _moe_layers(model)]
        assert len(layers) == config.n_layers
        down = torch.stack([moe.latent_down.weight for moe in layers])
        up = torch.stack([moe.latent_up.weight for moe in layers])
        assert down.std().item() == pytest.approx(config.init_std, rel=0.03)
        assert up.std().item() == pytest.approx(residual, rel=0.03)

    @pytest.mark.parametrize("meta", [False, True], ids=["eager", "meta"])
    def test_one_seed_gives_both_layouts_the_same_weights(self, meta):
        _assert_same_weights(*_both_layouts(meta=meta, moe=_LATENT))

    def test_the_experts_are_drawn_after_both_projections(self):
        unpacked, _ = _both_layouts(moe={**_LATENT, "shared_experts": 1, "frequency": 2})
        drawn = _drawn_with_experts_after_the_layer(unpacked, seed=1)
        torch.manual_seed(1)
        init_weights(unpacked, unpacked.config)
        weights = {name: p for name, p in unpacked.named_parameters() if p.dim() >= 2}
        assert weights.keys() == drawn.keys()
        for name, param in weights.items():
            assert torch.equal(param, drawn[name]), name


def _decoupled_config(**kw) -> ModelConfig:
    """dim=64, n_heads=8, head_dim=16 -> a 128-wide attention over a 64-wide
    residual. n_heads * head_dim (128) != dim (64) on purpose."""
    base = dict(
        dim=64,
        n_layers=2,
        n_heads=8,
        n_kv_heads=8,
        head_dim_override=16,
        vocab_size=64,
        max_seq_len=32,
    )
    base.update(kw)
    return ModelConfig(**base)


class TestDecoupledHeadDim:
    def test_attention_projection_widths_follow_head_dim_not_dim(self):
        cfg = _decoupled_config()
        attn = Attention(
            dim=cfg.dim,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim,
        )
        assert attn.q_proj.weight.shape == (cfg.n_heads * cfg.head_dim, cfg.dim) == (128, 64)
        assert attn.k_proj.weight.shape == (cfg.n_kv_heads * cfg.head_dim, cfg.dim)
        assert attn.o_proj.weight.shape == (cfg.dim, cfg.n_heads * cfg.head_dim) == (64, 128)

    def test_attention_forward_and_backward_on_a_decoupled_head_dim(self):
        cfg = _decoupled_config()
        attn = Attention(
            dim=cfg.dim,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim,
        ).to(DEVICE)
        cos, sin = precompute_rope_frequencies(cfg.head_dim, cfg.max_seq_len)
        cos, sin = cos.to(DEVICE), sin.to(DEVICE)
        x = torch.randn(2, 8, cfg.dim, device=DEVICE, requires_grad=True)
        out = attn(x, cos[:8], sin[:8])
        assert out.shape == (2, 8, cfg.dim)
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

    def test_rope_table_is_sized_by_head_dim(self):
        cfg = _decoupled_config()
        model = Transformer(cfg)
        assert model._rope_cos.shape == (cfg.max_seq_len, cfg.head_dim // 2) == (32, 8)

    def test_qk_norm_is_sized_by_head_dim(self):
        cfg = _decoupled_config(qk_norm=True)
        model = Transformer(cfg)
        attn = model.layers["0"].attention
        assert attn.q_norm.weight.shape == (cfg.head_dim,) == (16,)
        assert attn.k_norm.weight.shape == (cfg.head_dim,)

    def test_full_transformer_forward_and_backward(self):
        cfg = _decoupled_config()
        model = Transformer(cfg).to(DEVICE)
        tokens = torch.randint(0, cfg.vocab_size, (2, 8), device=DEVICE)
        logits = model(tokens)
        assert logits.shape == (2, 8, cfg.vocab_size)
        logits.sum().backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)

    def test_kv_cache_is_sized_by_head_dim(self):
        from kempnerforge.model.attention import KVCache

        cfg = _decoupled_config()
        cache = KVCache(
            batch_size=1,
            max_seq_len=cfg.max_seq_len,
            n_kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        assert cache.k.shape == (1, cfg.n_kv_heads, cfg.max_seq_len, cfg.head_dim)

    def test_generation_runs_with_a_decoupled_head_dim(self):
        """generate() sizes its own KV caches from config.head_dim; a stale
        dim // n_heads there would be a shape mismatch at prefill."""
        from kempnerforge.model.generate import generate

        cfg = _decoupled_config()
        model = Transformer(cfg).to(DEVICE).eval()
        prompt = torch.randint(0, cfg.vocab_size, (1, 4), device=DEVICE)
        out = generate(model, prompt, max_new_tokens=3, temperature=0.0)
        assert out.shape == (1, 7)

    def test_flops_model_tracks_head_dim(self):
        from kempnerforge.metrics.mfu import estimate_model_flops_per_token

        coupled = _decoupled_config(head_dim_override=8)
        wide = _decoupled_config(head_dim_override=16)
        wide_flops = estimate_model_flops_per_token(wide, 32)
        assert wide_flops > estimate_model_flops_per_token(coupled, 32)

    def test_state_dict_is_free_of_dim_shaped_attention_weights(self):
        """Guards against a reshape or projection that assumed
        n_heads * head_dim == dim."""
        cfg = _decoupled_config()
        sd = Transformer(cfg).state_dict()
        assert sd["layers.0.attention.q_proj.weight"].shape == (128, 64)
        assert sd["layers.0.attention.o_proj.weight"].shape == (64, 128)


class TestHeadDimDefaultsUnchanged:
    """The override left at 0 must reproduce today's model exactly."""

    _BASE = dict(dim=64, n_layers=2, n_heads=8, n_kv_heads=8, vocab_size=64, max_seq_len=32)

    def test_zero_override_matches_an_explicit_derived_override(self):
        torch.manual_seed(0)
        a = Transformer(ModelConfig(**self._BASE))
        torch.manual_seed(0)
        b = Transformer(ModelConfig(**self._BASE, head_dim_override=8))
        sd_a, sd_b = a.state_dict(), b.state_dict()
        assert sd_a.keys() == sd_b.keys()
        for k in sd_a:
            assert torch.equal(sd_a[k], sd_b[k]), k

    def test_logits_are_bit_identical_at_a_fixed_seed(self):
        """The same-seed build/forward must be reproducible; the numbers here
        are the reference clean-main behavior for a coupled config."""
        cfg = ModelConfig(**self._BASE)
        torch.manual_seed(1234)
        model = Transformer(cfg).eval()
        tokens = torch.arange(8).view(1, 8) % cfg.vocab_size
        with torch.no_grad():
            first = model(tokens)
        torch.manual_seed(1234)
        again = Transformer(cfg).eval()
        with torch.no_grad():
            second = again(tokens)
        assert torch.equal(first, second)


class TestInlineEmbeds:
    def _inline(self, model, tokens, rows, positions, embeds):
        return model(
            tokens,
            modality=ModalityContext(
                inline_embeds=embeds, inline_rows=rows, inline_positions=positions
            ),
        )

    def test_matches_embeddings_written_by_hand(self):
        """The inline route equals embedding the tokens and overwriting the slots."""
        model = Transformer(_KWARG_CONFIG).to(DEVICE).eval()
        tokens = torch.randint(0, 256, (2, 16), device=DEVICE)
        rows = torch.tensor([0, 0, 1, 1, 1], device=DEVICE)
        positions = torch.tensor([3, 4, 0, 1, 2], device=DEVICE)
        embeds = torch.randn(5, 128, device=DEVICE)
        with torch.no_grad():
            by_hand = model.token_embedding(tokens).clone()
            by_hand[rows, positions] = embeds
            expected = model(modality=ModalityContext(inputs_embeds=by_hand))
            out = self._inline(model, tokens, rows, positions, embeds)
        assert torch.equal(out, expected)

    def test_gradients_reach_the_inline_embeds_and_the_embedding(self):
        model = Transformer(_KWARG_CONFIG).to(DEVICE)
        tokens = torch.randint(0, 256, (1, 8), device=DEVICE)
        embeds = torch.randn(3, 128, device=DEVICE, requires_grad=True)
        rows = torch.zeros(3, dtype=torch.long, device=DEVICE)
        positions = torch.tensor([1, 2, 3], device=DEVICE)
        self._inline(model, tokens, rows, positions, embeds).sum().backward()
        assert embeds.grad is not None and torch.isfinite(embeds.grad).all()
        assert all(p.grad is not None for p in model.token_embedding.parameters())

    def test_output_gather_runs_the_head_on_the_chosen_positions(self):
        model = Transformer(_KWARG_CONFIG).to(DEVICE).eval()
        tokens = torch.randint(0, 256, (2, 16), device=DEVICE)
        rows = torch.tensor([0, 1, 1], device=DEVICE)
        positions = torch.tensor([5, 0, 15], device=DEVICE)
        with torch.no_grad():
            full = model(tokens)
            picked = model(
                tokens, modality=ModalityContext(output_rows=rows, output_positions=positions)
            )
        assert picked.shape == (1, 3, 256)
        torch.testing.assert_close(picked[0], full[rows, positions])

    def test_output_gather_rejects_a_slice_and_a_cache(self):
        with pytest.raises(ValueError, match="both trim the head"):
            ModalityContext(
                output_rows=torch.zeros(1, dtype=torch.long),
                output_positions=torch.zeros(1, dtype=torch.long),
                output_slice=slice(1, None),
            )
        with pytest.raises(ValueError, match="must be given together"):
            ModalityContext(output_rows=torch.zeros(1, dtype=torch.long))

    def test_width_mismatch_raises(self):
        model = Transformer(_KWARG_CONFIG).to(DEVICE)
        tokens = torch.randint(0, 256, (1, 8), device=DEVICE)
        with pytest.raises(ValueError, match="inline_embeds width"):
            self._inline(model, tokens, torch.tensor([0]), torch.tensor([0]), torch.randn(1, 64))

    def test_context_requires_both_indices(self):
        embeds = torch.randn(2, 128)
        with pytest.raises(ValueError, match="requires both inline_rows and inline_positions"):
            ModalityContext(inline_embeds=embeds, inline_rows=torch.zeros(2, dtype=torch.long))
        with pytest.raises(ValueError, match="require inline_embeds"):
            ModalityContext(inline_rows=torch.zeros(2, dtype=torch.long))
        with pytest.raises(ValueError, match="inline_positions must be \\(2,\\)"):
            ModalityContext(
                inline_embeds=embeds,
                inline_rows=torch.zeros(2, dtype=torch.long),
                inline_positions=torch.zeros(3, dtype=torch.long),
            )
        with pytest.raises(ValueError, match="at most one of"):
            ModalityContext(
                inline_embeds=embeds,
                inline_rows=torch.zeros(2, dtype=torch.long),
                inline_positions=torch.zeros(2, dtype=torch.long),
                prefix_embeds=torch.randn(1, 2, 128),
            )

    def test_inline_embeddings_fill_kv_caches(self) -> None:
        from kempnerforge.model.attention import KVCache

        model = Transformer(_KWARG_CONFIG).to(DEVICE).eval()
        caches = [
            KVCache(
                batch_size=1,
                max_seq_len=32,
                n_kv_heads=4,
                head_dim=32,
                dtype=torch.float32,
                device=DEVICE,
            )
            for _ in range(_KWARG_CONFIG.n_layers)
        ]
        modality = ModalityContext(
            inline_embeds=torch.randn(2, 128, device=DEVICE),
            inline_rows=torch.zeros(2, dtype=torch.long, device=DEVICE),
            inline_positions=torch.arange(2, device=DEVICE),
        )
        tokens = torch.randint(0, 256, (1, 4), device=DEVICE)
        with torch.no_grad():
            full = model(tokens, modality=modality)
            cached = model(tokens, modality=modality, kv_caches=caches)
        torch.testing.assert_close(cached, full)
        assert caches[0].seq_len == 4

    def test_inline_embeddings_require_a_matrix(self) -> None:
        with pytest.raises(ValueError, match=r"inline_embeds must be \(M, dim\)"):
            ModalityContext(
                inline_embeds=torch.randn(2, 1, 128),
                inline_rows=torch.zeros(2, dtype=torch.long),
                inline_positions=torch.arange(2),
            )

    @pytest.mark.parametrize("name", ["inline_rows", "inline_positions"])
    def test_inline_indices_require_int64(self, name: str) -> None:
        indices = {
            "inline_rows": torch.zeros(2, dtype=torch.long),
            "inline_positions": torch.arange(2),
        }
        indices[name] = indices[name].to(torch.int32)
        with pytest.raises(ValueError, match=rf"{name}\.dtype must be torch.long"):
            ModalityContext(inline_embeds=torch.randn(2, 128), **indices)

    def test_inline_embeddings_accept_key_padding_mask(self) -> None:
        mask = torch.ones(1, 4, dtype=torch.bool)
        context = ModalityContext(
            inline_embeds=torch.randn(2, 128),
            inline_rows=torch.zeros(2, dtype=torch.long),
            inline_positions=torch.arange(2),
            key_padding_mask=mask,
        )
        assert context.key_padding_mask is mask
