"""Unit tests for ``CrossAttention`` and ``CrossAttentionBlock``.

Coverage groups:

- Structural: shape, dtype, backward, image_mask shape, MHA vs GQA.
- Numerical correctness: reference-impl cross-check, gradcheck, image
  features actually affect the output, image_mask is functional, image
  axis is uncausal.
- Block-level: shape, zero-init residual identity (warm-start
  guarantee), residual non-zero after a step, frozen no-grad.
- Variable shapes: parametrize over (B, seq_len, num_image_tokens).
- Tensor parallelism: on 2 or 4 gloo CPU ranks (4 adds FSDP2) the
  blocks' projections are sharded and match an unsharded copy, built
  directly or through the VLM build.
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from kempnerforge.config.adapter import AdapterConfig
from kempnerforge.config.schema import ModelConfig
from kempnerforge.config.vision import VisionEncoderConfig
from kempnerforge.config.vlm import CrossAttentionConfig
from kempnerforge.distributed.parallel import apply_fsdp2, build_parallel_model, default_mp_policy
from kempnerforge.distributed.tensor_parallel import apply_tensor_parallel
from kempnerforge.model.cross_attention import CrossAttention, CrossAttentionBlock
from kempnerforge.model.modality import ModalityContext
from kempnerforge.model.transformer import Transformer
from tests.gloo_ranks import gloo_group, spawn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TestCrossAttention:
    def test_output_shape_dtype_backward(self):
        ca = CrossAttention(dim=64, n_heads=4, n_kv_heads=4).to(DEVICE)
        x = torch.randn(2, 8, 64, device=DEVICE, requires_grad=True)
        img = torch.randn(2, 16, 64, device=DEVICE, requires_grad=True)
        out = ca(x, img)
        assert out.shape == (2, 8, 64)
        assert out.dtype == x.dtype
        out.sum().backward()
        assert x.grad is not None
        assert img.grad is not None
        assert ca.q_proj.weight.grad is not None
        assert ca.k_proj.weight.grad is not None
        assert ca.v_proj.weight.grad is not None
        assert ca.o_proj.weight.grad is not None

    def test_image_mask_shape(self):
        """Accepts (B, num_image_tokens) bool; broadcasts across heads / Q."""
        ca = CrossAttention(dim=32, n_heads=4, n_kv_heads=4).to(DEVICE)
        x = torch.randn(2, 6, 32, device=DEVICE)
        img = torch.randn(2, 8, 32, device=DEVICE)
        mask = torch.ones(2, 8, dtype=torch.bool, device=DEVICE)
        out = ca(x, img, image_mask=mask)
        assert out.shape == (2, 6, 32)

    def test_mha_path(self):
        """n_kv_heads == n_heads (MHA): no head replication."""
        ca = CrossAttention(dim=32, n_heads=4, n_kv_heads=4).to(DEVICE)
        x = torch.randn(1, 4, 32, device=DEVICE)
        img = torch.randn(1, 6, 32, device=DEVICE)
        out = ca(x, img)
        assert out.shape == (1, 4, 32)
        assert ca.n_rep == 1

    def test_gqa_path(self):
        """n_kv_heads < n_heads (GQA): heads replicated up to n_heads."""
        ca = CrossAttention(dim=32, n_heads=4, n_kv_heads=2).to(DEVICE)
        x = torch.randn(1, 4, 32, device=DEVICE)
        img = torch.randn(1, 6, 32, device=DEVICE)
        out = ca(x, img)
        assert out.shape == (1, 4, 32)
        assert ca.n_rep == 2


def _reference_cross_attention(
    ca: CrossAttention, x: torch.Tensor, image_features: torch.Tensor
) -> torch.Tensor:
    """Hand-written einsum-based reference. MHA only; GQA replicates
    K/V on the head axis after projection.
    """
    batch, seq_len, _ = x.shape
    n_image = image_features.shape[1]

    q = ca.q_proj(x).view(batch, seq_len, ca.n_heads, ca.head_dim)
    k = ca.k_proj(image_features).view(batch, n_image, ca.n_kv_heads, ca.head_dim)
    v = ca.v_proj(image_features).view(batch, n_image, ca.n_kv_heads, ca.head_dim)

    if ca.n_rep > 1:
        k = k.repeat_interleave(ca.n_rep, dim=2)
        v = v.repeat_interleave(ca.n_rep, dim=2)

    scale = ca.head_dim**-0.5
    attn = torch.einsum("bthd,bnhd->bhtn", q, k) * scale
    attn = F.softmax(attn, dim=-1)
    out = torch.einsum("bhtn,bnhd->bthd", attn, v)
    out = out.reshape(batch, seq_len, ca.n_heads * ca.head_dim)
    return ca.o_proj(out)


class TestCrossAttentionNumerical:
    def test_ca_matches_reference_implementation(self):
        """SDPA path matches a hand-written einsum reference within tolerance.

        Catches kernel-selection bugs, head-dim transpose mistakes, K/V
        projection ordering errors. Re-init Wo to non-zero so the test
        actually compares non-trivial outputs.
        """
        torch.manual_seed(0)
        ca = CrossAttention(dim=16, n_heads=2, n_kv_heads=2).to(DEVICE)
        with torch.no_grad():
            ca.o_proj.weight.normal_(std=0.02)
        x = torch.randn(1, 4, 16, device=DEVICE)
        img = torch.randn(1, 8, 16, device=DEVICE)
        with torch.no_grad():
            out_sdpa = ca(x, img)
            out_ref = _reference_cross_attention(ca, x, img)
        torch.testing.assert_close(out_sdpa, out_ref, atol=1e-5, rtol=1e-5)

    def test_ca_matches_reference_implementation_gqa(self):
        """Same check on the GQA path (n_kv_heads != n_heads)."""
        torch.manual_seed(0)
        ca = CrossAttention(dim=16, n_heads=4, n_kv_heads=2).to(DEVICE)
        with torch.no_grad():
            ca.o_proj.weight.normal_(std=0.02)
        x = torch.randn(1, 3, 16, device=DEVICE)
        img = torch.randn(1, 5, 16, device=DEVICE)
        with torch.no_grad():
            out_sdpa = ca(x, img)
            out_ref = _reference_cross_attention(ca, x, img)
        torch.testing.assert_close(out_sdpa, out_ref, atol=1e-5, rtol=1e-5)

    def test_ca_gradcheck(self):
        """torch.autograd.gradcheck on a tiny CA in fp64.

        Asserts analytical gradients match numerical within default
        gradcheck tolerance. Only run on CPU because CUDA gradcheck is
        finicky with low-precision floats; the math is the same.
        """
        torch.manual_seed(0)
        ca = CrossAttention(dim=8, n_heads=2, n_kv_heads=2).double()
        with torch.no_grad():
            ca.o_proj.weight.normal_(std=0.05)
        x = torch.randn(1, 3, 8, dtype=torch.float64, requires_grad=True)
        img = torch.randn(1, 4, 8, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda x_, img_: ca(x_, img_),
            (x, img),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
            check_undefined_grad=False,
        )

    def test_ca_image_features_affect_output(self):
        """Swapping image features changes the output. Rules out the
        silent residual-short-circuit failure mode where the block is
        wired but image input is functionally ignored."""
        torch.manual_seed(0)
        ca = CrossAttention(dim=16, n_heads=2, n_kv_heads=2).to(DEVICE)
        with torch.no_grad():
            ca.o_proj.weight.normal_(std=0.02)
        x = torch.randn(1, 4, 16, device=DEVICE)
        img_a = torch.randn(1, 6, 16, device=DEVICE)
        img_b = torch.randn(1, 6, 16, device=DEVICE)
        with torch.no_grad():
            out_a = ca(x, img_a)
            out_b = ca(x, img_b)
        assert not torch.allclose(out_a, out_b, atol=1e-4)

    def test_ca_image_mask_all_true_matches_none(self):
        """image_mask = all-True produces identical output to image_mask = None."""
        torch.manual_seed(0)
        ca = CrossAttention(dim=16, n_heads=2, n_kv_heads=2).to(DEVICE)
        with torch.no_grad():
            ca.o_proj.weight.normal_(std=0.02)
        x = torch.randn(1, 4, 16, device=DEVICE)
        img = torch.randn(1, 6, 16, device=DEVICE)
        mask_all = torch.ones(1, 6, dtype=torch.bool, device=DEVICE)
        with torch.no_grad():
            out_none = ca(x, img)
            out_mask = ca(x, img, image_mask=mask_all)
        torch.testing.assert_close(out_none, out_mask, atol=1e-6, rtol=1e-6)

    def test_ca_image_mask_drop_position_matches_remove(self):
        """Masking position j produces the same output as removing
        position j from image_features entirely (so the masked position
        contributes zero to the attention output)."""
        torch.manual_seed(0)
        ca = CrossAttention(dim=16, n_heads=2, n_kv_heads=2).to(DEVICE)
        with torch.no_grad():
            ca.o_proj.weight.normal_(std=0.02)
        x = torch.randn(1, 4, 16, device=DEVICE)
        img = torch.randn(1, 6, 16, device=DEVICE)
        mask = torch.ones(1, 6, dtype=torch.bool, device=DEVICE)
        mask[0, 2] = False
        img_dropped = torch.cat([img[:, :2, :], img[:, 3:, :]], dim=1)
        with torch.no_grad():
            out_masked = ca(x, img, image_mask=mask)
            out_dropped = ca(x, img_dropped)
        torch.testing.assert_close(out_masked, out_dropped, atol=1e-5, rtol=1e-5)

    def test_ca_image_axis_uncausal(self):
        """Text token at position 0 and at seq_len-1 attend to the FULL
        image K/V set (no causal masking on the image axis). With a
        constant text input across positions and a constant W_q, the
        per-position attention weights over the image axis must be
        bit-equal across all text positions.
        """
        torch.manual_seed(0)
        ca = CrossAttention(dim=16, n_heads=2, n_kv_heads=2).to(DEVICE)
        with torch.no_grad():
            ca.o_proj.weight.normal_(std=0.02)
        x_const = torch.randn(1, 1, 16, device=DEVICE).expand(1, 5, 16).contiguous()
        img = torch.randn(1, 8, 16, device=DEVICE)
        with torch.no_grad():
            out = ca(x_const, img)
        for t in range(1, 5):
            torch.testing.assert_close(out[:, 0, :], out[:, t, :], atol=1e-5, rtol=1e-5)


class TestCrossAttentionBlock:
    def _block(self) -> CrossAttentionBlock:
        return CrossAttentionBlock(dim=32, n_heads=4, n_kv_heads=4, ffn_hidden_dim=64).to(DEVICE)

    def test_block_forward_shape(self):
        block = self._block()
        x = torch.randn(2, 6, 32, device=DEVICE)
        img = torch.randn(2, 8, 32, device=DEVICE)
        out = block(x, img)
        assert out.shape == (2, 6, 32)

    def test_norm_eps(self):
        default = CrossAttentionBlock(dim=32, n_heads=4, n_kv_heads=4, ffn_hidden_dim=64)
        custom = CrossAttentionBlock(
            dim=32, n_heads=4, n_kv_heads=4, ffn_hidden_dim=64, norm_type="layernorm", norm_eps=1e-6
        )
        assert (default.attn_norm.eps, default.mlp_norm.eps) == (1e-5, 1e-5)
        assert (custom.attn_norm.eps, custom.mlp_norm.eps) == (1e-6, 1e-6)

    def test_ca_zero_init_residual_identity(self):
        """With Wo and MLP.down_proj zero-initialized (the construction
        defaults), block(x, img) is bit-equal to x. Required for warm-start
        parity with Llama-3-V: adding a CA arch to an existing text-only
        checkpoint must not regress text loss at step 0."""
        block = self._block().eval()
        x = torch.randn(2, 6, 32, device=DEVICE)
        img = torch.randn(2, 8, 32, device=DEVICE)
        with torch.no_grad():
            out = block(x, img)
        torch.testing.assert_close(out, x, atol=0.0, rtol=0.0)

    def test_block_residual_nonzero_after_step(self):
        """After one optimizer step (synthetic loss), block(x, img) != x.
        Confirms the block actually learns from non-zero gradients."""
        block = self._block()
        opt = torch.optim.SGD(block.parameters(), lr=1e-2)
        x = torch.randn(2, 6, 32, device=DEVICE)
        img = torch.randn(2, 8, 32, device=DEVICE)
        out = block(x, img)
        loss = (out**2).sum()
        loss.backward()
        opt.step()
        with torch.no_grad():
            out_after = block(x, img)
        assert not torch.equal(out_after, x)

    def _trained_block(self) -> CrossAttentionBlock:
        """A block whose output projections are no longer zero, so it changes its input."""
        block = self._block()
        with torch.no_grad():
            block.attn.o_proj.weight.normal_(std=0.2)
            block.mlp.down_proj.weight.normal_(std=0.2)  # type: ignore[union-attr]
        return block

    def test_a_row_without_an_image_skips_the_block(self):
        block = self._trained_block().eval()
        x = torch.randn(2, 6, 32, device=DEVICE)
        img = torch.randn(2, 8, 32, device=DEVICE)
        mask = torch.ones(2, 8, dtype=torch.bool, device=DEVICE)
        mask[1] = False
        with torch.no_grad():
            out = block(x, img, mask)
            alone = block(x[:1], img[:1], mask[:1])
        torch.testing.assert_close(out[1], x[1], atol=0.0, rtol=0.0)
        torch.testing.assert_close(out[0], alone[0])
        assert not torch.allclose(out[0], x[0])

    def test_a_skipped_row_keeps_the_parameters_in_the_graph(self):
        """Zero gradients, not none: FSDP2's reduce-scatter still runs on a rank of text."""
        block = self._trained_block()
        x = torch.randn(1, 6, 32, device=DEVICE, requires_grad=True)
        img = torch.randn(1, 8, 32, device=DEVICE)
        out = block(x, img, torch.zeros(1, 8, dtype=torch.bool, device=DEVICE))
        out.sum().backward()
        for name, p in block.named_parameters():
            assert p.grad is not None, name
            assert torch.count_nonzero(p.grad) == 0, name
        torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_block_frozen_no_grad(self):
        """With all block params requires_grad=False, backward populates
        no grads on block params."""
        block = self._block()
        for p in block.parameters():
            p.requires_grad = False
        x = torch.randn(2, 6, 32, device=DEVICE, requires_grad=True)
        img = torch.randn(2, 8, 32, device=DEVICE, requires_grad=True)
        out = block(x, img)
        out.sum().backward()
        for p in block.parameters():
            assert p.grad is None
        assert x.grad is not None
        assert img.grad is not None


@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("seq_len", [16, 128])
@pytest.mark.parametrize("num_image_tokens", [64, 256])
def test_cross_attention_shape_parametrize(batch, seq_len, num_image_tokens):
    """Shape, dtype, and backward complete cleanly across a 2x2x2 matrix."""
    ca = CrossAttention(dim=32, n_heads=4, n_kv_heads=4).to(DEVICE)
    x = torch.randn(batch, seq_len, 32, device=DEVICE, requires_grad=True)
    img = torch.randn(batch, num_image_tokens, 32, device=DEVICE, requires_grad=True)
    out = ca(x, img)
    assert out.shape == (batch, seq_len, 32)
    assert out.dtype == x.dtype
    out.sum().backward()
    assert x.grad is not None
    assert img.grad is not None


class TestCrossAttentionHeadDim:
    def test_block_defaults_to_dim_over_n_heads(self):
        block = CrossAttentionBlock(dim=32, n_heads=4, n_kv_heads=4, ffn_hidden_dim=64)
        assert block.attn.head_dim == 8

    def test_block_threads_an_explicit_head_dim(self):
        block = CrossAttentionBlock(dim=32, n_heads=4, n_kv_heads=4, ffn_hidden_dim=64, head_dim=16)
        assert block.attn.head_dim == 16
        assert block.attn.q_proj.weight.shape == (4 * 16, 32)
        assert block.attn.o_proj.weight.shape == (32, 4 * 16)

    def test_forward_preserves_the_residual_width_when_decoupled(self):
        block = CrossAttentionBlock(
            dim=32, n_heads=4, n_kv_heads=4, ffn_hidden_dim=64, head_dim=16
        ).to(DEVICE)
        x = torch.randn(2, 6, 32, device=DEVICE, requires_grad=True)
        img = torch.randn(2, 5, 32, device=DEVICE)
        out = block(x, img)
        assert out.shape == (2, 6, 32)
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()


class TestTransformerCrossAttentionHeadDim:
    """The transformer must only forward a *decoupled* model head_dim.

    Cross-attention has its own head count (``vlm.cross_attention_n_heads``).
    Forwarding a coupled model's ``dim // n_heads`` unconditionally would
    resize every cross-attention block whenever that count differs from
    ``model.n_heads`` -- a silent parameter-shape and checkpoint break.
    """

    @staticmethod
    def _build(*, ca_n_heads: int, head_dim_override: int = 0):
        from kempnerforge.config.schema import ModelConfig
        from kempnerforge.config.vlm import CrossAttentionConfig
        from kempnerforge.model.transformer import Transformer

        model_cfg = ModelConfig(
            dim=64,
            n_layers=2,
            n_heads=8,
            n_kv_heads=8,
            head_dim_override=head_dim_override,
            vocab_size=64,
            max_seq_len=32,
        )
        vlm_cfg = CrossAttentionConfig(
            cross_attention_every_n_layers=1, cross_attention_n_heads=ca_n_heads
        )
        return model_cfg, Transformer(model_cfg, vlm_config=vlm_cfg)

    def test_coupled_model_keeps_cross_attentions_own_dim_over_n_heads(self):
        _, model = self._build(ca_n_heads=2)
        attn = model.cross_attention_layers["0"].attn
        assert attn.head_dim == 32
        assert attn.q_proj.weight.shape == (64, 64)

    def test_coupled_model_with_matching_head_count_is_unaffected(self):
        cfg, model = self._build(ca_n_heads=0)
        attn = model.cross_attention_layers["0"].attn
        assert attn.n_heads == cfg.n_heads
        assert attn.head_dim == cfg.head_dim == 8

    def test_decoupled_model_head_dim_reaches_cross_attention(self):
        cfg, model = self._build(ca_n_heads=0, head_dim_override=16)
        attn = model.cross_attention_layers["0"].attn
        assert cfg.head_dim == 16
        assert attn.head_dim == 16
        assert attn.q_proj.weight.shape == (cfg.n_heads * 16, cfg.dim) == (128, 64)


TP_LAYOUTS = {
    "tp2": ((2,), ("tp",)),
    "dp_shard2_tp2": ((2, 2), ("dp_shard", "tp")),
}
"""Gloo CPU meshes: tensor parallelism alone, and under FSDP2 on a ``dp_shard`` dimension."""


def _tp_placement(param: torch.Tensor):
    """The placement of ``param`` on the ``tp`` mesh dimension, or None when ``tp`` does not
    shard it."""
    names = param.device_mesh.mesh_dim_names if isinstance(param, DTensor) else None
    if not names or "tp" not in names:
        return None
    return param.placements[names.index("tp")]


def _check_sharded_blocks_match_unsharded(
    rank: int, world: int, port: int, layout: str, n_kv_heads: int, activation: str
) -> None:
    sizes, names = TP_LAYOUTS[layout]
    with gloo_group(rank, world, port):
        torch.manual_seed(0)
        config = ModelConfig(
            dim=64,
            n_layers=2,
            n_heads=4,
            vocab_size=128,
            max_seq_len=32,
            activation=activation,
            tie_embeddings=True,
        )
        vlm = CrossAttentionConfig(
            cross_attention_every_n_layers=1, cross_attention_n_kv_heads=n_kv_heads
        )
        model = Transformer(config, vlm_config=vlm)
        with torch.no_grad():
            for name, param in model.cross_attention_layers.named_parameters():
                if name.endswith(("o_proj.weight", "down_proj.weight")):
                    param.normal_(std=0.05)
        reference = copy.deepcopy(model)
        mesh = init_device_mesh("cpu", sizes, mesh_dim_names=names)
        apply_tensor_parallel(model, mesh)
        if "dp_shard" in names:
            apply_fsdp2(model, mesh, mp_policy=default_mp_policy(torch.float32))

        for name, param in model.cross_attention_layers.named_parameters():
            if name.endswith("_proj.weight"):
                row = name.endswith(("o_proj.weight", "down_proj.weight"))
                assert _tp_placement(param) == Shard(1 if row else 0), name
            else:
                assert _tp_placement(param) is None, name

        generator = torch.Generator().manual_seed(1)
        tokens = torch.randint(0, 128, (2, 16), generator=generator)
        features = torch.randn(2, 5, 64, generator=generator)
        mask = torch.tensor([[True, True, True, False, False], [False] * 5])
        results = []
        for each in (model, reference):
            image = features.clone().requires_grad_()
            logits = each(tokens, modality=ModalityContext(image_features=image, image_mask=mask))
            F.cross_entropy(logits.flatten(0, 1), tokens.flatten()).backward()
            results.append((logits.detach(), image.grad))
        (logits, image_grad), (expected_logits, expected_image_grad) = results
        torch.testing.assert_close(logits, expected_logits)
        torch.testing.assert_close(image_grad, expected_image_grad)
        expected = dict(reference.named_parameters())
        for name, param in model.named_parameters():
            grad = param.grad.full_tensor() if isinstance(param.grad, DTensor) else param.grad
            torch.testing.assert_close(grad, expected[name].grad, msg=name)


def _check_vlm_build_shards_cross_attention(rank: int, world: int, port: int, layout: str) -> None:
    sizes, names = TP_LAYOUTS[layout]
    with gloo_group(rank, world, port):
        torch.manual_seed(0)
        model = build_parallel_model(
            ModelConfig(
                dim=64, n_layers=2, n_heads=4, vocab_size=128, max_seq_len=64, tie_embeddings=True
            ),
            torch.device("cpu"),
            init_device_mesh("cpu", sizes, mesh_dim_names=names),
            vision_config=VisionEncoderConfig(type="random", feature_dim=96, num_tokens=8),
            adapter_config=AdapterConfig(),
            vlm_config=CrossAttentionConfig(max_text_len=32, cross_attention_every_n_layers=1),
            param_dtype=torch.float32,
        )
        blocks = model.transformer.cross_attention_layers
        assert len(blocks) == 2
        for name, param in blocks.named_parameters():
            if name.endswith("_proj.weight"):
                assert _tp_placement(param) is not None, name
                if name.endswith(("o_proj.weight", "down_proj.weight")):
                    assert not param.full_tensor().any(), name

        pixels = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(1))
        tokens = torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(2))
        logits, _ = model(pixels, tokens)
        assert torch.isfinite(logits).all()
        F.cross_entropy(logits.flatten(0, 1).float(), tokens.flatten()).backward()
        for name, block in blocks.items():
            assert block.attn.o_proj.weight.grad.full_tensor().any(), name


class TestCrossAttentionTensorParallel:
    """Under tensor parallelism on gloo CPU ranks, alone or under FSDP2, every projection of
    the cross-attention blocks is sharded over ``tp`` (Q/K/V and the MLP's input projections
    column-wise, O and ``down_proj`` row-wise; the norms are not), and the model computes
    what an unsharded copy computes from the same image features: the logits, every
    parameter's full gradient and the gradient that reaches the image features. Tied
    embeddings turn sequence parallelism off, which the blocks need."""

    @pytest.mark.parametrize(
        ("layout", "n_kv_heads", "activation"),
        [
            pytest.param("tp2", 0, "silu", id="tp2-mha-swiglu"),
            pytest.param("tp2", 2, "gelu", id="tp2-gqa-gelu"),
            pytest.param("dp_shard2_tp2", 2, "silu", id="dp_shard2_tp2-gqa-swiglu"),
        ],
    )
    def test_sharded_blocks_match_an_unsharded_copy(self, layout, n_kv_heads, activation):
        world = math.prod(TP_LAYOUTS[layout][0])
        spawn(_check_sharded_blocks_match_unsharded, world, layout, n_kv_heads, activation)

    @pytest.mark.parametrize("layout", sorted(TP_LAYOUTS))
    def test_the_vlm_build_shards_the_blocks_and_keeps_them_identity_at_init(self, layout):
        """The VLM build applies the plan on the meta device; materializing it still
        zero-initializes each block's output projections, which then train."""
        spawn(_check_vlm_build_shards_cross_attention, math.prod(TP_LAYOUTS[layout][0]), layout)
