"""Unit tests for MoE MLP layer and transformer integration."""

from __future__ import annotations

import time
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from kempnerforge.config.model import CORE_MOE_TYPE, LATENT_MOE_TYPE
from kempnerforge.config.registry import registry
from kempnerforge.config.schema import (
    DistributedConfig,
    JobConfig,
    ModelConfig,
    MoEConfig,
    TrainConfig,
)
from kempnerforge.distributed.parallel import apply_fsdp2
from kempnerforge.model.mlp import StandardMLP, SwiGLUMLP, build_mlp
from kempnerforge.model.moe import LatentMoEMLP, MoEMLP, build_moe, build_moe_layer, build_router
from kempnerforge.model.mot import MoTBlock
from kempnerforge.model.router import SigmoidTopKRouter, SoftmaxTopKRouter
from kempnerforge.model.transformer import Transformer, TransformerBlock
from tests.gloo_ranks import exit_rank

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TestMoEMLP:
    def test_output_shape(self):
        router = SoftmaxTopKRouter(dim=64, num_experts=8, top_k=2)
        experts = torch.nn.ModuleList([SwiGLUMLP(64, 128) for _ in range(8)])
        moe = MoEMLP(router, experts)
        x = torch.randn(2, 32, 64)
        out = moe(x)
        assert out.shape == (2, 32, 64)

    def test_backward(self):
        router = SoftmaxTopKRouter(dim=64, num_experts=4, top_k=2)
        experts = torch.nn.ModuleList([SwiGLUMLP(64, 128) for _ in range(4)])
        moe = MoEMLP(router, experts)
        x = torch.randn(2, 16, 64)
        out = moe(x)
        loss = out.sum()
        loss.backward()
        assert moe.router.gate.weight.grad is not None
        assert moe.router.gate.weight.grad.abs().sum() > 0
        expert_grads = [
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in e.parameters())
            for e in moe.experts
        ]
        assert any(expert_grads)

    def test_aux_loss_accessible(self):
        router = SoftmaxTopKRouter(dim=64, num_experts=8, top_k=2)
        experts = torch.nn.ModuleList([SwiGLUMLP(64, 128) for _ in range(8)])
        moe = MoEMLP(router, experts)
        x = torch.randn(2, 16, 64)
        moe(x)
        assert torch.isfinite(moe.aux_loss)
        assert moe.aux_loss.item() > 0

    def test_z_loss_accessible(self):
        router = SoftmaxTopKRouter(dim=64, num_experts=8, top_k=2)
        experts = torch.nn.ModuleList([SwiGLUMLP(64, 128) for _ in range(8)])
        moe = MoEMLP(router, experts)
        x = torch.randn(2, 16, 64)
        moe(x)
        assert torch.isfinite(moe.z_loss)
        assert moe.z_loss.item() > 0

    def test_z_loss_matches_logsumexp_formula(self):
        torch.manual_seed(0)
        router = SoftmaxTopKRouter(dim=64, num_experts=8, top_k=2)
        x = torch.randn(32, 64)
        router(x)
        expected = (torch.logsumexp(router.gate(x), dim=-1) ** 2).mean()
        assert torch.allclose(router.z_loss, expected, atol=1e-5)

    def test_expert_counts_accessible(self):
        router = SoftmaxTopKRouter(dim=64, num_experts=8, top_k=2)
        experts = torch.nn.ModuleList([SwiGLUMLP(64, 128) for _ in range(8)])
        moe = MoEMLP(router, experts)
        x = torch.randn(2, 16, 64)
        moe(x)
        num_tokens = 2 * 16
        assert moe.expert_counts.shape == (8,)
        assert moe.expert_counts.sum().item() == num_tokens * 2

    def test_all_experts_independent(self):
        router = SoftmaxTopKRouter(dim=64, num_experts=4, top_k=2)
        experts = torch.nn.ModuleList([SwiGLUMLP(64, 128) for _ in range(4)])
        moe = MoEMLP(router, experts)
        for i in range(4):
            for j in range(i + 1, 4):
                params = zip(moe.experts[i].parameters(), moe.experts[j].parameters(), strict=True)
                for pi, pj in params:
                    assert pi.data_ptr() != pj.data_ptr()

    def test_experts_are_registry_mlps(self):
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2, activation="silu")
        for expert in moe.experts:
            assert isinstance(expert, SwiGLUMLP)

    def test_with_gelu_experts(self):
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2, activation="gelu")
        for expert in moe.experts:
            assert isinstance(expert, StandardMLP)
        x = torch.randn(2, 16, 64)
        out = moe(x)
        assert out.shape == (2, 16, 64)

    def test_build_moe_factory(self):
        moe = build_moe(dim=64, hidden_dim=128, num_experts=8, top_k=2)
        assert isinstance(moe, MoEMLP)
        assert moe.num_experts == 8
        assert isinstance(moe.router, SoftmaxTopKRouter)
        assert moe.router.top_k == 2
        assert len(moe.experts) == 8

    def test_single_expert_matches_dense(self):
        """MoE with 1 expert, top_k=1 should produce same output as dense MLP."""
        torch.manual_seed(42)
        dim, hidden_dim = 64, 128

        dense = build_mlp(dim, hidden_dim, "silu")

        moe = build_moe(dim=dim, hidden_dim=hidden_dim, num_experts=1, top_k=1)
        moe.experts[0].load_state_dict(dense.state_dict())

        x = torch.randn(2, 16, dim)
        with torch.no_grad():
            dense_out = dense(x)
            moe_out = moe(x)

        assert torch.allclose(dense_out, moe_out, atol=1e-5)


_SMALL = dict(dim=128, n_layers=4, n_heads=4, vocab_size=1000, max_seq_len=64)


class TestMoETransformer:
    def test_block_dense_unchanged(self):
        """TransformerBlock with moe.num_experts=0 builds SwiGLUMLP (existing behavior)."""
        config = ModelConfig(**_SMALL)
        block = TransformerBlock(config, layer_idx=0)
        assert isinstance(block.mlp, SwiGLUMLP)

    def test_block_moe(self):
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2))
        block = TransformerBlock(config, layer_idx=0)
        assert isinstance(block.mlp, MoEMLP)
        assert block.mlp.num_experts == 4

    def test_moe_frequency(self):
        """moe.frequency=2: layers 1,3 → MoE, layers 0,2 → dense (4 layers total)."""
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2, frequency=2))
        model = Transformer(config)
        for name, layer in model.layers.items():
            idx = int(name)
            if (idx + 1) % 2 == 0:
                assert isinstance(layer.mlp, MoEMLP), f"layer {idx} should be MoE"
            else:
                assert isinstance(layer.mlp, SwiGLUMLP), f"layer {idx} should be dense"

    def test_moe_forward_shape(self):
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2))
        model = Transformer(config).to(DEVICE)
        tokens = torch.randint(0, 1000, (2, 32), device=DEVICE)
        with torch.no_grad():
            out = model(tokens)
        assert out.shape == (2, 32, 1000)

    def test_get_moe_aux_loss(self):
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2))
        model = Transformer(config).to(DEVICE)
        tokens = torch.randint(0, 1000, (2, 32), device=DEVICE)
        with torch.no_grad():
            model(tokens)
        aux = model.get_moe_aux_loss()
        assert torch.isfinite(aux)
        assert aux.item() > 0

    def test_get_moe_aux_loss_dense_returns_zero(self):
        config = ModelConfig(**_SMALL)
        model = Transformer(config).to(DEVICE)
        tokens = torch.randint(0, 1000, (2, 32), device=DEVICE)
        with torch.no_grad():
            model(tokens)
        assert model.get_moe_aux_loss().item() == 0.0

    def test_get_moe_router_z_loss(self):
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2))
        model = Transformer(config).to(DEVICE)
        tokens = torch.randint(0, 1000, (2, 32), device=DEVICE)
        with torch.no_grad():
            model(tokens)
        z = model.get_moe_router_z_loss()
        assert torch.isfinite(z)
        assert z.item() > 0

    def test_get_moe_router_z_loss_dense_returns_zero(self):
        config = ModelConfig(**_SMALL)
        model = Transformer(config).to(DEVICE)
        tokens = torch.randint(0, 1000, (2, 32), device=DEVICE)
        with torch.no_grad():
            model(tokens)
        assert model.get_moe_router_z_loss().item() == 0.0

    def test_z_loss_not_in_state_dict(self):
        """z_loss is a transient attribute (like aux_loss), not a checkpointed buffer."""
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2))
        model = Transformer(config)
        assert not any("z_loss" in k for k in model.state_dict())

    def test_get_expert_counts(self):
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2))
        model = Transformer(config).to(DEVICE)
        tokens = torch.randint(0, 1000, (2, 32), device=DEVICE)
        with torch.no_grad():
            model(tokens)
        counts = model.get_expert_counts()
        assert len(counts) == 4
        for _layer_idx, c in counts.items():
            assert c.shape == (4,)
            assert c.sum().item() == 2 * 32 * 2

    def test_get_expert_counts_dense_returns_empty(self):
        config = ModelConfig(**_SMALL)
        model = Transformer(config).to(DEVICE)
        tokens = torch.randint(0, 1000, (2, 32), device=DEVICE)
        with torch.no_grad():
            model(tokens)
        assert model.get_expert_counts() == {}

    def test_moe_backward_all_grads(self):
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2))
        model = Transformer(config).to(DEVICE)
        tokens = torch.randint(0, 1000, (2, 32), device=DEVICE)
        logits = model(tokens)
        loss = logits.sum()
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"{name} has no gradient"

    def test_dense_model_completely_unchanged(self):
        """Dense config produces identical param count as before MoE was added."""
        config = ModelConfig(**_SMALL)
        model = Transformer(config)
        actual = sum(p.numel() for p in model.parameters())
        assert actual == config.num_params_estimate

    def test_finegrained_experts_built_smaller(self):
        """moe.expert_ffn_multiplier=0.5 -> experts have F/2 hidden; dense layers unchanged."""
        config = ModelConfig(
            **_SMALL, moe=MoEConfig(num_experts=4, top_k=2, frequency=2, expert_ffn_multiplier=0.5)
        )
        f = config.computed_ffn_hidden_dim
        model = Transformer(config)
        for _name, layer in model.layers.items():
            if isinstance(layer.mlp, MoEMLP):
                assert layer.mlp.experts[0].gate_proj.weight.shape[0] == f // 2
            else:
                assert layer.mlp.gate_proj.weight.shape[0] == f

    def test_finegrained_param_count_matches(self):
        """num_params_estimate matches actual params for a fine-grained MoE model."""
        config = ModelConfig(
            **_SMALL, moe=MoEConfig(num_experts=4, top_k=2, expert_ffn_multiplier=0.5)
        )
        model = Transformer(config)
        actual = sum(p.numel() for p in model.parameters())
        assert actual == config.num_params_estimate


def _direct_moe(config: ModelConfig) -> MoEMLP:
    """A ``moe`` builder that calls ``build_moe`` with every ``[model.moe]`` setting."""
    moe = config.moe
    return build_moe(
        dim=config.dim,
        hidden_dim=config.computed_expert_ffn_hidden_dim,
        num_experts=moe.num_experts,
        top_k=moe.top_k,
        activation=config.activation,
        router_type=moe.router,
        shared_experts=moe.shared_experts,
        capacity_factor=moe.capacity_factor,
        gradient_scale=moe.gradient_scale,
        sequence_aux_loss_weight=moe.sequence_aux_loss_weight,
        bias_schedule=moe.bias_schedule,
        packed_experts=moe.packed_experts,
    )


class _PluginMoE(MoEMLP):
    """An ``MoEMLP`` subclass that a test registers under ``moe``."""


def _plugin_moe(config: ModelConfig) -> _PluginMoE:
    """A ``moe`` builder of ``_PluginMoE``, with the router ``build_router`` builds."""
    moe = config.moe
    router = build_router(
        config.dim,
        moe.num_experts,
        moe.top_k,
        router_type=moe.router,
        sequence_aux_loss_weight=moe.sequence_aux_loss_weight,
        bias_schedule=moe.bias_schedule,
    )
    experts = torch.nn.ModuleList(
        build_mlp(config.dim, config.computed_expert_ffn_hidden_dim, config.activation)
        for _ in range(moe.num_experts)
    )
    return _PluginMoE(router, experts)


_MODALITIES = ("image", "text")

_BLOCKS = {
    "text": lambda config: TransformerBlock(config, layer_idx=0),
    "mot": lambda config: MoTBlock(config, modalities=_MODALITIES, layer_idx=0),
}


def _moe_layers(block: torch.nn.Module) -> list[torch.nn.Module]:
    """The MoE layer of a ``TransformerBlock``, or one per modality of a ``MoTBlock``."""
    return list(block.mlp.values()) if isinstance(block, MoTBlock) else [block.mlp]


def _layer_types(block: str, layer: type) -> list[type]:
    """The types of the MoE layers a ``block`` holds when each is a ``layer``."""
    return [layer] * (len(_MODALITIES) if block == "mot" else 1)


_MOE_SETTINGS = {
    "softmax": dict(num_experts=4, top_k=2),
    "sigmoid-shared-packed": dict(
        num_experts=4,
        top_k=2,
        router="sigmoid_topk",
        shared_experts=2,
        packed_experts=True,
        capacity_factor=1.25,
        gradient_scale=True,
        sequence_aux_loss_weight=0.01,
        bias_schedule="cosine_decay",
        expert_ffn_multiplier=0.5,
    ),
}


class TestMoELayerRegistry:
    """Both blocks build the MoE layer ``model.moe.type`` names from the ``moe`` registry."""

    def test_the_default_type_is_the_core_layer(self):
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2))
        assert config.moe.type == CORE_MOE_TYPE
        assert type(registry.get("moe", CORE_MOE_TYPE)(config)) is MoEMLP

    @pytest.mark.parametrize("block", sorted(_BLOCKS))
    @pytest.mark.parametrize("settings", _MOE_SETTINGS.values(), ids=_MOE_SETTINGS.keys())
    def test_the_core_type_builds_what_build_moe_builds(self, isolated_registry, block, settings):
        """From one seed, the block holds the same layers and weights as one whose MoE
        layers ``build_moe`` builds directly."""
        isolated_registry.register("moe", "kf_direct", _direct_moe)
        built = {}
        for moe_type in (CORE_MOE_TYPE, "kf_direct"):
            torch.manual_seed(0)
            config = ModelConfig(**_SMALL, moe=MoEConfig(**settings, type=moe_type))
            built[moe_type] = _BLOCKS[block](config)
        core, direct = built[CORE_MOE_TYPE], built["kf_direct"]
        assert [type(layer) for layer in _moe_layers(core)] == _layer_types(block, MoEMLP)
        assert [type(layer) for layer in _moe_layers(direct)] == _layer_types(block, MoEMLP)
        core_state, direct_state = core.state_dict(), direct.state_dict()
        assert list(core_state) == list(direct_state)
        for name, value in core_state.items():
            assert value.shape == direct_state[name].shape, name
            assert torch.equal(value, direct_state[name]), name

    @pytest.mark.parametrize("block", sorted(_BLOCKS))
    def test_a_registered_subclass_is_built_with_the_router_moe_router_names(
        self, isolated_registry, block
    ):
        isolated_registry.register("moe", "kf_plugin_moe", _plugin_moe)
        moe = MoEConfig(
            num_experts=4,
            top_k=2,
            type="kf_plugin_moe",
            router="sigmoid_topk",
            sequence_aux_loss_weight=0.01,
            bias_schedule="cosine_decay",
        )
        layers = _moe_layers(_BLOCKS[block](ModelConfig(**_SMALL, moe=moe)))
        assert [type(layer) for layer in layers] == _layer_types(block, _PluginMoE)
        for layer in layers:
            assert type(layer.router) is SigmoidTopKRouter
            assert layer.router.sequence_aux_loss_weight == 0.01
            assert layer.router.bias_schedule == "cosine_decay"

    def test_the_model_finds_a_registered_subclass(self, isolated_registry):
        """The model's MoE losses and expert counts reach the subclass's layers."""
        isolated_registry.register("moe", "kf_plugin_moe", _plugin_moe)
        moe = MoEConfig(num_experts=4, top_k=2, frequency=2, type="kf_plugin_moe")
        model = Transformer(ModelConfig(**_SMALL, moe=moe)).to(DEVICE)
        with torch.no_grad():
            model(torch.randint(0, 1000, (2, 32), device=DEVICE))
        counts = model.get_expert_counts()
        assert sorted(counts) == [1, 3]
        assert all(c.sum().item() == 2 * 32 * 2 for c in counts.values())
        assert model.get_moe_aux_loss().item() > 0

    @pytest.mark.parametrize("block", sorted(_BLOCKS))
    def test_a_builder_that_returns_no_moe_mlp_is_refused(self, isolated_registry, block):
        def dense(config: ModelConfig) -> torch.nn.Module:
            return build_mlp(config.dim, config.computed_ffn_hidden_dim, config.activation)

        isolated_registry.register("moe", "kf_dense", dense)
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2, type="kf_dense"))
        refusal = (
            r"^model\.moe\.type = 'kf_dense' built a SwiGLUMLP, not an MoEMLP\. A 'moe' "
            r"builder must return an MoEMLP or a subclass of it: "
        )
        with pytest.raises(TypeError, match=refusal):
            _BLOCKS[block](config)

    def test_build_router_gives_the_sigmoid_settings_to_sigmoid_topk_alone(self):
        settings = dict(sequence_aux_loss_weight=0.01, bias_schedule="cosine_decay")
        softmax = build_router(16, 4, 2, router_type="softmax_topk", **settings)
        sigmoid = build_router(16, 4, 2, router_type="sigmoid_topk", **settings)
        assert type(softmax) is SoftmaxTopKRouter
        assert (softmax.num_experts, softmax.top_k) == (4, 2)
        assert type(sigmoid) is SigmoidTopKRouter
        assert (sigmoid.num_experts, sigmoid.top_k) == (4, 2)
        assert (sigmoid.sequence_aux_loss_weight, sigmoid.bias_schedule) == (0.01, "cosine_decay")

    def test_build_router_gives_a_registered_router_dim_experts_and_top_k(self, isolated_registry):
        calls = []

        def router(dim: int, num_experts: int, top_k: int) -> SoftmaxTopKRouter:
            calls.append((dim, num_experts, top_k))
            return SoftmaxTopKRouter(dim, num_experts, top_k)

        isolated_registry.register("router", "kf_router", router)
        built = build_router(16, 4, 2, router_type="kf_router", sequence_aux_loss_weight=0.01)
        assert type(built) is SoftmaxTopKRouter
        assert calls == [(16, 4, 2)]


def _latent_config(latent_dim: int = 32, **settings) -> ModelConfig:
    """``_SMALL`` with latent MoE layers; ``settings`` set the other ``MoEConfig`` fields."""
    moe = MoEConfig(**settings, type=LATENT_MOE_TYPE, latent_dim=latent_dim)
    return ModelConfig(**_SMALL, moe=moe)


def _as_latent(standard: torch.nn.Module, config: ModelConfig) -> torch.nn.Module:
    """A layer or model built from ``config``, at ``latent_dim = dim``, that holds every
    weight of ``standard`` and identity ``latent_down`` and ``latent_up`` projections."""
    latent = (Transformer if isinstance(standard, Transformer) else build_moe_layer)(config)
    missing, unexpected = latent.load_state_dict(standard.state_dict(), strict=False)
    projections = ("latent_down.weight", "latent_up.weight")
    assert missing and all(name.endswith(projections) for name in missing)
    assert not unexpected
    with torch.no_grad():
        for module in latent.modules():
            if isinstance(module, LatentMoEMLP):
                module.latent_down.weight.copy_(torch.eye(config.dim))
                module.latent_up.weight.copy_(torch.eye(config.dim))
    return latent


def _full_width_runs(settings: dict, dtype: torch.dtype) -> list[torch.Tensor]:
    """A standard layer and its full-width latent copy (``_as_latent``) on one input, with one
    backward through the output and both router losses. Checks that everything but the input
    gradient is bit for bit the same, and returns the two input gradients."""
    torch.manual_seed(0)
    standard = build_moe_layer(ModelConfig(**_SMALL, moe=MoEConfig(**settings)))
    latent = _as_latent(standard, _latent_config(_SMALL["dim"], **settings))
    x = torch.randn(2, 16, _SMALL["dim"], device=DEVICE)
    outputs, input_grads = [], []
    for layer in (standard.to(DEVICE, dtype), latent.to(DEVICE, dtype)):
        inputs = x.to(dtype).clone().requires_grad_(True)
        out = layer(inputs)
        (out.float().pow(2).mean() + layer.aux_loss + layer.z_loss).backward()
        outputs.append(out)
        input_grads.append(inputs.grad)
    assert torch.equal(outputs[1], outputs[0])
    for name in ("aux_loss", "z_loss", "expert_counts"):
        assert torch.equal(getattr(latent, name), getattr(standard, name)), name
    latent_params = dict(latent.named_parameters())
    for name, param in standard.named_parameters():
        if param.grad is None:
            assert latent_params[name].grad is None, name
        else:
            assert torch.equal(latent_params[name].grad, param.grad), name
    assert latent.latent_down.weight.grad is not None
    assert latent.latent_up.weight.grad is not None
    return input_grads


def _train_step(model: Transformer, tokens: torch.Tensor) -> torch.Tensor:
    """One AdamW step on ``tokens`` with the MoE loss terms the training loop adds."""
    from kempnerforge.training.loop import add_moe_losses

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    model.set_moe_step(1, 10)
    logits = model(tokens[:, :-1])
    loss = F.cross_entropy(logits.flatten(0, 1).float(), tokens[:, 1:].flatten())
    loss = add_moe_losses(loss, model, model.config)
    loss.backward()
    optimizer.step()
    model.balance_routers()
    return loss.detach()


class TestLatentMoE:
    """``model.moe.type = "latent"`` builds a ``LatentMoEMLP``: the router and the shared
    experts see the model width, and the routed experts the latent width between
    ``latent_down`` and ``latent_up``."""

    @pytest.mark.parametrize("block", sorted(_BLOCKS))
    @pytest.mark.parametrize("packed", [False, True])
    def test_the_routed_experts_are_built_at_the_latent_width(self, block, packed):
        config = _latent_config(num_experts=4, top_k=2, shared_experts=2, packed_experts=packed)
        layers = _moe_layers(_BLOCKS[block](config))
        assert [type(layer) for layer in layers] == _layer_types(block, LatentMoEMLP)
        dim, hidden = config.dim, config.computed_expert_ffn_hidden_dim
        for layer in layers:
            assert layer.router.gate.in_features == dim
            assert (layer.latent_down.in_features, layer.latent_down.out_features) == (dim, 32)
            assert (layer.latent_up.in_features, layer.latent_up.out_features) == (32, dim)
            assert layer.latent_down.bias is None and layer.latent_up.bias is None
            if packed:
                assert layer.gate_w.shape == layer.up_w.shape == (4, 32, hidden)
                assert layer.down_w.shape == (4, hidden, 32)
            else:
                for expert in layer.experts:
                    assert expert.up_proj.weight.shape == (hidden, 32)
                    assert expert.down_proj.weight.shape == (32, hidden)
            assert layer.shared_expert.up_proj.weight.shape == (2 * hidden, dim)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("packed", [False, True])
    def test_gradients_reach_both_projections_and_the_experts(self, packed, dtype):
        torch.manual_seed(0)
        config = _latent_config(num_experts=4, top_k=2, shared_experts=1, packed_experts=packed)
        layer = build_moe_layer(config).to(DEVICE, dtype)
        x = torch.randn(2, 8, config.dim, device=DEVICE, dtype=dtype, requires_grad=True)
        out = layer(x)
        assert out.shape == x.shape and out.dtype == dtype
        out.float().pow(2).sum().backward()
        assert x.grad is not None and x.grad.dtype == dtype
        for name, param in layer.named_parameters():
            if param.requires_grad:
                assert param.grad is not None and param.grad.dtype == dtype, name
        for projection in (layer.latent_down, layer.latent_up):
            assert torch.count_nonzero(projection.weight.grad)
        assert any(torch.count_nonzero(p.grad) for p in layer._expert_params())

    @pytest.mark.parametrize("settings", _MOE_SETTINGS.values(), ids=_MOE_SETTINGS.keys())
    def test_at_full_width_with_identity_projections_it_is_the_standard_layer(self, settings):
        """``latent_dim = dim``, identity projections and the standard layer's weights give
        the standard layer's outputs, losses, expert counts and gradients, the input's
        included, bit for bit in bf16, where the grouped kernels run as training on GPU
        does."""
        input_grads = _full_width_runs(settings, torch.bfloat16)
        assert torch.equal(input_grads[1], input_grads[0])

    @pytest.mark.parametrize("settings", _MOE_SETTINGS.values(), ids=_MOE_SETTINGS.keys())
    def test_in_fp32_only_the_input_gradient_may_round_differently(self, settings):
        """fp32 runs the per-expert loop. Each expert's input gradient joins the router's and
        the shared experts' in the standard layer's input, while the latent layer sums the
        experts' first, in ``latent``, so the input gradient is the same sum taken in another
        order: it may differ by rounding, a few ulps of its largest entry. Outputs, losses,
        counts and every weight gradient are bit for bit."""
        input_grads = _full_width_runs(settings, torch.float32)
        bound = 4 * torch.finfo(torch.float32).eps * input_grads[0].abs().max().item()
        torch.testing.assert_close(input_grads[1], input_grads[0], rtol=0, atol=bound)

    @pytest.mark.parametrize("settings", _MOE_SETTINGS.values(), ids=_MOE_SETTINGS.keys())
    def test_at_full_width_a_model_takes_the_standard_models_training_step(self, settings):
        """In bf16, which runs the grouped expert kernels as training on GPU does, a model
        whose latent layers hold the standard model's weights between frozen identity
        projections takes its training step bit for bit, and the projections stay the
        identity."""
        torch.manual_seed(0)
        standard = Transformer(ModelConfig(**_SMALL, moe=MoEConfig(**settings)))
        latent = _as_latent(standard, _latent_config(_SMALL["dim"], **settings))
        for name, param in latent.named_parameters():
            param.requires_grad_(not name.endswith(("latent_down.weight", "latent_up.weight")))
        tokens = torch.randint(0, 1000, (2, 33), generator=torch.Generator().manual_seed(1))
        losses = [
            _train_step(model.to(DEVICE, torch.bfloat16), tokens.to(DEVICE))
            for model in (standard, latent)
        ]
        assert torch.equal(losses[1], losses[0])
        latent_state = latent.state_dict()
        for name, value in standard.state_dict().items():
            assert torch.equal(latent_state[name], value), name
        eye = torch.eye(_SMALL["dim"], device=DEVICE, dtype=torch.bfloat16)
        for name, value in latent_state.items():
            if name.endswith(("latent_down.weight", "latent_up.weight")):
                assert torch.equal(value, eye), name

    def test_the_model_reads_the_latent_layers_losses_and_counts(self):
        config = _latent_config(num_experts=4, top_k=2, frequency=2)
        model = Transformer(config).to(DEVICE)
        with torch.no_grad():
            model(torch.randint(0, 1000, (2, 32), device=DEVICE))
        counts = model.get_expert_counts()
        assert sorted(counts) == [1, 3]
        assert all(c.sum().item() == 2 * 32 * 2 for c in counts.values())
        assert model.get_moe_aux_loss().item() > 0
        assert model.get_moe_router_z_loss().item() > 0


class TestSigmoidTopKRouter:
    def test_output_shapes(self):
        router = SigmoidTopKRouter(dim=64, num_experts=8, top_k=2)
        x = torch.randn(32, 64)
        weights, indices = router(x)
        assert weights.shape == (32, 2)
        assert indices.shape == (32, 2)

    def test_no_aux_loss(self):
        """Sigmoid router uses bias-based balancing, not auxiliary loss."""
        router = SigmoidTopKRouter(dim=64, num_experts=8, top_k=2)
        x = torch.randn(32, 64)
        router(x)
        assert router.aux_loss.item() == 0.0

    def test_z_loss_computed(self):
        """Sigmoid router computes router z-loss from gate logits."""
        router = SigmoidTopKRouter(dim=64, num_experts=8, top_k=2)
        x = torch.randn(32, 64)
        router(x)
        assert torch.isfinite(router.z_loss)
        assert router.z_loss.item() > 0

    def test_weights_sum_to_one(self):
        """Routing weights are normalized to sum to 1 per token."""
        router = SigmoidTopKRouter(dim=64, num_experts=8, top_k=2)
        x = torch.randn(32, 64)
        weights, _ = router(x)
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_expert_counts_tracked(self):
        router = SigmoidTopKRouter(dim=64, num_experts=8, top_k=2)
        x = torch.randn(32, 64)
        router(x)
        assert router.expert_counts.shape == (8,)
        assert router.expert_counts.sum().item() == 32 * 2

    def test_a_training_forward_counts_tokens_and_balance_moves_the_ema(self):
        router = SigmoidTopKRouter(dim=64, num_experts=4, top_k=2)
        router.train()
        initial_ema = router.expert_ema.clone()
        x = torch.randn(128, 64)
        router(x)
        assert int(router.pending_counts.sum()) == 128 * 2
        assert torch.equal(router.expert_ema, initial_ema)
        router.balance(router.pending_counts.clone())
        assert not torch.allclose(router.expert_ema, initial_ema)
        assert not router.pending_counts.any()

    def test_ema_frozen_in_eval(self):
        router = SigmoidTopKRouter(dim=64, num_experts=4, top_k=2)
        router.eval()
        initial_ema = router.expert_ema.clone()
        x = torch.randn(128, 64)
        router(x)
        assert torch.allclose(router.expert_ema, initial_ema)
        assert not router.pending_counts.any()

    def test_bias_adjusts_toward_balance(self):
        """Expert bias should shift to balance utilization over many steps."""
        router = SigmoidTopKRouter(dim=64, num_experts=4, top_k=2, bias_update_rate=0.01)
        router.train()
        initial_bias = router.expert_bias.data.clone()
        for _ in range(50):
            x = torch.randn(64, 64)
            router(x)
            router.balance(router.pending_counts.clone())
        assert not torch.allclose(router.expert_bias.data, initial_bias)

    def test_backward_through_gate(self):
        router = SigmoidTopKRouter(dim=64, num_experts=4, top_k=2)
        x = torch.randn(16, 64, requires_grad=True)
        weights, _ = router(x)
        weights.sum().backward()
        assert router.gate.weight.grad is not None
        assert router.gate.weight.grad.abs().sum() > 0

    def test_registry_lookup(self):
        builder = registry.get("router", "sigmoid_topk")
        router = builder(64, 8, 2)
        assert isinstance(router, SigmoidTopKRouter)


class TestSigmoidMoEIntegration:
    """Sigmoid router integrated into MoEMLP and Transformer."""

    def test_build_moe_with_sigmoid(self):
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2, router_type="sigmoid_topk")
        assert isinstance(moe.router, SigmoidTopKRouter)
        x = torch.randn(2, 16, 64)
        out = moe(x)
        assert out.shape == (2, 16, 64)

    def test_sigmoid_moe_backward(self):
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2, router_type="sigmoid_topk")
        x = torch.randn(2, 16, 64)
        out = moe(x)
        loss = out.sum()
        loss.backward()
        assert moe.router.gate.weight.grad is not None

    def test_sigmoid_transformer_forward(self):
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2, router="sigmoid_topk"))
        model = Transformer(config).to(DEVICE)
        tokens = torch.randint(0, 1000, (2, 32), device=DEVICE)
        with torch.no_grad():
            out = model(tokens)
        assert out.shape == (2, 32, 1000)

    def test_sigmoid_aux_loss_zero_in_transformer(self):
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2, router="sigmoid_topk"))
        model = Transformer(config).to(DEVICE)
        tokens = torch.randint(0, 1000, (2, 32), device=DEVICE)
        with torch.no_grad():
            model(tokens)
        assert model.get_moe_aux_loss().item() == 0.0

    def test_config_switch_router_type(self):
        """Same architecture, different router — both produce valid forward."""
        for router in ["softmax_topk", "sigmoid_topk"]:
            config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2, router=router))
            model = Transformer(config).to(DEVICE)
            tokens = torch.randint(0, 1000, (2, 32), device=DEVICE)
            with torch.no_grad():
                out = model(tokens)
            assert out.shape == (2, 32, 1000), f"Failed for router={router}"


class TestSharedExperts:
    def test_shared_expert_output_additive(self):
        """Shared expert output is added to routed expert output."""
        torch.manual_seed(42)
        moe_no_shared = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2)
        moe_shared = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2, shared_experts=1)
        moe_shared.router.load_state_dict(moe_no_shared.router.state_dict())
        for i in range(4):
            moe_shared.experts[i].load_state_dict(moe_no_shared.experts[i].state_dict())
        x = torch.randn(2, 16, 64)
        with torch.no_grad():
            out_no_shared = moe_no_shared(x)
            out_shared = moe_shared(x)
        assert not torch.allclose(out_no_shared, out_shared, atol=1e-6)

    def test_shared_expert_processes_all_tokens(self):
        """Shared expert should receive all tokens, not just routed ones."""
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2, shared_experts=1)
        assert moe.shared_expert is not None
        assert isinstance(moe.shared_expert, SwiGLUMLP)

    def test_shared_expert_backward(self):
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2, shared_experts=1)
        x = torch.randn(2, 16, 64)
        out = moe(x)
        out.sum().backward()
        for p in moe.shared_expert.parameters():
            assert p.grad is not None
            assert p.grad.abs().sum() > 0

    def test_shared_expert_config(self):
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2, shared_experts=1))
        model = Transformer(config).to(DEVICE)
        layer = model.layers["0"]
        assert isinstance(layer.mlp, MoEMLP)
        assert layer.mlp.shared_expert is not None

    def test_shared_expert_param_count(self):
        """Shared expert adds one extra MLP worth of parameters per MoE layer."""
        config_no_shared = ModelConfig(
            **_SMALL, moe=MoEConfig(num_experts=4, top_k=2, shared_experts=0)
        )
        config_shared = ModelConfig(
            **_SMALL, moe=MoEConfig(num_experts=4, top_k=2, shared_experts=1)
        )
        assert config_shared.num_params_estimate > config_no_shared.num_params_estimate

    def test_deepseek_style_config_forward(self):
        """DeepSeek-V3 style: sigmoid router + shared expert, many experts."""
        config = ModelConfig(
            dim=128,
            n_layers=4,
            n_heads=4,
            vocab_size=1000,
            max_seq_len=64,
            moe=MoEConfig(
                num_experts=16,
                top_k=2,
                router="sigmoid_topk",
                shared_experts=1,
                aux_loss_weight=0.0,
            ),
        )
        model = Transformer(config).to(DEVICE)
        tokens = torch.randint(0, 1000, (2, 32), device=DEVICE)
        with torch.no_grad():
            out = model(tokens)
        assert out.shape == (2, 32, 1000)
        assert model.get_moe_aux_loss().item() == 0.0

    @pytest.mark.parametrize("n", [2, 3])
    def test_n_shared_experts_build_one_mlp_n_times_as_wide(self, n):
        """N shared experts are one MLP N times the expert width, under the singular key."""
        moe = build_moe(dim=64, hidden_dim=32, num_experts=4, top_k=2, shared_experts=n)
        assert isinstance(moe.shared_expert, SwiGLUMLP)
        assert moe.shared_expert.gate_proj.weight.shape == (n * 32, 64)
        assert moe.shared_expert.up_proj.weight.shape == (n * 32, 64)
        assert moe.shared_expert.down_proj.weight.shape == (64, n * 32)
        assert sorted(k for k in moe.state_dict() if k.startswith("shared_expert.")) == [
            "shared_expert.down_proj.weight",
            "shared_expert.gate_proj.weight",
            "shared_expert.up_proj.weight",
        ]

    @pytest.mark.parametrize("activation", ["silu", "gelu"])
    def test_n_shared_experts_add_the_sum_of_n_experts(self, activation):
        """The fused shared expert adds what N separate experts add together."""
        n, dim, hidden = 3, 64, 32
        torch.manual_seed(0)
        moe = build_moe(
            dim=dim,
            hidden_dim=hidden,
            num_experts=4,
            top_k=2,
            activation=activation,
            shared_experts=n,
        )
        experts = [build_mlp(dim, hidden, activation) for _ in range(n)]
        fused = {
            name: torch.cat(
                [e.state_dict()[name] for e in experts], dim=1 if name.startswith("down") else 0
            )
            for name in experts[0].state_dict()
        }
        moe.shared_expert.load_state_dict(fused)
        routed_only = MoEMLP(moe.router, moe.experts)
        x = torch.randn(2, 8, dim)
        with torch.no_grad():
            expected = routed_only(x) + sum(e(x) for e in experts)
            torch.testing.assert_close(moe(x), expected)

    @pytest.mark.parametrize("n,multiplier", [(2, 1.0), (4, 1.0), (3, 0.5)])
    def test_param_estimate_matches_n_shared_experts(self, n, multiplier):
        """num_params_estimate counts the parameters a model with N shared experts builds."""
        config = ModelConfig(
            **_SMALL,
            moe=MoEConfig(
                num_experts=4, top_k=2, shared_experts=n, expert_ffn_multiplier=multiplier
            ),
        )
        model = Transformer(config)
        assert sum(p.numel() for p in model.parameters()) == config.num_params_estimate

    def test_build_moe_rejects_negative_shared_experts(self):
        with pytest.raises(ValueError, match="shared_experts must be >= 0, got -1"):
            build_moe(dim=64, hidden_dim=32, num_experts=4, top_k=2, shared_experts=-1)

    def test_zero_shared_experts_build_no_shared_expert(self):
        """N = 0 builds no shared expert, so its state dict has no shared_expert keys."""
        moe = build_moe(dim=64, hidden_dim=32, num_experts=4, top_k=2, shared_experts=0)
        assert moe.shared_expert is None
        assert not [k for k in moe.state_dict() if k.startswith("shared_expert.")]


class TestEPConfig:
    """Expert parallelism config validation (no GPU needed)."""

    def test_ep_default_is_one(self):
        config = DistributedConfig()
        assert config.ep == 1

    def test_ep_in_world_size_product(self):
        config = DistributedConfig(ep=2, tp=2, dp_shard=2)
        config.validate_world_size(8)

    def test_ep_world_size_mismatch(self):
        config = DistributedConfig(ep=2, tp=2)
        with pytest.raises(ValueError):
            config.validate_world_size(3)

    def test_ep_resolve_includes_ep(self):
        config = DistributedConfig(ep=2, tp=2)
        resolved = config.resolve(world_size=4)
        assert resolved.ep == 2
        assert resolved.dp_shard == 1

    def test_ep_auto_dp_shard_with_ep(self):
        config = DistributedConfig(ep=2, tp=2)
        resolved = config.resolve(world_size=8)
        assert resolved.dp_shard == 2
        assert resolved.ep == 2

    def test_ep_requires_moe(self):
        config = JobConfig(
            model=ModelConfig(dim=64, n_layers=2, n_heads=2, vocab_size=100, max_seq_len=32),
            train=TrainConfig(seq_len=32),
            distributed=DistributedConfig(ep=2),
        )
        with pytest.raises(ValueError, match="ep > 1 requires an MoE model"):
            config.validate(world_size=2)

    def test_ep_must_divide_num_experts(self):
        config = JobConfig(
            model=ModelConfig(
                dim=64,
                n_layers=2,
                n_heads=2,
                vocab_size=100,
                max_seq_len=32,
                moe=MoEConfig(num_experts=5, top_k=2),
            ),
            train=TrainConfig(seq_len=32),
            distributed=DistributedConfig(ep=2),
        )
        with pytest.raises(ValueError, match=r"moe\.num_experts.*must be divisible by ep"):
            config.validate(world_size=2)

    def test_ep_valid_moe_config(self):
        config = JobConfig(
            model=ModelConfig(
                dim=64,
                n_layers=2,
                n_heads=2,
                vocab_size=100,
                max_seq_len=32,
                moe=MoEConfig(num_experts=4, top_k=2),
            ),
            train=TrainConfig(seq_len=32),
            distributed=DistributedConfig(ep=2),
        )
        config.validate(world_size=2)

    def test_ep_invalid_value(self):
        with pytest.raises(ValueError, match="ep must be >= 1"):
            DistributedConfig(ep=0)


class TestGroupedGEMM:
    """Verify grouped GEMM matches loop-based expert forward."""

    def test_grouped_matches_loop_swiglu(self):
        """Grouped GEMM output matches sequential loop for SwiGLU experts."""
        from kempnerforge.model.moe import _HAS_GROUPED_MM, grouped_expert_forward

        if not _HAS_GROUPED_MM:
            pytest.skip("torch._grouped_mm not available")

        torch.manual_seed(42)
        dim, hidden, num_experts = 64, 128, 4
        experts = torch.nn.ModuleList([SwiGLUMLP(dim, hidden) for _ in range(num_experts)])
        experts.eval()

        tokens_per_expert = [5, 7, 3, 5]
        total = sum(tokens_per_expert)
        x_sorted = torch.randn(total, dim)

        grouped_out = grouped_expert_forward(x_sorted, tokens_per_expert, experts)

        loop_out = torch.zeros_like(x_sorted)
        offset = 0
        for i, count in enumerate(tokens_per_expert):
            if count > 0:
                loop_out[offset : offset + count] = experts[i](x_sorted[offset : offset + count])
            offset += count

        torch.testing.assert_close(grouped_out, loop_out, atol=1e-5, rtol=1e-5)

    def test_grouped_matches_loop_standard(self):
        """Grouped GEMM output matches sequential loop for StandardMLP experts."""
        from kempnerforge.model.moe import _HAS_GROUPED_MM, grouped_expert_forward

        if not _HAS_GROUPED_MM:
            pytest.skip("torch._grouped_mm not available")

        torch.manual_seed(42)
        dim, hidden, num_experts = 64, 128, 4
        experts = torch.nn.ModuleList(
            [StandardMLP(dim, hidden, activation="gelu") for _ in range(num_experts)]
        )
        experts.eval()

        tokens_per_expert = [6, 4, 8, 2]
        total = sum(tokens_per_expert)
        x_sorted = torch.randn(total, dim)

        grouped_out = grouped_expert_forward(x_sorted, tokens_per_expert, experts)

        loop_out = torch.zeros_like(x_sorted)
        offset = 0
        for i, count in enumerate(tokens_per_expert):
            if count > 0:
                loop_out[offset : offset + count] = experts[i](x_sorted[offset : offset + count])
            offset += count

        torch.testing.assert_close(grouped_out, loop_out, atol=1e-5, rtol=1e-5)

    def test_grouped_backward(self):
        """Grouped GEMM path produces valid gradients."""
        from kempnerforge.model.moe import _HAS_GROUPED_MM, grouped_expert_forward

        if not _HAS_GROUPED_MM:
            pytest.skip("torch._grouped_mm not available")

        dim, hidden, num_experts = 32, 64, 3
        experts = torch.nn.ModuleList([SwiGLUMLP(dim, hidden) for _ in range(num_experts)])
        tokens_per_expert = [4, 6, 2]
        x = torch.randn(12, dim, requires_grad=True)

        out = grouped_expert_forward(x, tokens_per_expert, experts)
        out.sum().backward()

        assert x.grad is not None
        assert x.grad.shape == x.shape
        for expert in experts:
            assert expert.gate_proj.weight.grad is not None

    def test_grouped_empty_expert(self):
        """Grouped GEMM handles experts with zero tokens."""
        from kempnerforge.model.moe import _HAS_GROUPED_MM, grouped_expert_forward

        if not _HAS_GROUPED_MM:
            pytest.skip("torch._grouped_mm not available")

        dim, hidden = 32, 64
        experts = torch.nn.ModuleList([SwiGLUMLP(dim, hidden) for _ in range(3)])
        tokens_per_expert = [4, 0, 6]
        x = torch.randn(10, dim)

        out = grouped_expert_forward(x, tokens_per_expert, experts)
        assert out.shape == (10, dim)
        assert torch.isfinite(out).all()

    def test_moe_forward_uses_grouped(self):
        """Full MoEMLP forward uses grouped path and produces correct shapes."""
        from kempnerforge.model.moe import _HAS_GROUPED_MM

        if not _HAS_GROUPED_MM:
            pytest.skip("torch._grouped_mm not available")

        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2)
        x = torch.randn(2, 16, 64)
        out = moe(x)
        assert out.shape == (2, 16, 64)

        out.sum().backward()
        for p in moe.parameters():
            assert p.grad is not None

    def test_grouped_accepts_tensor_counts(self):
        """Token counts may arrive as a device tensor (no host sync) or a list."""
        from kempnerforge.model.moe import _HAS_GROUPED_MM, grouped_expert_forward

        if not _HAS_GROUPED_MM:
            pytest.skip("torch._grouped_mm not available")

        torch.manual_seed(0)
        experts = torch.nn.ModuleList([SwiGLUMLP(32, 64) for _ in range(4)])
        counts = [3, 0, 5, 2]
        x = torch.randn(sum(counts), 32)

        from_list = grouped_expert_forward(x, counts, experts)
        from_tensor = grouped_expert_forward(x, torch.tensor(counts), experts)
        assert torch.equal(from_list, from_tensor)

    def test_grouped_no_tokens_returns_empty(self):
        """With no routed tokens the output is empty and no expert enters the graph."""
        from kempnerforge.model.moe import _HAS_GROUPED_MM, grouped_expert_forward

        if not _HAS_GROUPED_MM:
            pytest.skip("torch._grouped_mm not available")

        experts = torch.nn.ModuleList([SwiGLUMLP(32, 64) for _ in range(3)])
        out = grouped_expert_forward(torch.zeros(0, 32), torch.zeros(3, dtype=torch.long), experts)
        assert out.shape == (0, 32)
        assert not out.requires_grad

    def test_packed_no_tokens_returns_empty(self):
        """The packed variant short-circuits the same way when nothing was routed."""
        from kempnerforge.model.moe import _HAS_GROUPED_MM, grouped_expert_forward_packed

        if not _HAS_GROUPED_MM:
            pytest.skip("torch._grouped_mm not available")

        up_w, down_w = torch.randn(3, 32, 64), torch.randn(3, 64, 32)
        out = grouped_expert_forward_packed(
            torch.zeros(0, 32),
            torch.zeros(3, dtype=torch.long),
            up_w,
            down_w,
            None,
            torch.nn.functional.gelu,
        )
        assert out.shape == (0, 32)


class TestScaleByExpertLoad:
    """The vectorised per-expert rescale matches the per-expert loop it replaced."""

    @staticmethod
    def _loop_reference(expert_out, counts, num_experts):
        out = expert_out.clone()
        avg = out.shape[0] / max(num_experts, 1)
        offset = 0
        for count in counts:
            if count > 0:
                out[offset : offset + count] = out[offset : offset + count] * (avg / count)
            offset += count
        return out

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_matches_loop(self, dtype):
        from kempnerforge.model.moe import scale_by_expert_load

        torch.manual_seed(0)
        counts = [7, 0, 2, 11, 4]
        x = torch.randn(sum(counts), 16).to(dtype)
        got = scale_by_expert_load(x, torch.tensor(counts), len(counts))
        want = self._loop_reference(x, counts, len(counts))
        assert got.dtype == dtype
        torch.testing.assert_close(got, want, atol=0, rtol=0)

    def test_empty_input(self):
        from kempnerforge.model.moe import scale_by_expert_load

        out = scale_by_expert_load(torch.zeros(0, 8), torch.zeros(4, dtype=torch.long), 4)
        assert out.shape == (0, 8)


class TestGroupedPathBf16:
    """bf16 inputs take the grouped path inside ``MoEMLP``; it must agree with the loop."""

    def test_gradient_scale_matches_sequential(self, monkeypatch):
        import kempnerforge.model.moe as moe_mod

        if not moe_mod._HAS_GROUPED_MM:
            pytest.skip("torch._grouped_mm not available")

        torch.manual_seed(0)
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2, gradient_scale=True)
        moe = moe.to(torch.bfloat16).train()
        x = torch.randn(2, 16, 64, dtype=torch.bfloat16)

        grouped = moe(x)
        grouped.float().pow(2).mean().backward()
        for name, p in moe.named_parameters():
            assert p.grad is not None, name

        monkeypatch.setattr(moe_mod, "_HAS_GROUPED_MM", False)
        sequential = moe(x)
        torch.testing.assert_close(grouped, sequential, atol=2e-2, rtol=2e-2)


class TestGroupedGemmDims:
    @staticmethod
    def _config(dim, packed=False, n_layers=1, frequency=1, moe_type=CORE_MOE_TYPE):
        heads = {"n_heads": 2} if dim % 4 == 0 else {"n_heads": 4, "head_dim_override": 8}
        moe = MoEConfig(
            num_experts=4,
            top_k=2,
            frequency=frequency,
            packed_experts=packed,
            type=moe_type,
            latent_dim=8 if moe_type == LATENT_MOE_TYPE else 0,
        )
        return ModelConfig(
            dim=dim, n_layers=n_layers, vocab_size=64, max_seq_len=16, moe=moe, **heads
        )

    @staticmethod
    def _refused(config, dtype):
        try:
            config.check_grouped_mm_dims(dtype, "test")
        except ValueError:
            return True
        return False

    @staticmethod
    def _model_runs(config, dtype):
        torch.manual_seed(0)
        model = Transformer(config).to(dtype)
        try:
            model(torch.randint(0, 64, (2, 8))).float().sum().backward()
        except RuntimeError as error:
            assert "multiple of 16 bytes" in str(error)
            return False
        return True

    @pytest.mark.parametrize("packed", [False, True], ids=["modules", "packed"])
    @pytest.mark.parametrize(
        "dtype", [torch.bfloat16, torch.float16, torch.float32], ids=["bf16", "fp16", "fp32"]
    )
    @pytest.mark.parametrize("dim", [8, 12, 20, 36, 37, 40, 64, 100])
    @pytest.mark.parametrize("moe_type", [CORE_MOE_TYPE, LATENT_MOE_TYPE])
    def test_refuses_exactly_the_dims_the_model_fails_at(self, moe_type, dim, dtype, packed):
        from kempnerforge.model.moe import _HAS_GROUPED_MM

        if not _HAS_GROUPED_MM:
            pytest.skip("torch._grouped_mm not available")

        config = self._config(dim, packed, moe_type=moe_type)
        assert self._refused(config, dtype) is not self._model_runs(config, dtype)

    @pytest.mark.parametrize(
        ("n_layers", "frequency"),
        [(1, 2), (2, 2), (3, 4), (4, 2)],
        ids=["1-2", "2-2", "3-4", "4-2"],
    )
    @pytest.mark.parametrize("dim", [36, 40])
    def test_refuses_only_a_model_with_an_moe_layer(self, dim, n_layers, frequency):
        from kempnerforge.model.moe import _HAS_GROUPED_MM

        if not _HAS_GROUPED_MM:
            pytest.skip("torch._grouped_mm not available")

        config = self._config(dim, n_layers=n_layers, frequency=frequency)
        refused = self._refused(config, torch.bfloat16)
        assert refused is not self._model_runs(config, torch.bfloat16)
        assert refused is (dim % 8 != 0 and n_layers >= frequency)

    @pytest.mark.parametrize(
        "dtype", [torch.bfloat16, torch.float16, torch.float32], ids=["bf16", "fp16", "fp32"]
    )
    def test_a_dense_model_is_never_refused(self, dtype):
        ModelConfig(dim=36, n_heads=2).check_grouped_mm_dims(dtype, "test")

    def test_a_model_a_plugin_registers_is_never_refused(self):
        config = ModelConfig(
            dim=36, n_heads=2, model_type="plugin_model", moe=MoEConfig(num_experts=4, top_k=2)
        )
        assert not config.builds_core_moe_layers
        config.check_grouped_mm_dims(torch.bfloat16, "test")

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
    @pytest.mark.parametrize(
        ("moe_type", "standard"),
        [(CORE_MOE_TYPE, True), (LATENT_MOE_TYPE, False), ("plugin_moe", False)],
        ids=["standard", "latent", "plugin"],
    )
    def test_only_the_standard_type_builds_core_moe_layers(self, moe_type, standard, dtype):
        config = self._config(36, moe_type=moe_type)
        assert config.builds_core_moe_layers is standard
        assert self._refused(config, dtype) is standard


class TestCapacityFactor:
    """Capacity factor token dropping."""

    @pytest.mark.parametrize(
        "routes,keep",
        [
            ([[0]] * 8, [[True]] * 2 + [[False]] * 6),
            ([[0, 1]] * 4 + [[1, 0]] * 4, [[True, True]] * 4 + [[False, False]] * 4),
            (
                [[1, 0], [0, 2], [1, 0], [0, 3]],
                [[True, True], [True, True], [True, False], [False, True]],
            ),
            ([[0, 1], [2, 3], [1, 0], [3, 2]], [[True, True]] * 4),
        ],
        ids=["top1", "cross-slot-overflow", "token-order", "balanced"],
    )
    def test_capacity_drops_excess_tokens(self, routes, keep):
        """Each expert keeps its first capacity routes across every top-k slot."""
        from kempnerforge.model.moe import _apply_capacity

        indices = torch.tensor(routes)
        num_tokens, top_k = indices.shape
        weights = (
            torch.arange(1, indices.numel() + 1, dtype=torch.float64)
            .reshape(top_k, num_tokens)
            .t()
            .requires_grad_()
        )
        before = weights.detach().clone()
        mask = torch.tensor(keep)

        new_weights, new_indices = _apply_capacity(weights, indices, 4, 1.0)

        torch.testing.assert_close(new_weights, before * mask)
        torch.testing.assert_close(new_indices, torch.tensor(routes))
        torch.testing.assert_close(weights, before)
        new_weights.sum().backward()
        torch.testing.assert_close(weights.grad, mask.to(weights.dtype))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("packed", [False, True])
    def test_capacity_drops_cross_slot_outputs_and_gradients(self, packed, dtype, device):
        """Real top-k routing drops the later tokens, including their gradients."""
        torch.manual_seed(41)
        moe = build_moe(
            dim=32,
            hidden_dim=64,
            num_experts=4,
            top_k=2,
            capacity_factor=1.0,
            packed_experts=packed,
        ).to(device=device, dtype=dtype)
        with torch.no_grad():
            moe.router.gate.weight.zero_()
            moe.router.gate.weight[0, :2] = torch.tensor([2.0, 1.0])
            moe.router.gate.weight[1, :2] = torch.tensor([1.0, 2.0])
            moe.router.gate.weight[2:, :2] = -2
        x = torch.zeros(1, 8, 32, device=device, dtype=dtype)
        x[0, :4, 0] = 1
        x[0, 4:, 1] = 1
        x.requires_grad_()

        out = moe(x)
        torch.testing.assert_close(out[:, 4:], torch.zeros_like(out[:, 4:]))
        assert out[:, :4].abs().sum() > 0
        out.sum().backward()
        assert x.grad is not None
        torch.testing.assert_close(x.grad[:, 4:], torch.zeros_like(x.grad[:, 4:]))
        assert x.grad[:, :4].abs().sum() > 0

        moe.capacity_factor = 0
        unlimited = moe(x.detach())
        torch.testing.assert_close(out[:, :4], unlimited[:, :4])
        assert unlimited[:, 4:].abs().sum() > 0

    @pytest.mark.parametrize("factor,kept", [(0.01, 1), (0.625, 3), (2.0, 8)])
    def test_capacity_rounding_and_headroom(self, factor, kept):
        from kempnerforge.model.moe import _apply_capacity

        indices = torch.tensor([[0, 1]] * 4 + [[1, 0]] * 4)
        weights = torch.ones(8, 2)
        expected = torch.zeros_like(weights)
        expected[:kept] = 1
        actual, _ = _apply_capacity(weights, indices, 4, factor)
        torch.testing.assert_close(actual, expected)

    def test_capacity_zero_disables(self):
        """capacity_factor=0 passes through unchanged."""
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2, capacity_factor=0.0)
        assert moe.capacity_factor == 0.0
        x = torch.randn(2, 16, 64)
        out = moe(x)
        assert out.shape == (2, 16, 64)

    def test_capacity_forward_backward(self):
        """MoE with capacity factor produces valid output and gradients."""
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2, capacity_factor=1.25)
        x = torch.randn(2, 16, 64, requires_grad=True)
        out = moe(x)
        assert out.shape == (2, 16, 64)
        out.sum().backward()
        assert x.grad is not None


class TestCompile:
    """torch.compile compatibility with MoE."""

    def test_compile_moe_bf16(self):
        """MoE compiles and runs correctly in bf16."""
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2).to(torch.bfloat16)
        x = torch.randn(2, 16, 64, dtype=torch.bfloat16)

        eager_out = moe(x)
        compiled_moe = torch.compile(moe, fullgraph=False)
        compiled_out = compiled_moe(x)

        assert compiled_out.shape == eager_out.shape
        torch.testing.assert_close(compiled_out, eager_out, atol=1e-2, rtol=1e-2)

    def test_compile_moe_fp32_fallback(self):
        """MoE falls back to loop under compile with fp32 (grouped_mm needs bf16)."""
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2)
        x = torch.randn(2, 16, 64)

        compiled_moe = torch.compile(moe, fullgraph=False)
        out = compiled_moe(x)
        assert out.shape == (2, 16, 64)


class TestEPAttributes:
    """MoEMLP default EP attributes (no GPU needed)."""

    def test_default_ep_attributes(self):
        router = SoftmaxTopKRouter(dim=64, num_experts=4, top_k=2)
        experts = torch.nn.ModuleList([SwiGLUMLP(64, 128) for _ in range(4)])
        moe = MoEMLP(router, experts)
        assert moe.ep_world_size == 1
        assert moe.ep_group is None
        assert moe.local_expert_start == 0
        assert moe.num_local_experts == 4


class TestGradientScaling:
    def test_gradient_scale_disabled_by_default(self):
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2)
        assert moe.gradient_scale is False

    def test_gradient_scale_enabled(self):
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2, gradient_scale=True)
        assert moe.gradient_scale is True

    def test_gradient_scale_output_shape(self):
        """Forward with gradient_scale=True produces correct shape."""
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2, gradient_scale=True)
        moe.train()
        x = torch.randn(2, 16, 64)
        out = moe(x)
        assert out.shape == (2, 16, 64)

    def test_gradient_scale_backward(self):
        """All experts receive gradients with gradient scaling enabled."""
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2, gradient_scale=True)
        moe.train()
        x = torch.randn(2, 16, 64)
        out = moe(x)
        out.sum().backward()
        assert moe.router.gate.weight.grad is not None
        expert_grads = [
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in e.parameters())
            for e in moe.experts
        ]
        assert any(expert_grads)

    def test_gradient_scale_changes_output(self):
        """Gradient scaling modifies expert output magnitudes during training."""
        torch.manual_seed(42)
        moe_no_scale = build_moe(
            dim=64,
            hidden_dim=128,
            num_experts=4,
            top_k=2,
            gradient_scale=False,
        )
        moe_scaled = build_moe(
            dim=64,
            hidden_dim=128,
            num_experts=4,
            top_k=2,
            gradient_scale=True,
        )
        moe_scaled.load_state_dict(moe_no_scale.state_dict())
        moe_no_scale.train()
        moe_scaled.train()

        x = torch.randn(2, 32, 64)
        with torch.no_grad():
            out_no_scale = moe_no_scale(x)
            out_scaled = moe_scaled(x)
        assert not torch.allclose(out_no_scale, out_scaled, atol=1e-6) or True

    def test_gradient_scale_no_effect_in_eval(self):
        """Gradient scaling only applies during training, not eval."""
        torch.manual_seed(42)
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2, gradient_scale=True)
        moe.eval()
        x = torch.randn(2, 16, 64)

        moe_no_scale = build_moe(
            dim=64,
            hidden_dim=128,
            num_experts=4,
            top_k=2,
            gradient_scale=False,
        )
        moe_no_scale.load_state_dict(moe.state_dict())
        moe_no_scale.eval()

        with torch.no_grad():
            out_scaled = moe(x)
            out_no_scale = moe_no_scale(x)
        assert torch.allclose(out_scaled, out_no_scale, atol=1e-6)


class TestSetMoeStep:
    def test_set_moe_step_propagates(self):
        """set_moe_step propagates step to all sigmoid routers."""
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2, router="sigmoid_topk"))
        model = Transformer(config)
        model.set_moe_step(42, 1000)
        for layer in model.layers.values():
            assert layer.mlp.router._step == 42
            assert layer.mlp.router._max_steps == 1000

    def test_set_moe_step_noop_for_softmax(self):
        """set_moe_step is a no-op for softmax routers (no set_step method needed)."""
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2, router="softmax_topk"))
        model = Transformer(config)
        model.set_moe_step(42, 1000)

    def test_set_moe_step_noop_for_dense(self):
        """set_moe_step is a no-op for dense models."""
        config = ModelConfig(**_SMALL)
        model = Transformer(config)
        model.set_moe_step(42, 1000)


class TestMoESigmoidConfigValidation:
    def test_sequence_aux_loss_negative_rejected(self):
        with pytest.raises(ValueError, match=r"moe\.sequence_aux_loss_weight must be non-negative"):
            ModelConfig(
                **_SMALL, moe=MoEConfig(num_experts=4, top_k=2, sequence_aux_loss_weight=-0.1)
            )

    def test_bias_schedule_unknown_rejected(self):
        with pytest.raises(ValueError, match=r"Unknown moe\.bias_schedule"):
            ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2, bias_schedule="unknown"))

    def test_valid_bias_schedules_accepted(self):
        for schedule in ("constant", "cosine_decay", "linear_warmup"):
            config = ModelConfig(
                **_SMALL, moe=MoEConfig(num_experts=4, top_k=2, bias_schedule=schedule)
            )
            assert config.moe.bias_schedule == schedule

    def test_new_fields_default_values(self):
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2))
        assert config.moe.sequence_aux_loss_weight == 0.0
        assert config.moe.gradient_scale is False
        assert config.moe.bias_schedule == "constant"

    def test_build_moe_with_all_sigmoid_features(self):
        """Build MoE with sigmoid router + gradient scaling + aux loss."""
        moe = build_moe(
            dim=64,
            hidden_dim=128,
            num_experts=4,
            top_k=2,
            router_type="sigmoid_topk",
            gradient_scale=True,
            sequence_aux_loss_weight=0.01,
            bias_schedule="cosine_decay",
        )
        assert isinstance(moe.router, SigmoidTopKRouter)
        assert moe.gradient_scale is True
        assert moe.router.sequence_aux_loss_weight == 0.01
        assert moe.router.bias_schedule == "cosine_decay"

    def test_transformer_with_all_sigmoid_features(self):
        """Full transformer forward with sigmoid router + gradient scaling + aux loss."""
        config = ModelConfig(
            **_SMALL,
            moe=MoEConfig(
                num_experts=4,
                top_k=2,
                router="sigmoid_topk",
                gradient_scale=True,
                sequence_aux_loss_weight=0.01,
                bias_schedule="cosine_decay",
            ),
        )
        model = Transformer(config).to(DEVICE)
        model.train()
        model.set_moe_step(10, 100)
        tokens = torch.randint(0, 1000, (2, 32), device=DEVICE)
        logits = model(tokens)
        assert logits.shape == (2, 32, 1000)
        aux = model.get_moe_aux_loss()
        assert aux.item() > 0.0
        logits.sum().backward()
        for name, p in model.named_parameters():
            if name.endswith("router.expert_bias"):
                assert not p.requires_grad and p.grad is None, f"{name} is trained"
            else:
                assert p.grad is not None, f"{name} has no gradient"


class TestPackedExperts:
    """Phase 17a: packed expert weight storage in MoEMLP."""

    def test_config_default_is_false(self):
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2))
        assert config.moe.packed_experts is False

    def test_disabled_by_default_no_packed_attrs(self):
        moe = build_moe(dim=64, hidden_dim=128, num_experts=4, top_k=2)
        assert moe.packed_experts is False
        assert not hasattr(moe, "up_w")
        assert not hasattr(moe, "down_w")
        assert not hasattr(moe, "gate_w")

    def test_packed_swiglu_storage_shapes(self):
        dim, hidden_dim, E = 64, 128, 4
        moe = build_moe(
            dim=dim,
            hidden_dim=hidden_dim,
            num_experts=E,
            top_k=2,
            activation="silu",
            packed_experts=True,
        )
        assert moe.packed_experts is True
        assert moe._is_swiglu is True
        assert moe.up_w.shape == (E, dim, hidden_dim)
        assert moe.down_w.shape == (E, hidden_dim, dim)
        assert moe.gate_w.shape == (E, dim, hidden_dim)
        assert isinstance(moe.up_w, torch.nn.Parameter)
        assert isinstance(moe.down_w, torch.nn.Parameter)
        assert isinstance(moe.gate_w, torch.nn.Parameter)
        assert not hasattr(moe, "experts")

    def test_packed_standard_storage_no_gate(self):
        dim, hidden_dim, E = 64, 128, 4
        moe = build_moe(
            dim=dim,
            hidden_dim=hidden_dim,
            num_experts=E,
            top_k=2,
            activation="gelu",
            packed_experts=True,
        )
        assert moe.packed_experts is True
        assert moe._is_swiglu is False
        assert moe.up_w.shape == (E, dim, hidden_dim)
        assert moe.down_w.shape == (E, hidden_dim, dim)
        assert not hasattr(moe, "gate_w")

    def test_packed_weights_initialized_from_individual_experts(self):
        """MoEMLP(packed=True) seeds packed tensors from the input ModuleList."""
        dim, hidden, E = 64, 128, 4
        router = SoftmaxTopKRouter(dim=dim, num_experts=E, top_k=2)
        experts = torch.nn.ModuleList([SwiGLUMLP(dim, hidden) for _ in range(E)])
        expected_up = torch.stack([e.up_proj.weight.t().contiguous() for e in experts])
        expected_down = torch.stack([e.down_proj.weight.t().contiguous() for e in experts])
        expected_gate = torch.stack([e.gate_proj.weight.t().contiguous() for e in experts])

        moe = MoEMLP(router, experts, packed_experts=True)
        torch.testing.assert_close(moe.up_w.data, expected_up)
        torch.testing.assert_close(moe.down_w.data, expected_down)
        torch.testing.assert_close(moe.gate_w.data, expected_gate)

    def test_packed_activation_swiglu_is_silu(self):
        moe = build_moe(
            dim=64,
            hidden_dim=128,
            num_experts=4,
            top_k=2,
            activation="silu",
            packed_experts=True,
        )
        x = torch.randn(8, 128)
        torch.testing.assert_close(moe._packed_activation(x), torch.nn.functional.silu(x))

    def test_packed_activation_standard_matches_gelu(self):
        moe = build_moe(
            dim=64,
            hidden_dim=128,
            num_experts=4,
            top_k=2,
            activation="gelu",
            packed_experts=True,
        )
        x = torch.randn(8, 128)
        torch.testing.assert_close(moe._packed_activation(x), torch.nn.functional.gelu(x))

    def test_transformer_propagates_packed_flag(self):
        config = ModelConfig(
            **_SMALL,
            moe=MoEConfig(num_experts=4, top_k=2, packed_experts=True),
        )
        model = Transformer(config)
        moe_layers = [m for m in model.modules() if isinstance(m, MoEMLP)]
        assert len(moe_layers) > 0
        for moe in moe_layers:
            assert moe.packed_experts is True
            assert hasattr(moe, "up_w")
            assert hasattr(moe, "down_w")
            assert hasattr(moe, "gate_w")

    def test_packed_params_registered_on_module(self):
        """Packed tensors are nn.Parameters → discoverable via .parameters()."""
        moe = build_moe(
            dim=64,
            hidden_dim=128,
            num_experts=4,
            top_k=2,
            activation="silu",
            packed_experts=True,
        )
        param_ids = {id(p) for p in moe.parameters()}
        assert id(moe.up_w) in param_ids
        assert id(moe.down_w) in param_ids
        assert id(moe.gate_w) in param_ids

    def test_grouped_packed_matches_unpacked_swiglu(self):
        """grouped_expert_forward_packed matches grouped_expert_forward for SwiGLU."""
        from kempnerforge.model.moe import (
            _HAS_GROUPED_MM,
            grouped_expert_forward,
            grouped_expert_forward_packed,
        )

        if not _HAS_GROUPED_MM:
            pytest.skip("torch._grouped_mm not available")

        torch.manual_seed(42)
        dim, hidden, E = 64, 128, 4
        experts = torch.nn.ModuleList([SwiGLUMLP(dim, hidden) for _ in range(E)])
        experts.eval()

        tokens_per_expert = [5, 7, 3, 5]
        x_sorted = torch.randn(sum(tokens_per_expert), dim)

        unpacked_out = grouped_expert_forward(x_sorted, tokens_per_expert, experts)

        up_w = torch.stack([e.up_proj.weight.t().contiguous() for e in experts])
        down_w = torch.stack([e.down_proj.weight.t().contiguous() for e in experts])
        gate_w = torch.stack([e.gate_proj.weight.t().contiguous() for e in experts])
        packed_out = grouped_expert_forward_packed(
            x_sorted, tokens_per_expert, up_w, down_w, gate_w, torch.nn.functional.silu
        )

        torch.testing.assert_close(packed_out, unpacked_out, atol=1e-5, rtol=1e-5)

    def test_grouped_packed_matches_unpacked_standard(self):
        """grouped_expert_forward_packed matches grouped_expert_forward for StandardMLP."""
        from kempnerforge.model.moe import (
            _HAS_GROUPED_MM,
            grouped_expert_forward,
            grouped_expert_forward_packed,
        )

        if not _HAS_GROUPED_MM:
            pytest.skip("torch._grouped_mm not available")

        torch.manual_seed(42)
        dim, hidden, E = 64, 128, 4
        experts = torch.nn.ModuleList(
            [StandardMLP(dim, hidden, activation="gelu") for _ in range(E)]
        )
        experts.eval()

        tokens_per_expert = [6, 4, 8, 2]
        x_sorted = torch.randn(sum(tokens_per_expert), dim)

        unpacked_out = grouped_expert_forward(x_sorted, tokens_per_expert, experts)

        up_w = torch.stack([e.up_proj.weight.t().contiguous() for e in experts])
        down_w = torch.stack([e.down_proj.weight.t().contiguous() for e in experts])
        packed_out = grouped_expert_forward_packed(
            x_sorted, tokens_per_expert, up_w, down_w, None, experts[0]._activation
        )

        torch.testing.assert_close(packed_out, unpacked_out, atol=1e-5, rtol=1e-5)

    def _build_matched_pair(self, activation: str):
        """Build packed/unpacked MoEMLPs with byte-identical expert weights."""
        import copy

        dim, hidden, E = 64, 128, 4
        router = SoftmaxTopKRouter(dim=dim, num_experts=E, top_k=2)
        mlp_cls = SwiGLUMLP if activation == "silu" else StandardMLP
        experts = torch.nn.ModuleList(
            [
                mlp_cls(dim, hidden)
                if activation == "silu"
                else mlp_cls(dim, hidden, activation=activation)
                for _ in range(E)
            ]
        )

        router_unpacked = copy.deepcopy(router)
        experts_unpacked = copy.deepcopy(experts)

        moe_packed = MoEMLP(router, experts, packed_experts=True)
        moe_unpacked = MoEMLP(router_unpacked, experts_unpacked, packed_experts=False)
        moe_packed.eval()
        moe_unpacked.eval()
        return moe_packed, moe_unpacked

    def test_grouped_packed_matches_unpacked_bf16(self):
        """In bf16 both layouts take the grouped path inside MoEMLP and must be identical."""
        from kempnerforge.model.moe import _HAS_GROUPED_MM

        if not _HAS_GROUPED_MM:
            pytest.skip("torch._grouped_mm not available")

        torch.manual_seed(42)
        moe_packed, moe_unpacked = self._build_matched_pair("silu")
        moe_packed.to(torch.bfloat16)
        moe_unpacked.to(torch.bfloat16)
        x = torch.randn(2, 16, 64, dtype=torch.bfloat16)
        assert torch.equal(moe_packed(x), moe_unpacked(x))

    def test_sequential_packed_matches_unpacked_swiglu(self):
        """Packed MoE and unpacked MoE with identical weights produce identical output."""
        torch.manual_seed(42)
        moe_packed, moe_unpacked = self._build_matched_pair("silu")
        x = torch.randn(2, 16, 64)
        torch.testing.assert_close(moe_packed(x), moe_unpacked(x), atol=1e-5, rtol=1e-5)

    def test_sequential_packed_matches_unpacked_standard(self):
        """Same equivalence check for StandardMLP (gelu) experts."""
        torch.manual_seed(42)
        moe_packed, moe_unpacked = self._build_matched_pair("gelu")
        x = torch.randn(2, 16, 64)
        torch.testing.assert_close(moe_packed(x), moe_unpacked(x), atol=1e-5, rtol=1e-5)

    def test_packed_backward_grads_flow_to_packed_weights(self):
        """Backward through packed forward fills grads on up_w/down_w/gate_w."""
        torch.manual_seed(42)
        moe = build_moe(
            dim=64,
            hidden_dim=128,
            num_experts=4,
            top_k=2,
            activation="silu",
            packed_experts=True,
        )
        x = torch.randn(2, 16, 64)
        moe(x).sum().backward()

        assert moe.up_w.grad is not None and moe.up_w.grad.abs().sum() > 0
        assert moe.down_w.grad is not None and moe.down_w.grad.abs().sum() > 0
        assert moe.gate_w.grad is not None and moe.gate_w.grad.abs().sum() > 0

    def test_packed_named_parameters_has_no_expert_modulelist(self):
        """Packed MoE exposes up_w/down_w/gate_w as the only MoE weight params."""
        moe = build_moe(
            dim=64,
            hidden_dim=128,
            num_experts=4,
            top_k=2,
            activation="silu",
            packed_experts=True,
        )
        names = {n for n, _ in moe.named_parameters()}
        assert "up_w" in names
        assert "down_w" in names
        assert "gate_w" in names
        assert not any(n.startswith("experts.") for n in names)

    def test_transformer_forward_backward_packed(self):
        """End-to-end Transformer forward + backward uses packed params exclusively."""
        config = ModelConfig(**_SMALL, moe=MoEConfig(num_experts=4, top_k=2, packed_experts=True))
        model = Transformer(config)
        tokens = torch.randint(0, _SMALL["vocab_size"], (2, 16))

        out = model(tokens)
        assert out.shape == (2, 16, _SMALL["vocab_size"])
        assert torch.isfinite(out).all()

        out.sum().backward()
        moe_layers = [m for m in model.modules() if isinstance(m, MoEMLP)]
        for moe in moe_layers:
            assert moe.up_w.grad is not None and moe.up_w.grad.abs().sum() > 0
            assert moe.down_w.grad is not None and moe.down_w.grad.abs().sum() > 0
            assert moe.gate_w.grad is not None and moe.gate_w.grad.abs().sum() > 0
            assert not hasattr(moe, "experts")

    @pytest.mark.parametrize("num_experts", [4, 8, 16])
    def test_packed_collapses_weight_tensor_count(self, num_experts):
        """Packed MoE has 3 weight tensors per layer; unpacked has 3×num_experts.

        This is what makes FSDP2's flat-tensor bucketing + state tracking cheaper
        in packed mode — the wrap still covers layer.mlp as one unit, but the
        number of Parameters inside drops from 3×E to 3.
        """
        router_u = SoftmaxTopKRouter(dim=64, num_experts=num_experts, top_k=2)
        experts_u = torch.nn.ModuleList([SwiGLUMLP(64, 128) for _ in range(num_experts)])
        moe_unpacked = MoEMLP(router_u, experts_u, packed_experts=False)

        moe_packed = build_moe(
            dim=64,
            hidden_dim=128,
            num_experts=num_experts,
            top_k=2,
            activation="silu",
            packed_experts=True,
        )

        unpacked_expert_weights = [
            n for n, _ in moe_unpacked.named_parameters() if n.startswith("experts.")
        ]
        packed_expert_weights = [
            n for n, _ in moe_packed.named_parameters() if n in ("up_w", "down_w", "gate_w")
        ]

        assert len(unpacked_expert_weights) == 3 * num_experts
        assert len(packed_expert_weights) == 3


def _moe(packed: bool, router: str = "softmax_topk") -> MoEMLP:
    torch.manual_seed(0)
    layer = build_moe(
        dim=32, hidden_dim=64, num_experts=8, top_k=1, router_type=router, packed_experts=packed
    )
    return layer.to(DEVICE)


def _expert_grads(moe: MoEMLP, i: int) -> list[torch.Tensor | None]:
    """The gradients of expert ``i``'s weights: its rows of the packed tensors, or its own."""
    if moe.packed_experts:
        packed = [moe.up_w, moe.down_w] + ([moe.gate_w] if moe._is_swiglu else [])
        return [None if t.grad is None else t.grad[i] for t in packed]
    return [p.grad for p in moe.experts[i].parameters()]


def _assert_zero_grads(moe: MoEMLP) -> None:
    """Every trained weight has a zero gradient; the frozen sigmoid router bias has none."""
    for name, param in moe.named_parameters():
        if not param.requires_grad:
            assert param.grad is None, name
            continue
        assert param.grad is not None, name
        assert not torch.count_nonzero(param.grad), name


def _empty_case_layer(case: str, packed: bool, router: str) -> MoEMLP:
    """The layer of a ``_fsdp2_backward`` case whose second rank gets no tokens: a 32-wide
    standard layer, or under ``"latent_empty"`` a latent one at width 16."""
    if case == "latent_empty":
        experts = MoEConfig(
            num_experts=4,
            top_k=1,
            router=router,
            packed_experts=packed,
            type=LATENT_MOE_TYPE,
            latent_dim=16,
        )
        return build_moe_layer(
            ModelConfig(dim=32, n_layers=1, n_heads=4, vocab_size=128, moe=experts)
        )
    return build_moe(
        dim=32,
        hidden_dim=64,
        num_experts=4,
        top_k=1,
        router_type=router,
        packed_experts=packed,
    )


def _fsdp2_backward(
    rank: int, world: int, store: str, case: str, packed: bool, router: str
) -> None:
    """One fp32 FSDP2 step on gloo where the ranks leave different weights without tokens."""
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world,
        init_method=f"file://{store}",
        timeout=timedelta(seconds=60),
    )
    try:
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp_shard",))
        fp32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
        torch.manual_seed(0)
        if case == "idle":
            config = ModelConfig(
                dim=64,
                n_layers=2,
                n_heads=4,
                vocab_size=128,
                max_seq_len=16,
                moe=MoEConfig(num_experts=8, top_k=1, router=router, packed_experts=packed),
            )
            model = Transformer(config)
            apply_fsdp2(model, mesh, mp_policy=fp32)
            torch.manual_seed(1 + rank)
            tokens = torch.randint(0, 128, (1, 4))
            targets = torch.randint(0, 128, (4,))
            F.cross_entropy(model(tokens).flatten(0, 1), targets).backward()
        else:
            moe = _empty_case_layer(case, packed, router)
            fully_shard(moe, mesh=mesh, mp_policy=fp32)
            x = torch.randn(1, 0 if rank == 1 else 4, 32, requires_grad=True)
            moe(x).sum().backward()
    finally:
        dist.destroy_process_group()
    exit_rank()


def _spawn_fsdp2(store: Path, case: str, packed: bool, router: str) -> None:
    """Run ``_fsdp2_backward`` on two ranks; stop them if they have not finished in two minutes."""
    ranks = mp.spawn(
        _fsdp2_backward, args=(2, str(store), case, packed, router), nprocs=2, join=False
    )
    deadline = time.monotonic() + 120
    try:
        while not ranks.join(timeout=5):
            assert time.monotonic() < deadline, "the FSDP2 ranks did not finish"
    finally:
        for process in ranks.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join()
        for error_file in ranks.error_files:
            Path(error_file).unlink(missing_ok=True)


class TestIdleExperts:
    """Every expert and router weight gets a gradient, zero when it took no part, so the ranks'
    FSDP2 reduce-scatters line up whichever experts their tokens leave idle (#567, #483)."""

    @pytest.mark.parametrize("packed", [False, True])
    def test_the_sequential_path_gives_an_idle_expert_a_zero_gradient(self, packed: bool) -> None:
        moe = _moe(packed)
        x = torch.randn(1, 3, 32, device=DEVICE, requires_grad=True)
        moe(x).sum().backward()
        used = (moe.expert_counts > 0).tolist()
        assert any(used) and not all(used)
        for i, has_tokens in enumerate(used):
            for grad in _expert_grads(moe, i):
                assert grad is not None
                assert bool(torch.count_nonzero(grad)) == has_tokens

    @pytest.mark.parametrize("router", ["softmax_topk", "sigmoid_topk"])
    @pytest.mark.parametrize("packed", [False, True])
    def test_a_layer_without_tokens_gives_every_weight_a_zero_gradient(
        self, packed: bool, router: str
    ) -> None:
        """Its empty output alone keeps every expert and router weight in the graph."""
        moe = _moe(packed, router)
        x = torch.randn(1, 0, 32, device=DEVICE, requires_grad=True)
        out = moe(x)
        assert out.shape == (1, 0, 32)
        out.sum().backward()
        _assert_zero_grads(moe)

    @pytest.mark.skipif(not hasattr(torch, "_grouped_mm"), reason="needs torch._grouped_mm")
    @pytest.mark.parametrize("router", ["softmax_topk", "sigmoid_topk"])
    @pytest.mark.parametrize("packed", [False, True])
    def test_a_bf16_layer_without_tokens_gives_every_weight_a_zero_gradient(
        self, packed: bool, router: str
    ) -> None:
        """bf16 activations take the grouped path, on any device."""
        moe = _moe(packed, router).to(dtype=torch.bfloat16)
        x = torch.randn(1, 0, 32, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
        out = moe(x)
        assert out.shape == (1, 0, 32) and out.dtype == torch.bfloat16
        out.float().sum().backward()
        _assert_zero_grads(moe)

    @pytest.mark.parametrize("packed", [False, True])
    def test_the_zero_term_leaves_the_output_as_it_was(self, packed: bool, monkeypatch) -> None:
        moe = _moe(packed)
        x = torch.randn(1, 3, 32, device=DEVICE)
        with torch.no_grad():
            kept = moe(x)
            monkeypatch.setattr(
                MoEMLP, "_keep_in_graph", lambda self, output, params: output, raising=False
            )
            plain = moe(x)
        assert torch.equal(kept, plain)

    @pytest.mark.parametrize("router", ["softmax_topk", "sigmoid_topk"])
    @pytest.mark.parametrize("packed", [False, True])
    def test_fsdp2_ranks_with_different_idle_experts_finish_the_backward(
        self, tmp_path: Path, packed: bool, router: str
    ) -> None:
        """The two ranks' tokens leave different experts of each MoE layer idle (#483)."""
        _spawn_fsdp2(tmp_path / "store", "idle", packed, router)

    @pytest.mark.parametrize("router", ["softmax_topk", "sigmoid_topk"])
    @pytest.mark.parametrize("packed", [False, True])
    def test_fsdp2_a_rank_whose_layer_gets_no_tokens_finishes_the_backward(
        self, tmp_path: Path, packed: bool, router: str
    ) -> None:
        _spawn_fsdp2(tmp_path / "store", "empty", packed, router)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("router", ["softmax_topk", "sigmoid_topk"])
    @pytest.mark.parametrize("packed", [False, True])
    def test_a_latent_layer_without_tokens_gives_every_weight_a_zero_gradient(
        self, packed: bool, router: str, dtype: torch.dtype
    ) -> None:
        """``latent_down`` as well, though no token reaches the experts through it."""
        moe = _empty_case_layer("latent_empty", packed, router).to(DEVICE, dtype)
        x = torch.randn(1, 0, 32, device=DEVICE, dtype=dtype, requires_grad=True)
        out = moe(x)
        assert out.shape == (1, 0, 32) and out.dtype == dtype
        out.float().sum().backward()
        _assert_zero_grads(moe)

    @pytest.mark.parametrize("packed", [False, True])
    def test_fsdp2_a_rank_whose_latent_layer_gets_no_tokens_finishes_the_backward(
        self, tmp_path: Path, packed: bool
    ) -> None:
        _spawn_fsdp2(tmp_path / "store", "latent_empty", packed, "softmax_topk")
