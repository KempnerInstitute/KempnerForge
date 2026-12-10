"""Unit tests for optimizers."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch.overrides import TorchFunctionMode

from kempnerforge.config.schema import ModelConfig, MoEConfig, OptimizerConfig
from kempnerforge.distributed.parallel import apply_ac
from kempnerforge.model.mlp import build_mlp
from kempnerforge.model.moe import MoEMLP, build_moe
from kempnerforge.model.moma import ExpertChoiceMoE, ExpertChoiceSigmoidRouter
from kempnerforge.model.router import SigmoidTopKRouter, SoftmaxTopKRouter
from kempnerforge.model.transformer import Transformer
from kempnerforge.training.optimizer import (
    Muon,
    _muon_update_scale,
    _newton_schulz,
    build_optimizer,
)


def _split(optimizer: Muon) -> tuple[set[torch.Tensor], set[torch.Tensor]]:
    """The parameters Muon orthogonalizes and the ones its inner AdamW updates."""
    muon = {p for group in optimizer.param_groups for p in group["params"]}
    adam = {
        p
        for inner in optimizer.inner_optimizers
        for group in inner.param_groups
        for p in group["params"]
    }
    return muon, adam


class _OutputShapes(TorchFunctionMode):
    """Records the shape of every tensor a torch function returns."""

    def __init__(self) -> None:
        super().__init__()
        self.shapes: set[tuple[int, ...]] = set()

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor):
            self.shapes.add(tuple(out.shape))
        return out


def _spectrum_matrix(rows: int, cols: int, decades: int | None) -> torch.Tensor:
    """A Gaussian matrix, or one whose singular values fall geometrically over ``decades``."""
    generator = torch.Generator().manual_seed(0)
    if decades is None:
        return torch.randn(rows, cols, generator=generator)
    rank = min(rows, cols)
    left, _ = torch.linalg.qr(torch.randn(rows, rank, generator=generator))
    right, _ = torch.linalg.qr(torch.randn(cols, rank, generator=generator))
    return (left * torch.logspace(0, -decades, rank)) @ right.T


class _CustomMoEModel(nn.Module):
    """A model of its own classes: an MoE block around an in-tree router, and a plain
    ``nn.Linear`` head marked exempt."""

    def __init__(self, router: nn.Module) -> None:
        super().__init__()
        self.router = router
        self.experts = nn.ModuleList(nn.Linear(16, 16, bias=False) for _ in range(4))
        self.head = nn.Linear(16, 32, bias=False)
        self.head.muon_exempt = "always"


def _first_update(*grads: torch.Tensor) -> torch.Tensor:
    """Muon's first update of zero weights with these gradients, the weights stacked by rows."""
    weights = [nn.Parameter(torch.zeros_like(grad)) for grad in grads]
    for weight, grad in zip(weights, grads, strict=True):
        weight.grad = grad.clone()
    Muon([{"params": weights}], [{"params": []}], lr=1.0).step()
    return -torch.cat([weight.data for weight in weights])


class TestNewtonSchulz:
    def test_produces_orthogonal_matrix(self):
        """Newton-Schulz output should be approximately orthogonal."""
        torch.manual_seed(42)
        G = torch.randn(64, 64)
        U = _newton_schulz(G, steps=5)

        product = U @ U.T
        diag = torch.diag(product)
        off_diag = product - torch.diag(diag)

        assert off_diag.abs().max() < 0.15

    def test_rectangular_matrix(self):
        """Newton-Schulz should work with non-square matrices."""
        torch.manual_seed(0)
        G = torch.randn(32, 128)
        U = _newton_schulz(G, steps=5)
        assert U.shape == (32, 128)
        assert torch.isfinite(U).all()

    def test_deterministic(self):
        G = torch.randn(16, 16)
        U1 = _newton_schulz(G, steps=5)
        U2 = _newton_schulz(G, steps=5)
        torch.testing.assert_close(U1, U2)

    def test_tall_matrix_matches_iterating_on_it(self):
        """A tall matrix gets what iterating on it untransposed gives."""
        torch.manual_seed(0)
        G = torch.randn(48, 16, dtype=torch.float64)
        X = G / (G.norm() + 1e-7)
        for _ in range(5):
            A = X @ X.T
            X = 3.4445 * X + (-4.7750 * A + 2.0315 * A @ A) @ X
        torch.testing.assert_close(_newton_schulz(G, steps=5), X)

    def test_tall_matrix_forms_nothing_rows_by_rows(self):
        """A tall matrix iterates on its transpose, so its Gram matrix is cols x cols."""
        with _OutputShapes() as recorded:
            U = _newton_schulz(torch.randn(64, 8), steps=5)
        assert U.shape == (64, 8)
        assert (8, 8) in recorded.shapes
        assert (64, 64) not in recorded.shapes


class TestMuon:
    @pytest.mark.parametrize(
        ("adjust_lr", "tall", "wide"),
        [("original", 2.0, 1.0), ("match_rms_adamw", 0.8, 0.8), ("spectral_unclamped", 2.0, 0.5)],
    )
    def test_update_scale_modes(self, adjust_lr, tall, wide):
        """Each adjust_lr mode's factor for a tall 16x4 and a wide 4x16 matrix."""
        assert _muon_update_scale(adjust_lr, 16, 4) == pytest.approx(tall)
        assert _muon_update_scale(adjust_lr, 4, 16) == pytest.approx(wide)

    @pytest.mark.parametrize(("rows", "cols"), [(16, 4), (4, 16)])
    @pytest.mark.parametrize("adjust_lr", ["original", "match_rms_adamw", "spectral_unclamped"])
    def test_adjust_lr_scales_the_step(self, adjust_lr, rows, cols):
        """One step moves a tall or a wide weight by lr times the mode's scale times NS(grad)."""
        torch.manual_seed(0)
        weight = nn.Parameter(torch.zeros(rows, cols))
        weight.grad = torch.randn(rows, cols)
        optimizer = Muon([{"params": [weight]}], [{"params": []}], lr=0.1, adjust_lr=adjust_lr)
        optimizer.step()
        expected = -0.1 * _muon_update_scale(adjust_lr, rows, cols) * _newton_schulz(weight.grad)
        torch.testing.assert_close(weight.data, expected)

    def test_steps_a_4d_weight_whose_matrix_is_tall(self):
        """A 4-D weight flattening to a tall matrix steps by NS of that matrix, in its own shape."""
        torch.manual_seed(0)
        weight = nn.Parameter(torch.zeros(64, 3, 2, 2))
        weight.grad = torch.randn(64, 3, 2, 2)
        Muon([{"params": [weight]}], [{"params": []}], lr=0.1).step()
        matrix = weight.grad.view(64, 12)
        expected = -0.1 * _muon_update_scale("original", 64, 12) * _newton_schulz(matrix)
        torch.testing.assert_close(weight.data.view(64, 12), expected)

    @pytest.mark.parametrize("shape", [(0, 8), (0, 2, 4)])
    @pytest.mark.parametrize("orthogonalize", ["local", "exact"])
    def test_steps_a_shard_with_no_rows(self, orthogonalize, shape):
        """A rank holds no rows of a weight with fewer rows than FSDP2 shards. It steps that
        weight and the rest of its group, the rest as it would without that weight."""
        torch.manual_seed(0)
        empty = nn.Parameter(torch.zeros(shape))
        weight = nn.Parameter(torch.zeros(4, 8))
        empty.grad = torch.zeros(shape)
        weight.grad = torch.randn(4, 8)
        optimizer = Muon(
            [{"params": [empty, weight]}], [{"params": []}], lr=0.1, orthogonalize=orthogonalize
        )
        optimizer.step()
        assert empty.shape == shape
        expected = -0.1 * _muon_update_scale("original", 4, 8) * _newton_schulz(weight.grad)
        torch.testing.assert_close(weight.data, expected)

    @pytest.mark.parametrize("shape", [(3, 4, 16), (3, 16, 4)])
    @pytest.mark.parametrize("adjust_lr", ["original", "match_rms_adamw", "spectral_unclamped"])
    def test_batched_group_steps_each_matrix_as_its_linear_weight(self, adjust_lr, shape):
        """Each (in, out) matrix of a batched weight steps by NS of its own update, scaled as
        the out x in Linear weight it stands for."""
        torch.manual_seed(0)
        weight = nn.Parameter(torch.zeros(shape))
        weight.grad = torch.randn(shape)
        groups = [{"params": [weight], "batched": True}]
        Muon(groups, [{"params": []}], lr=0.1, adjust_lr=adjust_lr).step()
        _, n_in, n_out = shape
        for matrix, grad in zip(weight.data, weight.grad, strict=True):
            expected = -0.1 * _muon_update_scale(adjust_lr, n_out, n_in) * _newton_schulz(grad)
            torch.testing.assert_close(matrix, expected)

    @pytest.mark.parametrize("orthogonalize", ["local", "exact"])
    def test_batched_group_steps_a_shard_with_no_matrices(self, orthogonalize):
        """A rank holds no experts of a packed weight with fewer experts than FSDP2 shards. It
        steps that weight and the rest of its group, the rest as it would without that weight."""
        torch.manual_seed(0)
        empty = nn.Parameter(torch.zeros(0, 4, 8))
        weight = nn.Parameter(torch.zeros(2, 4, 8))
        empty.grad = torch.zeros(0, 4, 8)
        weight.grad = torch.randn(2, 4, 8)
        groups = [{"params": [empty, weight], "batched": True}]
        Muon(groups, [{"params": []}], lr=0.1, orthogonalize=orthogonalize).step()
        assert empty.shape == (0, 4, 8)
        for matrix, grad in zip(weight.data, weight.grad, strict=True):
            expected = -0.1 * _muon_update_scale("original", 8, 4) * _newton_schulz(grad)
            torch.testing.assert_close(matrix, expected)

    def test_batched_group_refuses_a_weight_that_is_not_3d(self):
        groups = [{"params": [nn.Parameter(torch.zeros(4, 4))], "batched": True}]
        with pytest.raises(ValueError, match=r"3-D stacks of matrices, not weights of shapes"):
            Muon(groups, [{"params": []}])

    def test_nesterov_orthogonalizes_the_lookahead(self):
        """With nesterov, Newton-Schulz sees grad + momentum * buffer."""
        torch.manual_seed(0)
        grads = [torch.randn(8, 8), torch.randn(8, 8)]
        weight = nn.Parameter(torch.zeros(8, 8))
        optimizer = Muon([{"params": [weight]}], [{"params": []}], lr=0.1, nesterov=True)
        expected = torch.zeros(8, 8)
        buf = torch.zeros(8, 8)
        for grad in grads:
            weight.grad = grad.clone()
            optimizer.step()
            buf = 0.95 * buf + grad
            expected -= 0.1 * _newton_schulz(grad + 0.95 * buf)
        torch.testing.assert_close(weight.data, expected)

    def test_nesterov_off_matches_the_plain_buffer(self):
        """Without nesterov, Newton-Schulz sees the momentum buffer."""
        torch.manual_seed(0)
        grads = [torch.randn(8, 8), torch.randn(8, 8)]
        weight = nn.Parameter(torch.zeros(8, 8))
        optimizer = Muon([{"params": [weight]}], [{"params": []}], lr=0.1)
        expected = torch.zeros(8, 8)
        buf = torch.zeros(8, 8)
        for grad in grads:
            weight.grad = grad.clone()
            optimizer.step()
            buf = 0.95 * buf + grad
            expected -= 0.1 * _newton_schulz(buf)
        torch.testing.assert_close(weight.data, expected)

    @pytest.mark.parametrize("adjust_lr", ["original", "match_rms_adamw"])
    def test_tracks_torch_muon(self, adjust_lr):
        """With nesterov, three steps land close to torch.optim.Muon's (which runs NS in bf16)."""
        if not hasattr(torch.optim, "Muon"):
            pytest.skip("torch.optim.Muon needs torch >= 2.9")
        torch.manual_seed(0)
        init = torch.randn(16, 8)
        grads = [torch.randn(16, 8) for _ in range(3)]
        ours = nn.Parameter(init.clone())
        theirs = nn.Parameter(init.clone())
        kf = Muon(
            [{"params": [ours]}], [{"params": []}], lr=0.02, nesterov=True, adjust_lr=adjust_lr
        )
        ref = torch.optim.Muon(
            [theirs],
            lr=0.02,
            weight_decay=0.0,
            nesterov=True,
            adjust_lr_fn=None if adjust_lr == "original" else adjust_lr,
        )
        for grad in grads:
            ours.grad, theirs.grad = grad.clone(), grad.clone()
            kf.step()
            ref.step()
        error = (ours.data - theirs.data).norm() / (theirs.data - init).norm()
        assert error < 0.05

    def test_rejects_unknown_adjust_lr(self):
        with pytest.raises(ValueError, match="adjust_lr must be one of"):
            Muon([{"params": [nn.Parameter(torch.zeros(2, 2))]}], [{"params": []}], adjust_lr="x")

    def test_build_optimizer_passes_nesterov_and_adjust_lr(self):
        config = OptimizerConfig(name="muon", muon_nesterov=True, muon_adjust_lr="match_rms_adamw")
        optimizer = build_optimizer(nn.Linear(8, 8), config)
        assert optimizer.param_groups[0]["nesterov"] is True
        assert optimizer.param_groups[0]["adjust_lr"] == "match_rms_adamw"

    def _make_model(self):
        return nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def test_decreases_loss(self):
        """Muon should decrease loss on a simple problem."""
        torch.manual_seed(42)
        model = self._make_model()
        x = torch.randn(16, 32)
        y = torch.randint(0, 10, (16,))

        config = OptimizerConfig(name="muon", lr=0.01, weight_decay=0.0)
        optimizer = build_optimizer(model, config)

        initial_loss = nn.functional.cross_entropy(model(x), y).item()

        for _ in range(20):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()

        final_loss = nn.functional.cross_entropy(model(x), y).item()
        assert final_loss < initial_loss

    def test_1d_params_use_adam(self):
        """Biases and norm params (1D) should be handled by internal AdamW."""
        model = self._make_model()
        config = OptimizerConfig(name="muon", lr=0.01)
        optimizer = build_optimizer(model, config)

        assert isinstance(optimizer, Muon)
        assert optimizer._adam is not None

        muon, adam = _split(optimizer)
        assert muon == {model[0].weight, model[2].weight}
        assert adam == {model[0].bias, model[2].bias}

    def test_produces_finite_updates(self):
        """All parameters should remain finite after Muon steps."""
        torch.manual_seed(0)
        model = self._make_model()
        config = OptimizerConfig(name="muon", lr=0.01)
        optimizer = build_optimizer(model, config)

        x = torch.randn(8, 32)
        for _ in range(5):
            optimizer.zero_grad()
            loss = model(x).sum()
            loss.backward()
            optimizer.step()

        for p in model.parameters():
            assert torch.isfinite(p).all()

    def test_weight_decay(self):
        """Muon with weight decay should shrink parameters."""
        torch.manual_seed(42)
        model = nn.Linear(32, 32)
        weight_before = model.weight.data.norm().item()

        config = OptimizerConfig(name="muon", lr=0.01, weight_decay=0.5)
        optimizer = build_optimizer(model, config)

        x = torch.randn(4, 32)
        for _ in range(10):
            optimizer.zero_grad()
            loss = model(x).sum()
            loss.backward()
            optimizer.step()

        weight_after = model.weight.data.norm().item()
        assert weight_after < weight_before

    @pytest.mark.parametrize("weight_decay", [0.0, 0.1])
    def test_fallback_group_without_a_decay_takes_muons(self, weight_decay):
        """A fallback group that sets no ``weight_decay`` decays at Muon's ``weight_decay``,
        not at AdamW's default, and a group that sets one keeps its own."""
        matrix = nn.Parameter(torch.ones(4, 4))
        bare = nn.Parameter(torch.ones(4))
        own = nn.Parameter(torch.ones(4))
        optimizer = Muon(
            [{"params": [matrix]}],
            [{"params": [bare]}, {"params": [own], "weight_decay": 0.3}],
            lr=0.1,
            weight_decay=weight_decay,
        )
        for param in (matrix, bare, own):
            param.grad = torch.zeros_like(param)
        optimizer.step()
        torch.testing.assert_close(bare.detach(), torch.full((4,), 1 - 0.1 * weight_decay))
        torch.testing.assert_close(own.detach(), torch.full((4,), 1 - 0.1 * 0.3))
        assert optimizer._adam is not None
        assert [g["weight_decay"] for g in optimizer._adam.param_groups] == [weight_decay, 0.3]

    @pytest.mark.parametrize("lr_multipliers", [{}, {"embedding": 0.5}])
    @pytest.mark.parametrize("scope", ["exclude_norms_and_biases", "all"])
    def test_build_optimizer_fallback_decays_at_each_groups_own_rate(self, scope, lr_multipliers):
        """``build_optimizer`` sets ``weight_decay`` on every group it gives Muon, so the AdamW
        fallback decays each parameter at the builder's rate for it: ``optimizer.weight_decay``
        where the scope decays and none elsewhere, never a default of Muon's or AdamW's."""
        model = nn.ModuleDict(
            {"embedding": nn.Embedding(16, 8), "linear": nn.Linear(8, 8), "norm": nn.LayerNorm(8)}
        )
        config = OptimizerConfig(
            name="muon",
            lr=0.1,
            weight_decay=0.5,
            weight_decay_scope=scope,
            lr_multipliers=lr_multipliers,
        )
        optimizer = build_optimizer(model, config, module_patterns={"embedding": ["embedding.*"]})
        names = {param: name for name, param in model.named_parameters()}
        decayed = set(names.values()) if scope == "all" else {"embedding.weight"}
        before = {param: param.detach().clone() for param in model.parameters()}
        for param in model.parameters():
            param.grad = torch.zeros_like(param)
        optimizer.step()
        assert optimizer._adam is not None
        fallback = [(g, p) for g in optimizer._adam.param_groups for p in g["params"]]
        assert {names[p] for _, p in fallback} == set(names.values()) - {"linear.weight"}
        for group, param in fallback:
            rate = 0.5 if names[param] in decayed else 0.0
            assert group["weight_decay"] == rate
            torch.testing.assert_close(param.detach(), before[param] * (1 - group["lr"] * rate))

    @pytest.mark.parametrize("cuda", [True, False])
    @pytest.mark.parametrize("fused", [True, False])
    def test_build_optimizer_fallback_follows_fused_as_adamw_does(self, monkeypatch, fused, cuda):
        """``optimizer.fused`` reaches the AdamW fallback as it reaches the ``adamw`` optimizer:
        the fallback runs the fused kernel only with ``fused`` set and CUDA available, and it
        steps its parameters exactly as ``adamw`` does."""
        torch.manual_seed(0)
        muon_model, adamw_model = nn.Linear(8, 8), nn.Linear(8, 8)
        adamw_model.load_state_dict(muon_model.state_dict())
        with monkeypatch.context() as patch:
            patch.setattr("kempnerforge.training.optimizer.torch.cuda.is_available", lambda: cuda)
            muon = build_optimizer(muon_model, OptimizerConfig(name="muon", fused=fused))
            adamw = build_optimizer(adamw_model, OptimizerConfig(name="adamw", fused=fused))
        fallback = [group for inner in muon.inner_optimizers for group in inner.param_groups]
        assert [group["fused"] for group in adamw.param_groups] == [fused and cuda] * 2
        assert [group["fused"] for group in fallback] == [fused and cuda]
        bias_grad = torch.randn(8)
        for model in (muon_model, adamw_model):
            model.weight.grad = torch.zeros_like(model.weight)
            model.bias.grad = bias_grad.clone()
        muon.step()
        adamw.step()
        assert torch.equal(muon_model.bias, adamw_model.bias)

    @pytest.mark.parametrize("cuda", [True, False])
    def test_fallback_is_fused_where_cuda_is_available_unless_adam_fused_says(
        self, monkeypatch, cuda
    ):
        """A Muon built without ``adam_fused`` fuses its AdamW fallback exactly when CUDA is
        available, and ``adam_fused`` decides it otherwise."""
        monkeypatch.setattr("kempnerforge.training.optimizer.torch.cuda.is_available", lambda: cuda)

        def fallback_fused(**kwargs: Any) -> list[bool]:
            optimizer = Muon(
                [{"params": [nn.Parameter(torch.zeros(4, 4))]}],
                [{"params": [nn.Parameter(torch.zeros(4))]}],
                **kwargs,
            )
            return [g["fused"] for inner in optimizer.inner_optimizers for g in inner.param_groups]

        assert fallback_fused() == [cuda]
        assert fallback_fused(adam_fused=False) == [False]
        assert fallback_fused(adam_fused=True) == [True]

    def test_momentum_config(self):
        config = OptimizerConfig(name="muon", muon_momentum=0.9, muon_ns_steps=3)
        model = nn.Linear(16, 16)
        optimizer = build_optimizer(model, config)
        assert optimizer.defaults["momentum"] == 0.9
        assert optimizer.defaults["ns_steps"] == 3

    def test_adam_lr_separate(self):
        """muon_adam_lr should set a different LR for the internal AdamW."""
        model = self._make_model()
        config = OptimizerConfig(name="muon", lr=0.02, muon_adam_lr=3e-4)
        optimizer = build_optimizer(model, config)

        assert optimizer._initial_lr == 0.02
        assert optimizer._initial_adam_lr == 3e-4
        assert optimizer._adam.param_groups[0]["lr"] == 3e-4

    def test_adam_lr_defaults_to_muon_lr(self):
        """When muon_adam_lr is None, internal AdamW should use the same LR as Muon."""
        model = self._make_model()
        config = OptimizerConfig(name="muon", lr=0.01, muon_adam_lr=None)
        optimizer = build_optimizer(model, config)

        assert optimizer._initial_adam_lr == 0.01
        assert optimizer._adam.param_groups[0]["lr"] == 0.01

    def test_adam_lr_scales_with_scheduler(self):
        """When the scheduler changes Muon's LR, internal Adam LR should scale."""
        model = self._make_model()
        config = OptimizerConfig(name="muon", lr=0.02, muon_adam_lr=3e-4)
        optimizer = build_optimizer(model, config)

        optimizer.param_groups[0]["lr"] = 0.01

        x = torch.randn(4, 32)
        optimizer.zero_grad()
        model(x).sum().backward()
        optimizer.step()

        expected_adam_lr = 3e-4 * (0.01 / 0.02)
        assert abs(optimizer._adam.param_groups[0]["lr"] - expected_adam_lr) < 1e-10

    def test_momentum_buffer_matches_grad_type(self):
        """Momentum buffer should be same type as p.grad (regular tensor here)."""
        torch.manual_seed(0)
        model = nn.Linear(16, 16)
        config = OptimizerConfig(name="muon", lr=0.01)
        optimizer = build_optimizer(model, config)

        x = torch.randn(4, 16)
        optimizer.zero_grad()
        model(x).sum().backward()
        optimizer.step()

        for p in optimizer.param_groups[0]["params"]:
            if p in optimizer.state:
                buf = optimizer.state[p]["momentum_buffer"]
                assert isinstance(buf, torch.Tensor)
                assert buf.shape == p.grad.shape

    def test_state_dict_roundtrip(self):
        """state_dict/load_state_dict must preserve both Muon and internal AdamW state."""
        torch.manual_seed(42)
        model = self._make_model()
        config = OptimizerConfig(name="muon", lr=0.02, muon_adam_lr=3e-4)
        optimizer = build_optimizer(model, config)

        x = torch.randn(8, 32)
        for _ in range(5):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x), torch.randint(0, 10, (8,))).backward()
            optimizer.step()

        sd = optimizer.state_dict()
        assert "_adam_state" in sd, "Internal AdamW state missing from state_dict"
        assert "_initial_lr" in sd
        assert "_initial_adam_lr" in sd

        model2 = self._make_model()
        config2 = OptimizerConfig(name="muon", lr=0.02, muon_adam_lr=3e-4)
        optimizer2 = build_optimizer(model2, config2)
        optimizer2.load_state_dict(sd)

        for p1, p2 in zip(
            [p for g in optimizer.param_groups for p in g["params"]],
            [p for g in optimizer2.param_groups for p in g["params"]],
            strict=True,
        ):
            if p1 in optimizer.state and "momentum_buffer" in optimizer.state[p1]:
                buf1 = optimizer.state[p1]["momentum_buffer"]
                buf2 = optimizer2.state[p2]["momentum_buffer"]
                torch.testing.assert_close(buf1, buf2)

        adam_states = [s for s in optimizer2._adam.state.values() if s]
        assert len(adam_states) > 0, "Internal AdamW state was not restored"

    def test_inner_optimizers_lists_the_inner_adamw(self):
        """``inner_optimizers`` returns Muon's inner AdamW."""
        optimizer = build_optimizer(self._make_model(), OptimizerConfig(name="muon", lr=0.01))
        assert optimizer.inner_optimizers == (optimizer._adam,)

    def test_zero_grad_clears_delegated_params(self):
        """Params routed to the inner AdamW must be zeroed too.

        Only Muon's half is registered with the base class, so the inherited
        zero_grad leaves everything delegated to _adam accumulating. The
        embedding is not an nn.Linear, so it is delegated and would be missed.
        """
        torch.manual_seed(0)
        model = nn.Sequential(
            nn.Embedding(32000, 64),
            nn.Linear(64, 64),
        )
        config = OptimizerConfig(name="muon", lr=1e-12, weight_decay=0.0)
        optimizer = build_optimizer(model, config)
        embedding = model[0].weight
        assert any(p is embedding for g in optimizer._adam.param_groups for p in g["params"]), (
            "test needs the embedding on the AdamW side"
        )

        x = torch.randint(0, 32000, (8, 16))
        grad_sums = []
        for _ in range(3):
            optimizer.zero_grad()
            model(x).square().sum().backward()
            grad_sums.append(embedding.grad.abs().sum().item())
            optimizer.step()

        torch.testing.assert_close(grad_sums[1], grad_sums[0], rtol=1e-5, atol=0.0)
        torch.testing.assert_close(grad_sums[2], grad_sums[0], rtol=1e-5, atol=0.0)

    def test_zero_grad_still_clears_muon_params(self):
        """Regression guard: the Muon half must keep being zeroed."""
        torch.manual_seed(0)
        model = self._make_model()
        optimizer = build_optimizer(model, OptimizerConfig(name="muon", lr=0.01))

        x = torch.randn(8, 32)
        nn.functional.cross_entropy(model(x), torch.randint(0, 10, (8,))).backward()
        muon_params = [p for g in optimizer.param_groups for p in g["params"]]
        assert all(p.grad is not None for p in muon_params)

        optimizer.zero_grad()
        assert all(p.grad is None for p in muon_params)

    def test_zero_grad_forwards_set_to_none_false(self):
        """set_to_none=False has to reach the inner AdamW, not just Muon."""
        torch.manual_seed(0)
        model = nn.Sequential(
            nn.Embedding(32000, 64),
            nn.Linear(64, 64),
        )
        optimizer = build_optimizer(model, OptimizerConfig(name="muon", lr=0.01))
        embedding = model[0].weight

        x = torch.randint(0, 32000, (8, 16))
        model(x).square().sum().backward()
        assert embedding.grad is not None

        optimizer.zero_grad(set_to_none=False)
        assert embedding.grad is not None, "set_to_none=False must keep the tensor"
        assert embedding.grad.abs().sum().item() == 0.0

    def test_zero_grad_without_delegated_params(self):
        """A model whose parameters are all Muon-eligible leaves _adam as None."""
        torch.manual_seed(0)
        model = nn.Linear(32, 32, bias=False)
        optimizer = build_optimizer(model, OptimizerConfig(name="muon", lr=0.01))
        assert optimizer._adam is None

        model(torch.randn(4, 32)).sum().backward()
        assert model.weight.grad is not None

        optimizer.zero_grad()
        assert model.weight.grad is None

    def test_no_delegated_params_step_and_roundtrip(self):
        """step/state_dict/load_state_dict must tolerate _adam being None."""
        torch.manual_seed(0)
        model = nn.Linear(32, 32, bias=False)
        optimizer = build_optimizer(model, OptimizerConfig(name="muon", lr=0.01))
        assert optimizer._adam is None
        assert optimizer.inner_optimizers == ()

        optimizer.zero_grad()
        model(torch.randn(4, 32)).sum().backward()
        optimizer.step()

        sd = optimizer.state_dict()
        assert "_adam_state" not in sd

        model2 = nn.Linear(32, 32, bias=False)
        optimizer2 = build_optimizer(model2, OptimizerConfig(name="muon", lr=0.01))
        optimizer2.load_state_dict(sd)
        assert optimizer2._adam is None

    def test_exact_orthogonalize_matches_local_when_unsharded(self):
        """Unsharded, exact and local orthogonalization step identically."""
        torch.manual_seed(0)
        grads = [torch.randn(16, 8), torch.randn(16, 8)]
        weights = [nn.Parameter(torch.zeros(16, 8)) for _ in range(2)]
        optimizers = [
            Muon([{"params": [weight]}], [{"params": []}], lr=0.1, orthogonalize=mode)
            for weight, mode in zip(weights, ("local", "exact"), strict=True)
        ]
        for grad in grads:
            for weight, optimizer in zip(weights, optimizers, strict=True):
                weight.grad = grad.clone()
                optimizer.step()
        assert torch.equal(weights[0].data, weights[1].data)

    @pytest.mark.parametrize(
        ("decades", "cosine", "rms"),
        [(None, (0.8, 0.97), (0.75, 1.1)), (3, (0.58, 0.95), (0.92, 1.26))],
        ids=["gaussian", "three-decades"],
    )
    def test_local_shards_stay_within_the_measured_gap_of_the_full_update(
        self, decades, cosine, rms
    ):
        """Split by rows into 2, 4 and 8 shards, as FSDP2 splits a weight, a matrix's local
        update keeps its cosine similarity to the full-matrix update and the ratio of their RMS
        within these bounds, around the values the ``Muon`` docstring states."""
        for rows, cols in [(1024, 512), (512, 1024), (1024, 1024)]:
            grad = _spectrum_matrix(rows, cols, decades)
            full = _first_update(grad)
            for shards in (2, 4, 8):
                local = _first_update(*grad.chunk(shards))
                similarity = nn.functional.cosine_similarity(local.flatten(), full.flatten(), dim=0)
                ratio = local.norm() / full.norm()
                where = (rows, cols, shards)
                assert cosine[0] <= similarity.item() <= cosine[1], (where, similarity.item())
                assert rms[0] <= ratio.item() <= rms[1], (where, ratio.item())

    def test_rejects_unknown_orthogonalize(self):
        with pytest.raises(ValueError, match="orthogonalize must be one of"):
            Muon(
                [{"params": [nn.Parameter(torch.zeros(2, 2))]}],
                [{"params": []}],
                orthogonalize="x",
            )

    def test_build_optimizer_passes_orthogonalize(self):
        config = OptimizerConfig(name="muon", muon_orthogonalize="exact")
        optimizer = build_optimizer(nn.Linear(8, 8), config)
        assert optimizer.param_groups[0]["orthogonalize"] == "exact"

    def test_state_saved_before_orthogonalize_loads_as_local(self):
        """A state saved before ``orthogonalize`` existed loads with "local", whatever is set."""
        weight = nn.Parameter(torch.zeros(4, 4))
        saved = Muon([{"params": [weight]}], [{"params": []}]).state_dict()
        for group in saved["param_groups"]:
            del group["orthogonalize"]
        optimizer = Muon([{"params": [weight]}], [{"params": []}], orthogonalize="exact")
        optimizer.load_state_dict(saved)
        assert optimizer.param_groups[0]["orthogonalize"] == "local"

    def test_state_saved_before_nesterov_and_adjust_lr_loads_the_old_update(self):
        """A state saved before ``nesterov`` and ``adjust_lr`` loads with False and "original"."""
        weight = nn.Parameter(torch.zeros(4, 4))
        saved = Muon([{"params": [weight]}], [{"params": []}]).state_dict()
        for group in saved["param_groups"]:
            del group["nesterov"], group["adjust_lr"]
        optimizer = Muon(
            [{"params": [weight]}], [{"params": []}], nesterov=True, adjust_lr="match_rms_adamw"
        )
        optimizer.load_state_dict(saved)
        assert optimizer.param_groups[0]["nesterov"] is False
        assert optimizer.param_groups[0]["adjust_lr"] == "original"


class TestMuonRouting:
    """Muon takes the hidden ``nn.Linear`` weights, and unless ``muon_packed_experts`` is off
    the packed expert weights; its inner AdamW takes the rest."""

    @staticmethod
    def _model(**overrides: Any) -> Transformer:
        config = {"dim": 64, "n_layers": 1, "n_heads": 2, "vocab_size": 128, "max_seq_len": 16}
        return Transformer(ModelConfig(**(config | overrides)))

    @pytest.mark.parametrize("tie_embeddings", [False, True])
    @pytest.mark.parametrize("vocab_size", [128, 4096])
    def test_embedding_and_head_use_adam_at_any_vocab(self, vocab_size, tie_embeddings):
        """A vocab within or beyond 10x the width leaves the embedding and head to AdamW."""
        model = self._model(vocab_size=vocab_size, tie_embeddings=tie_embeddings)
        assert model.token_embedding is not None and model.output_head is not None
        head = model.output_head.proj.weight
        hidden = {m.weight for m in model.modules() if isinstance(m, nn.Linear)} - {head}
        muon, adam = _split(build_optimizer(model, OptimizerConfig(name="muon")))
        assert muon == hidden
        assert adam == set(model.parameters()) - hidden
        assert {model.token_embedding.embedding.weight, head} <= adam

    def test_vision_input_layers_use_adam(self):
        """A patch-embedding conv and a position table go to AdamW at shapes NS could take."""
        tower = nn.ModuleDict(
            {
                "patch_embedding": nn.Conv2d(3, 48, kernel_size=4, stride=4),
                "position_embedding": nn.Embedding(16, 48),
                "fc": nn.Linear(48, 48),
            }
        )
        muon, adam = _split(build_optimizer(tower, OptimizerConfig(name="muon")))
        assert muon == {tower["fc"].weight}
        assert {tower["patch_embedding"].weight, tower["position_embedding"].weight} <= adam

    def test_narrow_and_tall_linear_weights_use_muon(self):
        """A Linear weight goes to Muon however rectangular it is."""
        model = nn.Sequential(nn.Linear(256, 8), nn.Linear(8, 256))
        muon, _ = _split(build_optimizer(model, OptimizerConfig(name="muon")))
        assert muon == {model[0].weight, model[1].weight}

    @pytest.mark.parametrize("muon_router", [None, False, True])
    def test_moe_router_gate_follows_muon_router(self, muon_router):
        """The router gate goes to Muon only with muon_router; the experts go to Muon always,
        and the output head never."""
        model = self._model(moe=MoEConfig(num_experts=4, top_k=2, router="sigmoid_topk"))
        moe = model.layers["0"].mlp
        options = {} if muon_router is None else {"muon_router": muon_router}
        muon, adam = _split(build_optimizer(model, OptimizerConfig(name="muon", **options)))
        on_muon = bool(muon_router)
        assert (moe.router.gate.weight in muon) is on_muon
        assert (moe.router.gate.weight in adam) is not on_muon
        assert moe.router.expert_bias not in adam | muon
        assert {expert.up_proj.weight for expert in moe.experts} <= muon
        assert model.output_head is not None and model.output_head.proj.weight in adam

    @pytest.mark.parametrize("muon_router", [False, True])
    def test_moma_router_gate_follows_muon_router(self, muon_router):
        """MoMa's expert-choice router gate follows muon_router too."""
        moe = ExpertChoiceMoE(dim=32, hidden_dim=64, num_experts=4, capacity_factor=1.0)
        config = OptimizerConfig(name="muon", muon_router=muon_router)
        muon, adam = _split(build_optimizer(moe, config))
        assert (moe.router.gate.weight in muon) is muon_router
        assert (moe.router.gate.weight in adam) is not muon_router

    @pytest.mark.parametrize("muon_router", [False, True])
    def test_a_custom_models_plain_linear_head_marked_always_uses_adam(self, muon_router):
        """A head that is a plain Linear, marked "always", goes to AdamW as OutputHead does."""
        model = _CustomMoEModel(SoftmaxTopKRouter(16, 4, 2))
        config = OptimizerConfig(name="muon", muon_router=muon_router)
        muon, adam = _split(build_optimizer(model, config))
        assert model.head.weight in adam
        assert model.head.weight not in muon

    @pytest.mark.parametrize(
        "router",
        [
            lambda: SoftmaxTopKRouter(16, 4, 2),
            lambda: SigmoidTopKRouter(16, 4, 2),
            lambda: ExpertChoiceSigmoidRouter(16, 4, capacity_factor=0.5),
        ],
        ids=["softmax_topk", "sigmoid_topk", "expert_choice"],
    )
    @pytest.mark.parametrize("muon_router", [False, True])
    def test_an_in_tree_router_in_a_custom_block_follows_muon_router(self, router, muon_router):
        """Each in-tree router's gate follows muon_router in a model's own MoE block too."""
        model = _CustomMoEModel(router())
        config = OptimizerConfig(name="muon", muon_router=muon_router)
        muon, adam = _split(build_optimizer(model, config))
        assert (model.router.gate.weight in muon) is muon_router
        assert (model.router.gate.weight in adam) is not muon_router
        assert {expert.weight for expert in model.experts} <= muon

    @pytest.mark.parametrize("muon_router", [False, True])
    def test_moe_router_that_declares_nothing_follows_muon_router(self, muon_router):
        """A router that sets no muon_exempt, as a registered one may not, follows muon_router
        inside MoEMLP, as every router there did before modules declared it."""
        router = nn.Module()
        router.gate = nn.Linear(16, 4, bias=False)
        moe = MoEMLP(router, nn.ModuleList(build_mlp(16, 32) for _ in range(4)))
        config = OptimizerConfig(name="muon", muon_router=muon_router)
        muon, adam = _split(build_optimizer(moe, config))
        assert (router.gate.weight in muon) is muon_router
        assert (router.gate.weight in adam) is not muon_router

    @pytest.mark.parametrize(
        ("declared", "muon_router", "on_muon"), [(None, False, True), ("always", True, False)]
    )
    def test_moe_keeps_the_muon_exempt_a_router_declares(self, declared, muon_router, on_muon):
        """MoEMLP marks only a router that declares nothing; a router's own value stands."""
        router = nn.Module()
        router.gate = nn.Linear(16, 4, bias=False)
        router.muon_exempt = declared
        moe = MoEMLP(router, nn.ModuleList(build_mlp(16, 32) for _ in range(4)))
        config = OptimizerConfig(name="muon", muon_router=muon_router)
        muon, adam = _split(build_optimizer(moe, config))
        assert (router.gate.weight in muon) is on_muon
        assert (router.gate.weight in adam) is not on_muon

    def test_an_unknown_muon_exempt_is_refused(self):
        model = _CustomMoEModel(SoftmaxTopKRouter(16, 4, 2))
        model.head.muon_exempt = True
        with pytest.raises(ValueError, match=r"head sets muon_exempt = True; Muon takes 'always'"):
            build_optimizer(model, OptimizerConfig(name="muon"))

    @pytest.mark.parametrize("wrapper", [None, "compile", "checkpoint"])
    def test_build_logs_the_orthogonalized_names(self, caplog, monkeypatch, wrapper):
        """At debug level, each orthogonalized name with its indices as *, and its count, named
        without the torch.compile and activation-checkpoint wrappers."""
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        model = self._model(n_layers=2, moe=MoEConfig(num_experts=4, top_k=2))
        if wrapper == "compile":
            model = torch.compile(model)
        elif wrapper == "checkpoint":
            assert apply_ac(model, "full") == 2
        with caplog.at_level(logging.DEBUG, logger="kempnerforge.training.optimizer"):
            build_optimizer(model, OptimizerConfig(name="muon"))
        [logged] = [
            r.getMessage()
            for r in caplog.records
            if r.name == "kempnerforge.training.optimizer" and r.levelno == logging.DEBUG
        ]
        assert logged.startswith("Muon orthogonalizes layers.*.attention.k_proj.weight (2), ")
        assert "layers.*.mlp.experts.*.up_proj.weight (8)" in logged
        assert "router" not in logged
        assert "output_head" not in logged

    def test_build_skips_the_names_without_debug_logging(self, caplog, monkeypatch):
        """Above debug level, the build neither computes nor logs the names it orthogonalizes,
        whole or one expert at a time."""
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        looked_up = []

        def name_patterns(model: nn.Module, params: list[torch.Tensor]) -> str:
            looked_up.append(params)
            return ""

        monkeypatch.setattr("kempnerforge.training.optimizer._name_patterns", name_patterns)
        model = self._model(moe=MoEConfig(num_experts=4, top_k=2, packed_experts=True))
        with caplog.at_level(logging.INFO, logger="kempnerforge.training.optimizer"):
            build_optimizer(model, OptimizerConfig(name="muon"))
        levels = [r.levelno for r in caplog.records if r.name == "kempnerforge.training.optimizer"]
        assert levels and logging.DEBUG not in levels
        assert looked_up == []

    @pytest.mark.parametrize("muon_packed_experts", [None, False, True])
    def test_packed_experts_follow_muon_packed_experts(self, muon_packed_experts):
        """Packed 3-D expert weights go to Muon in batched groups after the others, by default
        and with muon_packed_experts, and to AdamW with it off."""
        model = self._model(moe=MoEConfig(num_experts=4, top_k=2, packed_experts=True))
        moe = model.layers["0"].mlp
        packed = {moe.up_w, moe.down_w, moe.gate_w}
        options = {"muon_packed_experts": muon_packed_experts}
        if muon_packed_experts is None:
            options = {}
        optimizer = build_optimizer(model, OptimizerConfig(name="muon", **options))
        muon, adam = _split(optimizer)
        batched = [bool(group.get("batched")) for group in optimizer.param_groups]
        if muon_packed_experts is not False:
            stacks = {p for g in optimizer.param_groups if g.get("batched") for p in g["params"]}
            assert stacks == packed
            assert not packed & adam
            assert batched == sorted(batched) and batched[0] is False
        else:
            assert packed <= adam
            assert not packed & muon
            assert not any(batched)

    def test_packed_experts_keep_their_modules_rate(self):
        """Under lr_multipliers, a batched group keeps the module, rate and decay of the group
        it came from."""
        model = self._model(moe=MoEConfig(num_experts=4, top_k=2, packed_experts=True))
        moe = model.layers["0"].mlp
        config = OptimizerConfig(
            name="muon", lr=0.02, muon_packed_experts=True, lr_multipliers={"experts": 0.5}
        )
        optimizer = build_optimizer(model, config, module_patterns={"experts": ["layers.*.mlp.*"]})
        [batched] = [group for group in optimizer.param_groups if group.get("batched")]
        assert set(batched["params"]) == {moe.up_w, moe.down_w, moe.gate_w}
        assert batched["module"] == "experts"
        assert batched["lr"] == pytest.approx(0.01)
        assert batched["weight_decay"] == config.weight_decay

    def test_packed_experts_in_a_module_marked_always_use_adam(self):
        """A module marked "always" leaves its packed expert weights to AdamW under
        muon_packed_experts too."""
        moe = build_moe(dim=16, hidden_dim=48, num_experts=4, top_k=2, packed_experts=True)
        moe.muon_exempt = "always"
        holder = nn.ModuleDict({"moe": moe, "proj": nn.Linear(16, 16, bias=False)})
        config = OptimizerConfig(name="muon", muon_packed_experts=True)
        muon, adam = _split(build_optimizer(holder, config))
        assert {moe.up_w, moe.down_w, moe.gate_w} <= adam
        assert muon == {holder["proj"].weight}

    @pytest.mark.parametrize("adjust_lr", ["original", "match_rms_adamw", "spectral_unclamped"])
    def test_packed_experts_step_as_the_same_experts_unpacked(self, adjust_lr):
        """From the same seed, two steps with muon_packed_experts move each packed expert as
        they move it unpacked, up to rounding."""
        tokens = torch.randn(2, 16, 16, generator=torch.Generator().manual_seed(1))
        layers = []
        for packed in (False, True):
            torch.manual_seed(0)
            moe = build_moe(dim=16, hidden_dim=48, num_experts=4, top_k=2, packed_experts=packed)
            config = OptimizerConfig(
                name="muon", lr=0.02, muon_packed_experts=True, muon_adjust_lr=adjust_lr
            )
            optimizer = build_optimizer(moe, config)
            start = {name: p.detach().clone() for name, p in moe.named_parameters()}
            for _ in range(2):
                moe(tokens).square().mean().backward()
                optimizer.step()
                optimizer.zero_grad()
            moved = {name: (p - start[name]).abs().max() for name, p in moe.named_parameters()}
            assert min(moved.values()) > 1e-3, moved
            layers.append(moe)
        unpacked, packed_moe = layers
        for index, expert in enumerate(unpacked.experts):
            for name in ("up", "down", "gate"):
                weight = getattr(expert, f"{name}_proj").weight
                torch.testing.assert_close(getattr(packed_moe, f"{name}_w")[index], weight.T)
        torch.testing.assert_close(packed_moe.router.gate.weight, unpacked.router.gate.weight)

    @pytest.mark.parametrize("muon_packed_experts", [False, True])
    def test_build_says_where_packed_experts_go(self, caplog, monkeypatch, muon_packed_experts):
        """Left to AdamW, the build says which flag gives them to Muon; on Muon, its debug list
        names them apart from the matrices it orthogonalizes whole."""
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        model = self._model(moe=MoEConfig(num_experts=4, top_k=2, packed_experts=True))
        config = OptimizerConfig(name="muon", muon_packed_experts=muon_packed_experts)
        with caplog.at_level(logging.DEBUG, logger="kempnerforge.training.optimizer"):
            build_optimizer(model, config)
        records = [r for r in caplog.records if r.name == "kempnerforge.training.optimizer"]
        info = " ".join(r.getMessage() for r in records if r.levelno == logging.INFO)
        [debug] = [r.getMessage() for r in records if r.levelno == logging.DEBUG]
        each = (
            "; one expert at a time, layers.*.mlp.down_w (1), layers.*.mlp.gate_w (1), "
            "layers.*.mlp.up_w (1)"
        )
        assert ("optimizer.muon_packed_experts = true orthogonalizes them" in info) is not (
            muon_packed_experts
        )
        assert debug.endswith(each) is muon_packed_experts


class TestAdamW:
    def test_build_adamw(self):
        model = nn.Linear(32, 10)
        config = OptimizerConfig(name="adamw", lr=1e-3)
        optimizer = build_optimizer(model, config)
        assert isinstance(optimizer, torch.optim.AdamW)

    def test_weight_decay_groups(self):
        """2D params should get decay, 1D should not."""
        model = nn.Sequential(nn.Linear(32, 64), nn.LayerNorm(64), nn.Linear(64, 10))
        config = OptimizerConfig(name="adamw", lr=1e-3, weight_decay=0.1)
        optimizer = build_optimizer(model, config)

        decay_group = optimizer.param_groups[0]
        no_decay_group = optimizer.param_groups[1]

        assert decay_group["weight_decay"] == 0.1
        assert no_decay_group["weight_decay"] == 0.0

        for p in decay_group["params"]:
            assert p.ndim >= 2
        for p in no_decay_group["params"]:
            assert p.ndim <= 1


class TestWeightDecayScope:
    """`optimizer.weight_decay_scope` selects which parameters receive weight decay."""

    @staticmethod
    def _model() -> nn.Module:
        """A model covering every shape the rule distinguishes.

        ``scale`` is 0-D and ``proj_bias`` is 2-D but named like a bias, so the two
        halves of the default rule are each exercised on their own.
        """
        model = nn.Module()
        model.embedding = nn.Embedding(16, 8)
        model.linear = nn.Linear(8, 8, bias=True)
        model.norm = nn.LayerNorm(8)
        model.scale = nn.Parameter(torch.ones(()))
        model.proj_bias = nn.Parameter(torch.zeros(4, 4))
        return model

    def _groups(self, scope: str, name: str = "adamw"):
        model = self._model()
        config = OptimizerConfig(name=name, lr=0.01, weight_decay=0.1, weight_decay_scope=scope)
        optimizer = build_optimizer(model, config)
        named = {id(p): n for n, p in model.named_parameters()}
        decay = {named[id(p)] for p in optimizer.param_groups[0]["params"]}
        no_decay = {named[id(p)] for p in optimizer.param_groups[1]["params"]}
        return decay, no_decay

    def test_default_scope_is_backward_compatible(self):
        assert OptimizerConfig(lr=0.01).weight_decay_scope == "exclude_norms_and_biases"

    def test_default_excludes_norms_biases_and_scalars(self):
        decay, no_decay = self._groups("exclude_norms_and_biases")
        assert decay == {"embedding.weight", "linear.weight"}
        assert no_decay == {"linear.bias", "norm.weight", "norm.bias", "scale", "proj_bias"}

    def test_all_decays_every_parameter(self):
        decay, no_decay = self._groups("all")
        assert decay == {
            "embedding.weight",
            "linear.weight",
            "linear.bias",
            "norm.weight",
            "norm.bias",
            "scale",
            "proj_bias",
        }
        assert no_decay == set()

    def test_group_weight_decay_values_are_unchanged(self):
        model = self._model()
        config = OptimizerConfig(lr=0.01, weight_decay=0.1, weight_decay_scope="all")
        optimizer = build_optimizer(model, config)
        assert optimizer.param_groups[0]["weight_decay"] == 0.1
        assert optimizer.param_groups[1]["weight_decay"] == 0.0

    @pytest.mark.parametrize("name", ["adamw", "muon", "lion", "schedule_free_adamw"])
    @pytest.mark.parametrize(
        ("scope", "shrinks"), [("exclude_norms_and_biases", False), ("all", True)]
    )
    def test_scope_reaches_norm_weights_in_every_optimizer(self, name, scope, shrinks):
        """A 1-D norm weight is decayed only under "all", whichever optimizer runs it.

        Asserted through the parameter itself rather than through ``param_groups``,
        because Muon re-splits the groups and keeps its AdamW fallback separately.
        """
        torch.manual_seed(0)
        model = self._model()
        config = OptimizerConfig(name=name, lr=0.1, weight_decay=0.5, weight_decay_scope=scope)
        optimizer = build_optimizer(model, config)
        before = model.norm.weight.detach().clone()
        for param in model.parameters():
            param.grad = torch.zeros_like(param)
        optimizer.step()
        after = model.norm.weight.detach()
        if shrinks:
            assert (after.abs() < before.abs()).all()
        else:
            assert torch.allclose(after, before)

    def test_frozen_parameters_stay_out_of_every_group(self):
        """Under "all" every trained parameter is decayed, not every parameter."""
        model = self._model()
        model.norm.weight.requires_grad_(False)
        config = OptimizerConfig(lr=0.01, weight_decay=0.1, weight_decay_scope="all")
        optimizer = build_optimizer(model, config)
        held = {id(p) for group in optimizer.param_groups for p in group["params"]}
        assert id(model.norm.weight) not in held
        assert id(model.linear.weight) in held

    def test_a_positional_call_keeps_its_meaning(self):
        """Fields that predate the scope keep their positions."""
        config = OptimizerConfig("adamw", 0.001, 0.1, (0.9, 0.95))
        assert (config.lr, config.weight_decay, config.betas) == (0.001, 0.1, (0.9, 0.95))
        assert config.weight_decay_scope == "exclude_norms_and_biases"

    def test_invalid_scope_is_rejected_with_the_valid_options(self):
        with pytest.raises(ValueError, match="weight_decay_scope must be one of"):
            OptimizerConfig(lr=0.01, weight_decay_scope="norms")
