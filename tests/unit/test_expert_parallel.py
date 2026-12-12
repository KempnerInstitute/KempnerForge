"""CPU checks of the EP dispatch / compute step with a single-rank stand-in for the all-to-all.

With one rank every expert is local and ``all_to_all_single`` is the identity, so
``ep_dispatch_and_compute`` must reproduce ``MoEMLP._local_forward`` exactly. Multi-rank
gradients and clipping are checked on CPU in ``tests/unit/test_ep_gradients.py``, and
the multi-GPU forward in ``tests/distributed/test_ep.py``.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.distributed as dist

from kempnerforge.config.model import LATENT_MOE_TYPE, ModelConfig, MoEConfig
from kempnerforge.distributed.expert_parallel import (
    average_non_expert_grads_,
    ep_dispatch_and_compute,
    expert_parallel_params,
)
from kempnerforge.model.moe import _HAS_GROUPED_MM, MoEMLP, build_moe, build_moe_layer

pytestmark = pytest.mark.skipif(not _HAS_GROUPED_MM, reason="torch._grouped_mm not available")

DTYPE = torch.bfloat16
DIM, HIDDEN, NUM_EXPERTS, TOP_K = 64, 128, 4, 2


def _identity_all_to_all(
    output, input, output_split_sizes=None, input_split_sizes=None, group=None, async_op=False
):
    output.copy_(input)


@pytest.fixture
def single_rank(monkeypatch):
    monkeypatch.setattr(dist, "all_to_all_single", _identity_all_to_all)


def _moe(packed: bool, **kwargs) -> MoEMLP:
    torch.manual_seed(0)
    moe = build_moe(
        dim=DIM,
        hidden_dim=HIDDEN,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        packed_experts=packed,
        **kwargs,
    )
    return moe.to(DTYPE)


def _routing(num_tokens: int):
    torch.manual_seed(1)
    x = torch.randn(num_tokens, DIM, dtype=DTYPE)
    indices = torch.rand(num_tokens, NUM_EXPERTS).topk(TOP_K, dim=-1).indices
    weights = torch.softmax(torch.randn(num_tokens, TOP_K), dim=-1).to(DTYPE)
    return x, weights, indices


def _ep(moe, x, weights, indices, gradient_scale=False):
    return ep_dispatch_and_compute(
        x,
        weights,
        indices,
        moe,
        None,  # type: ignore[arg-type]
        local_expert_start=0,
        num_local_experts=NUM_EXPERTS,
        ep_world_size=1,
        gradient_scale=gradient_scale,
    )


def _expert_params(moe: MoEMLP) -> list[torch.nn.Parameter]:
    if moe.packed_experts:
        return [moe.up_w, moe.down_w, moe.gate_w]
    return list(moe.experts.parameters())


class TestSingleRankDispatch:
    @pytest.mark.parametrize("packed", [False, True], ids=["unpacked", "packed"])
    def test_matches_local_forward(self, single_rank, packed):
        moe = _moe(packed).eval()
        x, weights, indices = _routing(48)
        with torch.no_grad():
            out = _ep(moe, x, weights, indices)
            expected = moe._local_forward(x, weights, indices)
        assert torch.equal(out, expected)

    def test_gradient_scale_matches_local_forward(self, single_rank):
        moe = _moe(False, gradient_scale=True).train()
        x, weights, indices = _routing(48)
        x.requires_grad_(True)
        out = _ep(moe, x, weights, indices, gradient_scale=True)
        assert torch.equal(out, moe._local_forward(x, weights, indices))

        out.float().pow(2).mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        for p in _expert_params(moe):
            assert p.grad is not None

    @pytest.mark.parametrize("packed", [False, True], ids=["unpacked", "packed"])
    def test_no_tokens_keeps_expert_params_in_graph(self, single_rank, packed):
        """A rank that receives nothing must still produce a gradient for every expert."""
        moe = _moe(packed).train()
        x, weights, indices = _routing(0)
        x.requires_grad_(True)
        out = _ep(moe, x, weights, indices, gradient_scale=True)
        assert out.shape == (0, DIM)

        out.sum().backward()
        for p in _expert_params(moe):
            assert p.grad is not None
            assert torch.count_nonzero(p.grad) == 0

    def test_moe_forward_takes_ep_branch(self, single_rank):
        """``MoEMLP.forward`` routes through EP once ``ep_world_size > 1``."""
        moe = _moe(False).eval()
        reference = copy.deepcopy(moe)
        moe.ep_world_size = 2
        moe.num_local_experts = NUM_EXPERTS
        moe.local_expert_start = 0

        torch.manual_seed(2)
        x = torch.randn(2, 16, DIM, dtype=DTYPE)
        assert torch.equal(moe(x), reference(x))

    @pytest.mark.parametrize("packed", [False, True], ids=["unpacked", "packed"])
    def test_a_latent_layer_dispatches_latent_rows(self, monkeypatch, packed):
        """``LatentMoEMLP.forward`` sends the routed tokens' latent projections, not the
        model-width tokens, through both all-to-alls, and returns what it does without EP."""
        widths = []

        def recording_all_to_all(output, input, *args, **kwargs):
            if input.dim() == 2 and input.dtype == DTYPE:
                widths.append(input.shape[-1])
            output.copy_(input)

        monkeypatch.setattr(dist, "all_to_all_single", recording_all_to_all)
        experts = MoEConfig(
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            packed_experts=packed,
            type=LATENT_MOE_TYPE,
            latent_dim=16,
        )
        torch.manual_seed(0)
        moe = build_moe_layer(ModelConfig(dim=DIM, n_layers=1, n_heads=4, moe=experts))
        moe = moe.to(DTYPE).eval()
        reference = copy.deepcopy(moe)
        moe.ep_world_size = 2
        moe.num_local_experts = NUM_EXPERTS
        moe.local_expert_start = 0

        torch.manual_seed(2)
        x = torch.randn(2, 16, DIM, dtype=DTYPE)
        assert torch.equal(moe(x), reference(x))
        assert widths == [16, 16]


class TestExpertParallelParams:
    """``expert_parallel_params`` finds the routed experts and the one EP group."""

    @staticmethod
    def _model(groups: list[object], packed: bool = False, **kwargs) -> torch.nn.Sequential:
        """MoE layers marked as split over two EP ranks, each with the given group."""
        layers = []
        for group in groups:
            moe = _moe(packed, **kwargs)
            moe.ep_world_size = 2
            moe.ep_group = group
            layers.append(moe)
        return torch.nn.Sequential(*layers)

    def test_layers_sharing_a_group_return_it_with_their_experts(self):
        group = object()
        model = self._model([group, group])
        params, found = expert_parallel_params(model)
        experts = [p for layer in model for p in layer.experts.parameters()]
        assert found is group
        assert [id(p) for p in params] == [id(p) for p in experts]

    @pytest.mark.parametrize(
        ("activation", "names"),
        [("silu", ("up_w", "down_w", "gate_w")), ("gelu", ("up_w", "down_w"))],
        ids=["swiglu", "gelu"],
    )
    def test_packed_layers_return_their_weights(self, activation, names):
        """Packed layers give their up and down weights, and their gate under SwiGLU only."""
        group = object()
        model = self._model([group, group], packed=True, activation=activation)
        params, found = expert_parallel_params(model)
        weights = [getattr(layer, name) for layer in model for name in names]
        assert found is group
        assert [id(p) for p in params] == [id(p) for p in weights]

    def test_layers_with_different_groups_are_rejected(self):
        """One norm all-reduce covers one group, so a second group must not pass silently."""
        with pytest.raises(ValueError, match="different expert-parallel groups"):
            expert_parallel_params(self._model([object(), object()]))


class TestAverageWithoutEP:
    def test_changes_no_gradient_and_communicates_nothing(self, monkeypatch):
        """Without expert parallelism every gradient stays as it is, and no collective runs."""

        def refuse(*args, **kwargs):
            raise AssertionError("a collective ran without expert parallelism")

        monkeypatch.setattr(dist, "all_reduce", refuse)
        model = torch.nn.Sequential(_moe(False), _moe(True))
        torch.manual_seed(3)
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        before = [p.grad.clone() for p in model.parameters() if p.grad is not None]
        average_non_expert_grads_(model)
        after = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(after) == len(before)
        assert all(torch.equal(a, b) for a, b in zip(after, before, strict=True))
