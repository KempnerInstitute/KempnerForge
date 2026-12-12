"""Expert-parallel gradients, norms and clipping against one process, on CPU over gloo.

Ranks that differ only in ``ep`` or ``tp`` share a DP rank and read the same rows. Each
case builds the model with ``build_parallel_model`` and loads the unsharded model with
the weights gathered from it. Most cases run a step on each DP rank's rows and compare it
with one process that runs every DP rank's rows; the gradient-scale mode case compares
forward passes on the same rows.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterator
from datetime import timedelta
from typing import NamedTuple

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor

from kempnerforge.config.model import ModelConfig, MoEConfig
from kempnerforge.config.optimizer import OptimizerConfig
from kempnerforge.distributed.expert_parallel import (
    apply_expert_parallel,
    average_non_expert_grads_,
)
from kempnerforge.distributed.parallel import build_parallel_model
from kempnerforge.distributed.utils import clip_grad_norm_
from kempnerforge.model.transformer import Transformer
from kempnerforge.training.grad import maybe_no_sync
from kempnerforge.training.loop import add_moe_losses, clip_grads
from kempnerforge.training.optimizer import build_optimizer
from tests.gloo_ranks import gloo_group, spawn

SEQ = 16
ROWS = 2
MAX_NORM = 0.05
FP32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
UNPACKED_EXPERT = re.compile(r"(.*\.mlp\.experts)\.(\d+)\.(.*)")
PACKED_EXPERT = (".mlp.up_w", ".mlp.down_w", ".mlp.gate_w")

LAYOUTS = {
    "ep2": (("dp_shard", "ep"), (1, 2), {}),
    "ep4": (("dp_shard", "ep"), (1, 4), {}),
    "dp_shard2_ep2_packed": (("dp_shard", "ep"), (2, 2), {"moe": {"packed_experts": True}}),
    "dp_shard2_ep2_packed_gelu": (
        ("dp_shard", "ep"),
        (2, 2),
        {"moe": {"packed_experts": True}, "activation": "gelu"},
    ),
    "dp_shard2_ep2_shared": (("dp_shard", "ep"), (2, 2), {"moe": {"shared_experts": 1}}),
    "dp_replicate2_ep2": (("dp_replicate", "dp_shard", "ep"), (2, 1, 2), {}),
    "ep2_tp2": (("dp_shard", "ep", "tp"), (1, 2, 2), {}),
    "ep2_latent": (("dp_shard", "ep"), (1, 2), {"moe": {"type": "latent", "latent_dim": 32}}),
    "dp_shard2_ep2_latent_packed_shared": (
        ("dp_shard", "ep"),
        (2, 2),
        {"moe": {"type": "latent", "latent_dim": 32, "packed_experts": True, "shared_experts": 1}},
    ),
    "ep2_tp2_latent": (
        ("dp_shard", "ep", "tp"),
        (1, 2, 2),
        {"moe": {"type": "latent", "latent_dim": 32}},
    ),
}


class _Step(NamedTuple):
    """A step's parallel model, its one-process reference, and the mesh."""

    model: torch.nn.Module
    reference: Transformer
    mesh: DeviceMesh
    loss: float
    reference_loss: float


@contextlib.contextmanager
def _group(rank: int, world: int, port: int) -> Iterator[None]:
    """Be ``rank`` of a ``world``-rank gloo group for the block, with one intra-op thread.

    The ranks share the CPU, and one thread each keeps the step fast and its sums in
    a fixed order. The group's timeout ends a stuck collective after two minutes, so a
    deadlock cannot hold the test job for the default half hour.
    """
    torch.set_num_threads(1)
    with gloo_group(rank, world, port, timeout=timedelta(seconds=120)):
        yield


def _spawn(fn, names: tuple[str, ...], sizes: tuple[int, ...], *args) -> None:
    """Run ``fn(rank, world, port, names, sizes, *args)`` on one gloo rank per mesh slot."""
    world = 1
    for size in sizes:
        world *= size
    spawn(fn, world, names, sizes, *args)


def _is_expert(name: str) -> bool:
    return UNPACKED_EXPERT.fullmatch(name) is not None or name.endswith(PACKED_EXPERT)


def _dp(mesh: DeviceMesh) -> tuple[int, int]:
    """This rank's DP rank and the DP size: the row-major index over the DP dimensions."""
    rank, size = 0, 1
    for name in ("dp_replicate", "dp_shard"):
        if name in mesh.mesh_dim_names:
            rank = rank * mesh[name].size() + mesh.get_local_rank(name)
            size *= mesh[name].size()
    return rank, size


def _ep_size(mesh: DeviceMesh) -> int:
    return mesh["ep"].size() if "ep" in mesh.mesh_dim_names else 1


def _unsharded(
    model: torch.nn.Module, mesh: DeviceMesh, num_experts: int, grads: bool
) -> dict[str, torch.Tensor]:
    """Full weights or gradients under the unsharded model's names.

    DTensors are gathered over their mesh, and the routed experts over ``ep``, each
    rank's slice placed at its global expert index.
    """
    ep = _ep_size(mesh)
    out = {}
    for name, p in model.named_parameters():
        t = p.grad if grads else p.detach()
        assert t is not None, name
        t = t.full_tensor() if isinstance(t, DTensor) else t
        if ep == 1 or not _is_expert(name):
            out[name] = t
            continue
        parts = [torch.empty_like(t) for _ in range(ep)]
        dist.all_gather(parts, t.contiguous(), group=mesh["ep"].get_group())
        unpacked = UNPACKED_EXPERT.fullmatch(name)
        if unpacked is None:
            out[name] = torch.cat(parts)
            continue
        prefix, local, rest = unpacked.groups()
        for ep_rank, part in enumerate(parts):
            out[f"{prefix}.{ep_rank * (num_experts // ep) + int(local)}.{rest}"] = part
    return out


def _loss(model: torch.nn.Module, rows: torch.Tensor, config: ModelConfig) -> torch.Tensor:
    """Token cross-entropy plus the MoE auxiliary and router z-losses, as ``text_step`` adds."""
    logits = model(rows[:, :-1])
    loss = F.cross_entropy(logits.flatten(0, 1).float(), rows[:, 1:].flatten())
    return add_moe_losses(loss, model, config)


def _config(overrides: dict) -> ModelConfig:
    """The test model with ``overrides``, whose ``moe`` table sets ``MoEConfig`` fields."""
    rest = {key: value for key, value in overrides.items() if key != "moe"}
    moe = {"num_experts": 4, "top_k": 2, "router_z_loss_weight": 1e-3, **overrides.get("moe", {})}
    return ModelConfig(
        dim=64, n_layers=2, n_heads=4, vocab_size=128, max_seq_len=SEQ, moe=MoEConfig(**moe), **rest
    )


def _build(
    names: tuple[str, ...], sizes: tuple[int, ...], overrides: dict
) -> tuple[torch.nn.Module, Transformer, DeviceMesh]:
    """The parallel model, the unsharded one loaded with its weights, and the mesh."""
    mesh = init_device_mesh("cpu", sizes, mesh_dim_names=names)
    config = _config(overrides)
    torch.manual_seed(0)
    model = build_parallel_model(
        config, torch.device("cpu"), mesh, mp_policy=FP32, param_dtype=torch.float32
    )
    reference = Transformer(config)
    reference.load_state_dict(_unsharded(model, mesh, config.moe.num_experts, grads=False))
    return model, reference, mesh


def _step(
    names: tuple[str, ...],
    sizes: tuple[int, ...],
    overrides: dict,
    micro_steps: int = 1,
) -> _Step:
    """One step on this DP rank's rows, and one process's step on every DP rank's rows.

    The reference averages per-batch losses, as DP does, since the auxiliary loss of a
    concatenated batch is not the mean of its parts'.
    """
    model, reference, mesh = _build(names, sizes, overrides)
    config = reference.config
    dp_rank, dp_size = _dp(mesh)
    generator = torch.Generator().manual_seed(7)
    batches = torch.randint(
        0, config.vocab_size, (dp_size, micro_steps, ROWS, SEQ + 1), generator=generator
    )
    loss = reference_loss = 0.0
    for micro, rows in enumerate(batches[dp_rank]):
        with maybe_no_sync(model, micro, micro_steps):
            micro_loss = _loss(model, rows, config) / micro_steps
            micro_loss.backward()
        loss += micro_loss.item()
    for index, rows in enumerate(batches.flatten(0, 1)):
        micro_loss = _loss(reference, rows, config) / (dp_size * micro_steps)
        micro_loss.backward()
        if index // micro_steps == dp_rank:
            reference_loss += micro_loss.item() * dp_size
    return _Step(model, reference, mesh, loss, reference_loss)


def _assert_grads_match(step: _Step) -> None:
    """Every gradient against one process's, to fp32 rounding of its largest entry."""
    num_experts = step.reference.config.moe.num_experts
    got = _unsharded(step.model, step.mesh, num_experts, grads=True)
    for name, p in step.reference.named_parameters():
        assert p.grad is not None, name
        scale = float(p.grad.abs().max())
        torch.testing.assert_close(
            got[name], p.grad, rtol=1e-4, atol=1e-5 * scale, msg=lambda m, name=name: f"{name}: {m}"
        )


def _check_gradients(rank, world, port, names, sizes, overrides, micro_steps) -> None:
    """The step's gradients, unclipped, against one process."""
    with _group(rank, world, port):
        _assert_grads_match(_step(names, sizes, overrides, micro_steps))


def _check_norm(rank, world, port, names, sizes, overrides) -> None:
    """Every rank returns one process's norm, and the EP ranks the very same value."""
    with _group(rank, world, port):
        step = _step(names, sizes, overrides)
        norm = clip_grad_norm_(step.model, 1e9)
        ref_norm = torch.nn.utils.clip_grad_norm_(step.reference.parameters(), 1e9)
        torch.testing.assert_close(norm, ref_norm, rtol=1e-5, atol=0.0)
        peers = [torch.empty_like(norm) for _ in range(_ep_size(step.mesh))]
        dist.all_gather(peers, norm, group=step.mesh["ep"].get_group())
        assert all(torch.equal(peer, norm) for peer in peers), peers


def _check_clipping(rank, world, port, names, sizes, overrides) -> None:
    """A clip that binds leaves one process's gradients, and the EP copies equal.

    The copies of the parameters every EP rank holds must agree to fp32 rounding:
    clipped by different coefficients they would differ by the coefficients' ratio.
    """
    with _group(rank, world, port):
        step = _step(names, sizes, overrides)
        norm = clip_grad_norm_(step.model, MAX_NORM)
        assert norm > 2 * MAX_NORM, f"the clip does not bind: norm {float(norm)}"
        torch.nn.utils.clip_grad_norm_(step.reference.parameters(), MAX_NORM)
        _assert_grads_match(step)
        for name, p in step.model.named_parameters():
            if _is_expert(name):
                continue
            assert p.grad is not None, name
            local = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
            copies = [torch.empty_like(local) for _ in range(_ep_size(step.mesh))]
            dist.all_gather(copies, local.contiguous(), group=step.mesh["ep"].get_group())
            scale = float(local.abs().max())
            for copy in copies:
                torch.testing.assert_close(
                    copy,
                    local,
                    rtol=1e-5,
                    atol=1e-5 * scale,
                    msg=lambda m, name=name: f"{name}: {m}",
                )


def _check_without_ep(rank, world, port, names, sizes, overrides) -> None:
    """Without ``ep``, an MoE model's clipped norm and gradients match one process."""
    with _group(rank, world, port):
        step = _step(names, sizes, overrides)
        norm = clip_grad_norm_(step.model, MAX_NORM)
        norm = norm.full_tensor() if isinstance(norm, DTensor) else norm
        ref_norm = torch.nn.utils.clip_grad_norm_(step.reference.parameters(), MAX_NORM)
        torch.testing.assert_close(norm, ref_norm, rtol=1e-5, atol=0.0)
        _assert_grads_match(step)


def _check_gradient_scale(rank, world, port, names, sizes, overrides) -> None:
    """With ``moe.gradient_scale`` the loss and gradients still match one process."""
    with _group(rank, world, port):
        step = _step(names, sizes, overrides)
        assert abs(step.loss - step.reference_loss) <= 1e-6 * abs(step.reference_loss), (
            f"loss {step.loss} against one process's {step.reference_loss}"
        )
        _assert_grads_match(step)


def _check_gradient_scale_modes(rank, world, port, names, sizes, overrides) -> None:
    """``moe.gradient_scale`` follows the training mode, as in one process.

    Training mode scales the expert outputs with or without gradients and eval mode
    never does, so the logits match in all four combinations.
    """
    with _group(rank, world, port):
        model, reference, mesh = _build(names, sizes, overrides)
        dp_rank, dp_size = _dp(mesh)
        generator = torch.Generator().manual_seed(7)
        rows = torch.randint(
            0, reference.config.vocab_size, (dp_size, ROWS, SEQ), generator=generator
        )[dp_rank]
        for training, grad_enabled in ((True, True), (True, False), (False, True), (False, False)):
            model.train(training)
            reference.train(training)
            with torch.set_grad_enabled(grad_enabled):
                logits = model(rows)
                expected = reference(rows)
            scale = float(expected.abs().max())
            torch.testing.assert_close(
                logits,
                expected,
                rtol=1e-5,
                atol=1e-5 * scale,
                msg=lambda m, training=training, grad_enabled=grad_enabled: (
                    f"training={training}, grad_enabled={grad_enabled}: {m}"
                ),
            )


class TestExpertParallelGradients:
    @pytest.mark.parametrize("layout", list(LAYOUTS))
    def test_expert_gradients_match_one_process(self, layout):
        """Routed-expert gradients equal one process's, not ``ep`` times them."""
        _spawn(_check_gradients, *LAYOUTS[layout], 1)

    def test_accumulated_gradients_match_one_process(self):
        """Two micro-steps under ``maybe_no_sync`` accumulate one process's gradients."""
        _spawn(_check_gradients, ("dp_shard", "ep"), (2, 2), {}, 2)

    @pytest.mark.parametrize(
        "sizes", [pytest.param((2, 2), id="dp_shard2_ep2"), pytest.param((1, 4), id="ep4")]
    )
    def test_gradient_scale_matches_one_process(self, sizes):
        """``moe.gradient_scale`` averages the load over all experts, as without EP."""
        scale = {"moe": {"gradient_scale": True}}
        _spawn(_check_gradient_scale, ("dp_shard", "ep"), sizes, scale)

    def test_gradient_scale_follows_training_mode(self):
        """Training and eval, each with and without gradients, match one process."""
        _spawn(
            _check_gradient_scale_modes,
            ("dp_shard", "ep"),
            (1, 2),
            {"moe": {"gradient_scale": True}},
        )


class TestClipUnderExpertParallelism:
    @pytest.mark.parametrize(
        "layout",
        [
            "dp_shard2_ep2_packed",
            "dp_shard2_ep2_packed_gelu",
            "dp_replicate2_ep2",
            "ep2_tp2",
            "ep4",
        ],
    )
    def test_ep_ranks_return_the_whole_model_norm(self, layout):
        """The norm covers every rank's experts, so all EP ranks return the same norm."""
        _spawn(_check_norm, *LAYOUTS[layout])

    def test_clipping_keeps_the_ep_copies_equal(self):
        """EP ranks scale by one coefficient, so their copies of shared gradients stay equal."""
        _spawn(_check_clipping, *LAYOUTS["dp_shard2_ep2_packed"])

    def test_moe_without_ep_matches_one_process(self):
        """Without ``ep`` the norm and gradients of an MoE model are those of one process."""
        _spawn(_check_without_ep, ("dp_shard",), (2,), {})


def _check_muon_packed_experts(rank, world, port, names, sizes, orthogonalize) -> None:
    """A Muon step with ``muon_packed_experts`` leaves every weight Muon steps as one process's
    step does, the packed experts moved well past the tolerance."""
    with _group(rank, world, port):
        step = _step(names, sizes, {"moe": {"packed_experts": True}})
        config = OptimizerConfig(
            name="muon",
            lr=0.02,
            fused=False,
            muon_packed_experts=True,
            muon_orthogonalize=orthogonalize,
        )
        start = {name: p.detach().clone() for name, p in step.reference.named_parameters()}
        average_non_expert_grads_(step.model)
        optimizers = [build_optimizer(model, config) for model in (step.model, step.reference)]
        for optimizer in optimizers:
            assert any(group.get("batched") for group in optimizer.param_groups)
            optimizer.step()
        on_muon = {p for group in optimizers[1].param_groups for p in group["params"]}
        got = _unsharded(step.model, step.mesh, step.reference.config.moe.num_experts, grads=False)
        for name, p in step.reference.named_parameters():
            if p not in on_muon:
                continue
            if name.endswith(PACKED_EXPERT):
                assert (p.detach() - start[name]).abs().max() > 1e-3, name
            torch.testing.assert_close(got[name], p.detach(), msg=lambda m, n=name: f"{n}: {m}")


class TestMuonPackedExpertsUnderExpertParallelism:
    @pytest.mark.parametrize(
        ("sizes", "orthogonalize"),
        [
            pytest.param((1, 2), "local", id="ep2_local"),
            pytest.param((1, 2), "exact", id="ep2_exact"),
            pytest.param((2, 2), "exact", id="dp_shard2_ep2_exact"),
        ],
    )
    def test_a_muon_step_matches_one_process(self, sizes, orthogonalize):
        """Each EP rank, and each FSDP2 shard of its experts, holds whole experts, so Muon steps
        them as one process does with no gather."""
        _spawn(_check_muon_packed_experts, ("dp_shard", "ep"), sizes, orthogonalize)


FROZEN = "norm.weight"


def _local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if isinstance(t, DTensor) else t


def _ep_model(
    names: tuple[str, ...], sizes: tuple[int, ...], overrides: dict, fsdp: bool
) -> tuple[torch.nn.Module, DeviceMesh]:
    """The model ``build_parallel_model`` gives, or without ``fsdp`` one with only EP applied."""
    if fsdp:
        model, _, mesh = _build(names, sizes, overrides)
        return model, mesh
    mesh = init_device_mesh("cpu", sizes, mesh_dim_names=names)
    torch.manual_seed(0)
    model = Transformer(_config(overrides))
    apply_expert_parallel(model, mesh)
    return model, mesh


def _rank_gradients(
    model: torch.nn.Module, rank: int, widen: str | None = None
) -> dict[str, torch.Tensor]:
    """Run a backward, then give each gradient values of this rank's own; return copies by name.

    The final norm's gradient is dropped, as a frozen parameter's is. ``widen`` names a
    parameter of a model without FSDP that goes to float64 with its gradient, so the
    gradients come in two dtypes.
    """
    rows = torch.randint(
        0, model.config.vocab_size, (ROWS, SEQ + 1), generator=torch.Generator().manual_seed(7)
    )
    _loss(model, rows, model.config).backward()
    generator = torch.Generator().manual_seed(rank)
    given = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            assert p.grad is not None, name
            if name == FROZEN:
                p.grad = None
                continue
            if name == widen:
                p.data = p.data.double()
                p.grad = p.grad.double()
            grad = _local(p.grad)
            grad.copy_(torch.randn(grad.shape, generator=generator, dtype=grad.dtype))
            given[name] = grad.clone()
    return given


def _ep_gathered(tensor: torch.Tensor, mesh: DeviceMesh) -> list[torch.Tensor]:
    """``tensor`` from every rank of this rank's EP group."""
    peers = [torch.empty_like(tensor) for _ in range(_ep_size(mesh))]
    dist.all_gather(peers, tensor.contiguous(), group=mesh["ep"].get_group())
    return peers


def _assert_ep_mean(
    model: torch.nn.Module, mesh: DeviceMesh, given: dict[str, torch.Tensor], coefficient: float
) -> None:
    """Each gradient outside the routed experts is ``coefficient`` times the EP mean of ``given``.

    The EP ranks' copies of each such gradient must also be bitwise equal.
    """
    for name, p in model.named_parameters():
        if _is_expert(name) or name == FROZEN:
            continue
        assert p.grad is not None, name
        grad = _local(p.grad)
        mean = torch.stack(_ep_gathered(given[name], mesh)).mean(0)
        torch.testing.assert_close(
            grad, coefficient * mean, rtol=1e-5, atol=1e-7, msg=lambda m, name=name: f"{name}: {m}"
        )
        assert all(torch.equal(copy, grad) for copy in _ep_gathered(grad, mesh)), name


def _check_average(rank, world, port, names, sizes, overrides, fsdp, widen) -> None:
    """EP ranks that hold different gradients each end with the EP group's mean.

    The routed experts keep their own gradients, and the dropped one stays None.
    """
    with _group(rank, world, port):
        model, mesh = _ep_model(names, sizes, overrides, fsdp)
        given = _rank_gradients(model, rank, widen)
        average_non_expert_grads_(model)
        _assert_ep_mean(model, mesh, given, 1.0)
        for name, p in model.named_parameters():
            if name == FROZEN:
                assert p.grad is None
            elif _is_expert(name):
                assert p.grad is not None and torch.equal(_local(p.grad), given[name]), name


def _check_clip_grads(rank, world, port, names, sizes, overrides) -> None:
    """``clip_grads`` averages the EP copies' gradients, then clips them by one coefficient."""
    with _group(rank, world, port):
        model, mesh = _ep_model(names, sizes, overrides, fsdp=True)
        given = _rank_gradients(model, rank)
        norm = clip_grads(model, MAX_NORM)
        assert norm > 2 * MAX_NORM, f"the clip does not bind: norm {norm}"
        _assert_ep_mean(model, mesh, given, MAX_NORM / (norm + 1e-6))


class TestEPCopiesAveraged:
    @pytest.mark.parametrize(
        ("names", "sizes", "overrides", "fsdp", "widen"),
        [
            pytest.param(
                ("dp_shard", "ep"),
                (2, 2),
                {"moe": {"packed_experts": True, "shared_experts": 1}},
                True,
                None,
                id="dp_shard2_ep2_packed_shared",
            ),
            pytest.param(
                ("dp_shard", "ep"),
                (1, 2),
                {},
                False,
                "layers.0.attention_norm.weight",
                id="ep2_without_fsdp_two_dtypes",
            ),
            pytest.param(("dp_shard", "ep", "tp"), (1, 2, 2), {}, True, None, id="ep2_tp2"),
        ],
    )
    def test_ep_ranks_end_with_the_mean_gradient(self, names, sizes, overrides, fsdp, widen):
        """Every gradient outside the routed experts becomes the EP mean, equal on every rank."""
        _spawn(_check_average, names, sizes, overrides, fsdp, widen)

    def test_clip_grads_averages_before_it_clips(self):
        """The training step's clip leaves every EP rank the same clipped mean gradient."""
        _spawn(_check_clip_grads, ("dp_shard", "ep"), (2, 2), {})
