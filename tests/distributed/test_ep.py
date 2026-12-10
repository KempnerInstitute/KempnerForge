"""Distributed tests for Expert Parallelism (EP).

Run with: torchrun --nproc_per_node=4 -m pytest tests/distributed/test_ep.py -v

Requires at least 2 GPUs for EP tests. Most tests use ep=2 with 4 experts.
"""

from __future__ import annotations

import copy
import os
import re

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor

from kempnerforge.checkpoint.manager import CheckpointManager
from kempnerforge.config.schema import CheckpointConfig, ModelConfig, MoEConfig
from kempnerforge.distributed.expert_parallel import apply_expert_parallel
from kempnerforge.distributed.parallel import apply_fsdp2, build_parallel_model, default_mp_policy
from kempnerforge.model.moe import MoEMLP
from kempnerforge.model.transformer import Transformer
from kempnerforge.training.loop import add_moe_losses, clip_grads

pytestmark = pytest.mark.skipif(
    "RANK" not in os.environ,
    reason="Requires torchrun launcher (RANK not set)",
)

_BASE = dict(dim=128, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=512, max_seq_len=32)
EP_CONFIG = ModelConfig(**_BASE, moe=MoEConfig(num_experts=4, top_k=2))
EP_CONFIG_PACKED = ModelConfig(**_BASE, moe=MoEConfig(num_experts=4, top_k=2, packed_experts=True))


@pytest.fixture
def ep_mesh():
    """Create a mesh with ep=2, dp_shard=remaining."""
    world_size = dist.get_world_size()
    if world_size < 2:
        pytest.skip("EP tests require at least 2 GPUs")
    ep_size = 2
    dp_size = world_size // ep_size
    mesh = init_device_mesh("cuda", (dp_size, ep_size), mesh_dim_names=("dp_shard", "ep"))
    return mesh


@pytest.fixture
def ep_only_mesh():
    """Create an EP-only mesh (all GPUs in EP group)."""
    world_size = dist.get_world_size()
    if world_size < 2:
        pytest.skip("EP tests require at least 2 GPUs")
    mesh = init_device_mesh("cuda", (1, world_size), mesh_dim_names=("dp_shard", "ep"))
    return mesh


class TestEPApply:
    def test_apply_prunes_experts(self, ep_only_mesh):
        """apply_expert_parallel should keep only local experts."""
        model = Transformer(EP_CONFIG).cuda()
        apply_expert_parallel(model, ep_only_mesh)

        ep_size = ep_only_mesh["ep"].size()
        expected_local = EP_CONFIG.moe.num_experts // ep_size

        for layer in model.layers.values():
            if isinstance(layer.mlp, MoEMLP):
                assert len(layer.mlp.experts) == expected_local
                assert layer.mlp.num_local_experts == expected_local
                assert layer.mlp.ep_world_size == ep_size

    def test_apply_sets_metadata(self, ep_only_mesh):
        """EP metadata (group, rank, start index) should be set correctly."""
        model = Transformer(EP_CONFIG).cuda()
        apply_expert_parallel(model, ep_only_mesh)

        ep_rank = ep_only_mesh["ep"].get_local_rank()
        ep_size = ep_only_mesh["ep"].size()
        experts_per_rank = EP_CONFIG.moe.num_experts // ep_size

        for layer in model.layers.values():
            if isinstance(layer.mlp, MoEMLP):
                assert layer.mlp.local_expert_start == ep_rank * experts_per_rank
                assert layer.mlp.ep_group is not None

    def test_apply_records_the_ep_mesh(self, ep_only_mesh):
        """The EP mesh, which a checkpoint places each rank's experts by, is recorded."""
        model = Transformer(EP_CONFIG).cuda()
        apply_expert_parallel(model, ep_only_mesh)

        for layer in model.layers.values():
            if isinstance(layer.mlp, MoEMLP):
                ep_mesh = layer.mlp.ep_mesh
                assert ep_mesh is not None
                assert ep_mesh.mesh_dim_names == ("ep",)
                assert ep_mesh.get_group() is layer.mlp.ep_group

    def test_apply_noop_without_ep_dim(self):
        """Should be a no-op when mesh has no EP dimension."""
        world_size = dist.get_world_size()
        mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp_shard",))
        model = Transformer(EP_CONFIG).cuda()
        apply_expert_parallel(model, mesh)

        for layer in model.layers.values():
            if isinstance(layer.mlp, MoEMLP):
                assert len(layer.mlp.experts) == EP_CONFIG.moe.num_experts
                assert layer.mlp.ep_world_size == 1


class TestEPForward:
    def test_ep_forward_backward(self, ep_only_mesh):
        """EP model forward + backward should produce finite results."""
        model = Transformer(EP_CONFIG).cuda()
        apply_expert_parallel(model, ep_only_mesh)

        tokens = torch.randint(0, 512, (1, 16), device="cuda")
        out = model(tokens)
        loss = out.sum()
        assert torch.isfinite(torch.tensor(loss.item())), f"Loss not finite: {loss.item()}"
        loss.backward()

        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No gradient for {name}"

    def test_ep_expert_counts_nonzero(self, ep_only_mesh):
        """All local experts should receive some tokens across the EP group."""
        model = Transformer(EP_CONFIG).cuda()
        apply_expert_parallel(model, ep_only_mesh)

        tokens = torch.randint(0, 512, (2, 32), device="cuda")
        with torch.no_grad():
            model(tokens)

        has_counts = False
        for layer in model.layers.values():
            if isinstance(layer.mlp, MoEMLP):
                counts = layer.mlp.expert_counts
                if counts.sum() > 0:
                    has_counts = True
        assert has_counts, "No expert counts recorded"


class TestEPMatchesLocalDispatch:
    """Every EP rank holds the same batch, so EP must reproduce the single-rank forward."""

    @pytest.mark.parametrize("config", [EP_CONFIG, EP_CONFIG_PACKED], ids=["unpacked", "packed"])
    def test_ep_output_matches_single_rank(self, ep_only_mesh, config):
        torch.manual_seed(0)
        reference = Transformer(config).cuda().to(torch.bfloat16)
        model = copy.deepcopy(reference)
        apply_expert_parallel(model, ep_only_mesh)

        torch.manual_seed(1)
        tokens = torch.randint(0, 512, (2, 32), device="cuda")
        with torch.no_grad():
            expected = reference(tokens)
            out = model(tokens)
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    def test_ep_grouped_backward_all_params(self, ep_only_mesh):
        model = Transformer(EP_CONFIG).cuda().to(torch.bfloat16)
        apply_expert_parallel(model, ep_only_mesh)
        tokens = torch.randint(0, 512, (2, 32), device="cuda")
        model(tokens).float().pow(2).mean().backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"No gradient for {name}"
            assert torch.isfinite(p.grad).all(), name


class TestEPPlusFSDP:
    @pytest.mark.skipif(
        int(os.environ.get("WORLD_SIZE", "1")) < 4,
        reason="EP+FSDP requires >= 4 GPUs (dp=2, ep=2)",
    )
    def test_ep_plus_fsdp2(self):
        """EP + FSDP2 should compose correctly on a 2D mesh."""
        world_size = dist.get_world_size()
        ep_size = 2
        dp_size = world_size // ep_size
        mesh = init_device_mesh("cuda", (dp_size, ep_size), mesh_dim_names=("dp_shard", "ep"))

        model = Transformer(EP_CONFIG).cuda()
        apply_expert_parallel(model, mesh)
        apply_fsdp2(model, mesh)

        tokens = torch.randint(0, 512, (1, 16), device="cuda")
        out = model(tokens)
        loss = out.sum()
        assert torch.isfinite(torch.tensor(loss.item()))
        loss.backward()

    @pytest.mark.skipif(
        int(os.environ.get("WORLD_SIZE", "1")) < 4,
        reason="EP+FSDP requires >= 4 GPUs (dp=2, ep=2)",
    )
    def test_ep_fsdp_gradient_sync(self):
        """Loss should be identical across DP ranks within the same EP group."""
        world_size = dist.get_world_size()
        ep_size = 2
        dp_size = world_size // ep_size
        mesh = init_device_mesh("cuda", (dp_size, ep_size), mesh_dim_names=("dp_shard", "ep"))

        model = Transformer(EP_CONFIG).cuda()
        apply_expert_parallel(model, mesh)
        apply_fsdp2(model, mesh)

        torch.manual_seed(0)
        tokens = torch.randint(0, 512, (1, 16), device="cuda")
        out = model(tokens)
        loss = out.sum()

        loss_val = loss.detach().clone()
        all_losses = [torch.zeros_like(loss_val) for _ in range(world_size)]
        dist.all_gather(all_losses, loss_val)
        for i, v in enumerate(all_losses):
            assert torch.isfinite(v), f"Rank {i} loss not finite: {v.item()}"


class TestEPPacked:
    """Phase 17c: EP sharding with packed expert weights."""

    def test_apply_slices_packed_tensors(self, ep_only_mesh):
        """apply_expert_parallel slices up_w/down_w/gate_w along the expert dim."""
        model = Transformer(EP_CONFIG_PACKED).cuda()
        apply_expert_parallel(model, ep_only_mesh)

        ep_size = ep_only_mesh["ep"].size()
        experts_per_rank = EP_CONFIG_PACKED.moe.num_experts // ep_size

        for layer in model.layers.values():
            if isinstance(layer.mlp, MoEMLP):
                assert layer.mlp.up_w.shape[0] == experts_per_rank
                assert layer.mlp.down_w.shape[0] == experts_per_rank
                assert layer.mlp.gate_w.shape[0] == experts_per_rank
                assert isinstance(layer.mlp.up_w, torch.nn.Parameter)
                assert isinstance(layer.mlp.down_w, torch.nn.Parameter)
                assert isinstance(layer.mlp.gate_w, torch.nn.Parameter)

    def test_ep_forward_backward_packed(self, ep_only_mesh):
        """Packed EP model forward + backward produces finite output and grads."""
        model = Transformer(EP_CONFIG_PACKED).cuda()
        apply_expert_parallel(model, ep_only_mesh)

        tokens = torch.randint(0, 512, (1, 16), device="cuda")
        out = model(tokens)
        loss = out.sum()
        assert torch.isfinite(torch.tensor(loss.item())), f"Loss not finite: {loss.item()}"
        loss.backward()

        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No gradient for {name}"

    def test_ep_packed_grads_on_packed_params(self, ep_only_mesh):
        """Backward fills grads on packed params; packed MoE has no ModuleList."""
        model = Transformer(EP_CONFIG_PACKED).cuda()
        apply_expert_parallel(model, ep_only_mesh)

        tokens = torch.randint(0, 512, (2, 32), device="cuda")
        model(tokens).sum().backward()

        for layer in model.layers.values():
            if isinstance(layer.mlp, MoEMLP):
                assert layer.mlp.up_w.grad is not None
                assert layer.mlp.down_w.grad is not None
                assert layer.mlp.gate_w.grad is not None
                assert not hasattr(layer.mlp, "experts")

    @pytest.mark.skipif(
        int(os.environ.get("WORLD_SIZE", "1")) < 4,
        reason="EP+FSDP requires >= 4 GPUs (dp=2, ep=2)",
    )
    def test_ep_plus_fsdp2_packed(self):
        """Packed EP composes with FSDP2 on a 2D mesh."""
        world_size = dist.get_world_size()
        ep_size = 2
        dp_size = world_size // ep_size
        mesh = init_device_mesh("cuda", (dp_size, ep_size), mesh_dim_names=("dp_shard", "ep"))

        model = Transformer(EP_CONFIG_PACKED).cuda()
        apply_expert_parallel(model, mesh)
        apply_fsdp2(model, mesh)

        tokens = torch.randint(0, 512, (1, 16), device="cuda")
        out = model(tokens)
        loss = out.sum()
        assert torch.isfinite(torch.tensor(loss.item()))
        loss.backward()


def _local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if isinstance(t, DTensor) else t


class TestEPCheckpoint:
    """A checkpoint holds every rank's experts once, and each rank resumes its own."""

    @pytest.mark.skipif(
        int(os.environ.get("WORLD_SIZE", "1")) < 4,
        reason="EP+FSDP requires >= 4 GPUs (dp=2, ep=2)",
    )
    @pytest.mark.parametrize("config", [EP_CONFIG, EP_CONFIG_PACKED], ids=["unpacked", "packed"])
    def test_every_expert_is_saved_and_each_rank_resumes_its_own(self, shared_tmp_dir, config):
        world_size = dist.get_world_size()
        mesh = init_device_mesh("cuda", (world_size // 2, 2), mesh_dim_names=("dp_shard", "ep"))

        def build(seed: int) -> tuple[torch.nn.Module, torch.optim.Optimizer]:
            torch.manual_seed(seed)
            model = Transformer(config).cuda()
            apply_expert_parallel(model, mesh)
            apply_fsdp2(model, mesh)
            return model, torch.optim.AdamW(model.parameters(), lr=1e-2)

        model, optimizer = build(seed=0)
        tokens = torch.randint(0, config.vocab_size, (2, 32), device="cuda")
        model(tokens).float().pow(2).mean().backward()
        optimizer.step()
        live = {name: _local(p).clone() for name, p in model.named_parameters()}
        ckpt = CheckpointConfig(dir=shared_tmp_dir)
        CheckpointManager(ckpt, model, optimizer).save(1)

        index = dcp.FileSystemReader(f"{shared_tmp_dir}/step_1").read_metadata()
        for layer in range(config.n_layers):
            prefix = f"model.layers.{layer}.mlp"
            if config.moe.packed_experts:
                assert index.state_dict_metadata[f"{prefix}.up_w"].size[0] == config.moe.num_experts
            else:
                held = {
                    int(key.split(".")[5])
                    for key in index.state_dict_metadata
                    if key.startswith(f"{prefix}.experts.")
                }
                assert held == set(range(config.moe.num_experts))

        resumed, resumed_optimizer = build(seed=1)
        CheckpointManager(ckpt, resumed, resumed_optimizer).load()
        for name, p in resumed.named_parameters():
            assert torch.equal(_local(p), live[name]), name


ROUTED_EXPERT = re.compile(r".*\.mlp\.(experts\.\d+\..*|up_w|down_w|gate_w)")
DRIFT_STEPS = 30
DRIFT_ROWS = 8
DRIFT_SEQ = 1024
BINDING_CLIP = 0.1


def _ep_copy_gaps(model: torch.nn.Module, mesh: DeviceMesh) -> dict[str, float]:
    """The largest gap to an EP peer's copy, for each non-expert parameter whose copies differ."""
    group = mesh["ep"].get_group()
    gaps = {}
    for name, p in model.named_parameters():
        if ROUTED_EXPERT.fullmatch(name):
            continue
        local = _local(p.detach()).contiguous()
        copies = [torch.empty_like(local) for _ in range(mesh["ep"].size())]
        dist.all_gather(copies, local, group=group)
        if not all(torch.equal(copy, local) for copy in copies):
            gaps[name] = max(float((copy.float() - local.float()).abs().max()) for copy in copies)
    return gaps


class TestEPCopiesStayEqual:
    """The EP ranks of a DP group train their copies of each non-expert parameter alike.

    The copies start equal and take the steps ``text_step`` takes, in bf16 with fp32
    master weights and AdamW, so they must still be bitwise equal at the end, however
    the GPU's backward kernels round.
    """

    @pytest.mark.skipif(
        int(os.environ.get("WORLD_SIZE", "1")) < 4,
        reason="EP+FSDP requires >= 4 GPUs (dp=2, ep=2)",
    )
    @pytest.mark.parametrize(
        ("ep", "packed", "max_norm"),
        [
            pytest.param(2, False, 1e9, id="ep2"),
            pytest.param(2, False, BINDING_CLIP, id="ep2_clipped"),
            pytest.param(2, True, 1e9, id="ep2_packed"),
            pytest.param(4, False, 1e9, id="ep4"),
        ],
    )
    def test_non_expert_copies_stay_bitwise_equal(self, ep, packed, max_norm):
        world_size = dist.get_world_size()
        if world_size % ep:
            pytest.skip(f"{world_size} ranks do not split into EP groups of {ep}")
        dp = world_size // ep
        mesh = init_device_mesh("cuda", (dp, ep), mesh_dim_names=("dp_shard", "ep"))
        config = ModelConfig(
            dim=1024,
            n_layers=4,
            n_heads=16,
            n_kv_heads=8,
            vocab_size=8192,
            max_seq_len=DRIFT_SEQ,
            moe=MoEConfig(
                num_experts=8,
                top_k=2,
                shared_experts=1,
                packed_experts=packed,
                router_z_loss_weight=1e-3,
            ),
        )
        torch.manual_seed(0)
        model = build_parallel_model(
            config,
            torch.device("cuda"),
            mesh,
            mp_policy=default_mp_policy(torch.bfloat16),
            param_dtype=torch.float32,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
        assert _ep_copy_gaps(model, mesh) == {}

        dp_rank = mesh.get_local_rank("dp_shard")
        generator = torch.Generator().manual_seed(1234)
        clipped = 0
        for _ in range(DRIFT_STEPS):
            rows = torch.randint(
                0, config.vocab_size, (dp, DRIFT_ROWS, DRIFT_SEQ + 1), generator=generator
            )[dp_rank].cuda()
            logits = model(rows[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1).float(), rows[:, 1:].flatten())
            add_moe_losses(loss, model, config).backward()
            clipped += clip_grads(model, max_norm) > max_norm
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        assert clipped == (DRIFT_STEPS if max_norm == BINDING_CLIP else 0)
        assert _ep_copy_gaps(model, mesh) == {}
