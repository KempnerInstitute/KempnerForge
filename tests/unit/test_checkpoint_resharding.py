"""Checkpoints loaded on another world size or parallel layout than the one that saved them.

DCP reshards model and optimizer state on load. A small Transformer trains on one CPU gloo
mesh and saves; a new run on a mesh of another world size or layout resumes it as auto-resume
does, with ``checkpoint.ignore_rank_state_mismatch`` for the per-rank state, and holds every
weight, every optimizer state tensor and every param group setting exactly as saved, then
trains the next step as the saving run did. The saving run gives each param group a learning
rate of its own, which only a load of the saved groups restores. A checkpoint loads only into
the MoE expert layout that saved it.

Starting the ranks costs far more than the runs, so each case starts its ranks once: the saving
run's ranks join a group of their own and leave it, and the resuming run's ranks then join a
new group, with a mesh, model, optimizer and checkpoint manager of their own, and read only
what the save wrote. Each rank is one process for both runs, so a resuming rank below the
saving run's world size resumes in the process that saved: every resuming rank does in the
4-to-2 and 4-to-4 cases, and only the 2-to-4 cases resume on ranks, 2 and 3, that never saved.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor

from kempnerforge.checkpoint.manager import CheckpointManager
from kempnerforge.config.checkpoint import CheckpointConfig
from kempnerforge.config.job import JobConfig
from kempnerforge.config.model import ModelConfig, MoEConfig
from kempnerforge.config.optimizer import OptimizerConfig
from kempnerforge.config.training import TrainConfig
from kempnerforge.distributed.parallel import build_parallel_model
from kempnerforge.distributed.utils import get_dp_info
from kempnerforge.model.transformer import Transformer
from kempnerforge.training.entry import build_checkpoint_manager, restore_checkpoint
from kempnerforge.training.optimizer import build_optimizer
from kempnerforge.training.runtime import RuntimeContext
from tests.gloo_ranks import gloo_group, spawn

MODEL = ModelConfig(dim=32, n_layers=2, n_heads=4, vocab_size=64, max_seq_len=16)
FP32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
ROWS = 8
SEQ = 16
STEPS = 2
TOKENS = STEPS * ROWS * SEQ
LAYOUTS: dict[str, tuple[tuple[str, ...], tuple[int, ...]]] = {
    "dp_shard4": (("dp_shard",), (4,)),
    "dp_shard2": (("dp_shard",), (2,)),
    "dp_shard2_tp2": (("dp_shard", "tp"), (2, 2)),
    "hsdp2x2": (("dp_replicate", "dp_shard"), (2, 2)),
}
CASES = [
    ("dp_shard4", "dp_shard2"),
    ("dp_shard2", "dp_shard4"),
    ("dp_shard2_tp2", "dp_shard2"),
    ("dp_shard2", "hsdp2x2"),
    ("hsdp2x2", "dp_shard2_tp2"),
]


def _world(layout: str) -> int:
    return math.prod(LAYOUTS[layout][1])


def _run(
    rank: int, world: int, layout: str, ckpt_dir: str, seed: int
) -> tuple[DeviceMesh, JobConfig, torch.nn.Module, torch.optim.Optimizer, CheckpointManager]:
    """A run on ``layout``'s mesh, its model and optimizer built as training builds them."""
    names, sizes = LAYOUTS[layout]
    mesh = init_device_mesh("cpu", sizes, mesh_dim_names=names)
    config = JobConfig(
        model=MODEL,
        train=TrainConfig(batch_size=1, seq_len=SEQ),
        optimizer=OptimizerConfig(lr=1e-2, fused=False),
        checkpoint=CheckpointConfig(dir=ckpt_dir, ignore_rank_state_mismatch=True),
    )
    runtime = RuntimeContext(
        rank=rank, local_rank=rank, world_size=world, device=torch.device("cpu"), device_mesh=mesh
    )
    torch.manual_seed(seed)
    model = build_parallel_model(
        MODEL, torch.device("cpu"), mesh, mp_policy=FP32, param_dtype=torch.float32
    )
    optimizer = build_optimizer(model, config.optimizer)
    manager = build_checkpoint_manager(config, runtime, model, optimizer, None)
    return mesh, config, model, optimizer, manager


def _train_step(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer, mesh: DeviceMesh, step: int
) -> float:
    """Train on this rank's data-parallel rows of ``step``'s global batch; return its mean loss.

    Every layout splits the same global batch into equal parts, one per data-parallel rank, so
    each takes the same step up to the order of its sums.
    """
    generator = torch.Generator().manual_seed(step)
    batch = torch.randint(0, MODEL.vocab_size, (ROWS, SEQ + 1), generator=generator)
    dp_rank, dp_size = get_dp_info(mesh)
    rows = batch.chunk(dp_size)[dp_rank]
    logits = model(rows[:, :-1])
    loss = F.cross_entropy(logits.flatten(0, 1).float(), rows[:, 1:].flatten())
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    total = loss.detach().clone()
    dist.all_reduce(total)
    return total.item() / dist.get_world_size()


def _full(value: torch.Tensor) -> torch.Tensor:
    return value.full_tensor() if isinstance(value, DTensor) else value.detach().clone()


def _weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: _full(param) for name, param in model.named_parameters()}


def _state(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    """Every weight and optimizer state tensor whole, by parameter name, and each group's
    settings."""
    names = {param: name for name, param in model.named_parameters()}
    return {
        "weights": _weights(model),
        "optimizer": {
            names[param]: {key: _full(value) for key, value in state.items()}
            for param, state in optimizer.state.items()
        },
        "groups": [
            {key: value for key, value in group.items() if key != "params"}
            for group in optimizer.param_groups
        ],
    }


def _set_group_rates(optimizer: torch.optim.Optimizer) -> None:
    """Give each param group a learning rate of its own, unlike the config's single rate that
    a run built from the config starts every group at."""
    for index, group in enumerate(optimizer.param_groups):
        group["lr"] = 2e-2 + 1e-2 * index


def _layout_of(mesh: DeviceMesh) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """The dimension names and sizes of ``mesh``, as ``LAYOUTS`` gives them."""
    return tuple(mesh.mesh_dim_names or ()), tuple(mesh.shape)


def _save(rank: int, port: int, layout: str, root: str) -> None:
    """Train ``STEPS`` steps on ``layout``, each param group at a rate of its own, and save,
    then record the run's world and mesh, the state saved and the loss and weights of one more
    step."""
    world = _world(layout)
    with gloo_group(rank, world, port, name="save"):
        mesh, _, model, optimizer, manager = _run(rank, world, layout, f"{root}/ckpt", 0)
        _set_group_rates(optimizer)
        for step in range(1, STEPS + 1):
            _train_step(model, optimizer, mesh, step)
        manager.save(STEPS, tokens_seen=TOKENS)
        saved = _state(model, optimizer)
        loss = _train_step(model, optimizer, mesh, STEPS + 1)
        record = {
            "run": (dist.get_world_size(), _layout_of(mesh)),
            "saved": saved,
            "loss": loss,
            "after": _weights(model),
        }
        if rank == 0:
            torch.save(record, Path(root) / "saved.pt")


def _resume(rank: int, port: int, layout: str, root: str) -> None:
    """Resume the checkpoint on ``layout`` as training does; record the run's world and mesh,
    what loaded and one more step."""
    world = _world(layout)
    with gloo_group(rank, world, port, name="resume"):
        mesh, config, model, optimizer, manager = _run(rank, world, layout, f"{root}/ckpt", 1)
        resumed = restore_checkpoint(config, model, None, manager)
        loaded = _state(model, optimizer)
        loss = _train_step(model, optimizer, mesh, STEPS + 1)
        record = {
            "run": (dist.get_world_size(), _layout_of(mesh)),
            "resumed": resumed,
            "loaded": loaded,
            "loss": loss,
            "after": _weights(model),
        }
        if rank == 0:
            torch.save(record, Path(root) / "resumed.pt")


def _save_then_resume(
    rank: int, world: int, port: int, saved_as: str, loaded_as: str, root: str
) -> None:
    """Save on the ranks of ``saved_as``, then resume on those of ``loaded_as`` as a new run.

    Each run joins its group by name, since a rank outside the saving run has joined no group
    before the resuming run's.
    """
    if rank < _world(saved_as):
        _save(rank, port, saved_as, root)
    if rank < _world(loaded_as):
        _resume(rank, port, loaded_as, root)


def _assert_same(loaded: dict, saved: dict, what: str) -> None:
    assert loaded.keys() == saved.keys(), what
    for key, value in saved.items():
        if isinstance(value, dict):
            _assert_same(loaded[key], value, f"{what}[{key}]")
        else:
            assert torch.equal(loaded[key], value), f"{what}[{key}]"


class TestLoadOnAnotherLayout:
    @pytest.mark.parametrize(
        ("saved_as", "loaded_as"), CASES, ids=[f"{saved}-to-{loaded}" for saved, loaded in CASES]
    )
    def test_the_state_loads_exactly_and_training_continues(self, tmp_path, saved_as, loaded_as):
        world = max(_world(saved_as), _world(loaded_as))
        spawn(_save_then_resume, world, saved_as, loaded_as, str(tmp_path))
        reference = torch.load(tmp_path / "saved.pt", weights_only=False)
        resumed = torch.load(tmp_path / "resumed.pt", weights_only=False)

        assert reference["run"] == (_world(saved_as), LAYOUTS[saved_as])
        assert resumed["run"] == (_world(loaded_as), LAYOUTS[loaded_as])
        assert resumed["resumed"] == (STEPS, TOKENS)
        _assert_same(resumed["loaded"]["weights"], reference["saved"]["weights"], "weights")
        _assert_same(resumed["loaded"]["optimizer"], reference["saved"]["optimizer"], "optimizer")
        assert resumed["loaded"]["groups"] == reference["saved"]["groups"]
        torch.testing.assert_close(resumed["loss"], reference["loss"], rtol=1e-6, atol=0.0)
        for name, weight in reference["after"].items():
            torch.testing.assert_close(resumed["after"][name], weight, msg=name)


MOE = ModelConfig(
    dim=16,
    n_layers=2,
    n_heads=2,
    vocab_size=32,
    max_seq_len=16,
    moe=MoEConfig(num_experts=4, top_k=2),
)


def _moe_run(
    ckpt_dir: Path, packed: bool, seed: int
) -> tuple[torch.nn.Module, torch.optim.Optimizer, CheckpointManager]:
    torch.manual_seed(seed)
    model = Transformer(replace(MOE, moe=replace(MOE.moe, packed_experts=packed)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    manager = CheckpointManager(CheckpointConfig(dir=str(ckpt_dir)), model, optimizer)
    return model, optimizer, manager


class TestExpertLayouts:
    @pytest.mark.parametrize("packed", [True, False], ids=["packed", "unpacked"])
    def test_a_checkpoint_loads_only_into_the_expert_layout_that_saved_it(self, tmp_path, packed):
        """Packed and unpacked experts have other names, so the load refuses the other layout
        before it reads a tensor, naming the setting the checkpoint was saved with."""
        model, optimizer, manager = _moe_run(tmp_path, packed, seed=0)
        model(torch.randint(0, MOE.vocab_size, (2, 8))).sum().backward()
        optimizer.step()
        manager.save(1)

        other, _, other_manager = _moe_run(tmp_path, not packed, seed=1)
        before = {name: value.clone() for name, value in other.state_dict().items()}
        expected = rf"saved with model\.moe.packed_experts = {str(packed).lower()}"
        with pytest.raises(ValueError, match=expected):
            other_manager.load()
        for name, value in other.state_dict().items():
            assert torch.equal(value, before[name]), name

        same, _, same_manager = _moe_run(tmp_path, packed, seed=1)
        assert same_manager.load()[0] == 1
        for name, value in model.state_dict().items():
            assert torch.equal(same.state_dict()[name], value), name
