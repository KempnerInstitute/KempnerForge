"""Unit tests for distributed seed coverage.

Cold-start seeding must cover the same four RNGs captured on checkpoint
(Python random, NumPy, torch CPU, torch CUDA) so that cold-start runs
have the same reproducibility guarantees as warm-resumed runs. One process
starts and is seeded on a machine without CUDA too; several are refused there.
"""

from __future__ import annotations

import inspect
import json
import os
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from kempnerforge.distributed.setup import _resumed_seed, _set_seed, reseed_for_resumed_step
from tests.gloo_ranks import spawn


def test_set_seed_seeds_all_four_generators():
    """_set_seed must make Python random, NumPy, and torch CPU deterministic."""
    _set_seed(42)
    py_a = [random.random() for _ in range(4)]
    np_a = np.random.rand(4).tolist()
    torch_cpu_a = torch.randn(4).tolist()

    _set_seed(42)
    py_b = [random.random() for _ in range(4)]
    np_b = np.random.rand(4).tolist()
    torch_cpu_b = torch.randn(4).tolist()

    assert py_a == py_b, "Python random.random() is not deterministic — random.seed not called"
    assert np_a == np_b, "np.random.rand() is not deterministic — np.random.seed not called"
    assert torch_cpu_a == torch_cpu_b, (
        "torch.randn() is not deterministic — torch.manual_seed broken"
    )


def _draws() -> tuple[float, float, float]:
    """One draw from Python's, NumPy's and torch's CPU generator."""
    return random.random(), float(np.random.rand()), float(torch.rand(()))


def test_a_resumed_seed_is_fixed_by_the_seed_and_the_step_and_leaves_room_for_a_stage():
    """The seed of a resume that restored no RNG state depends on the run's seed and the
    step alone, as the pinned values show for any process, differs from the run's seed and
    between nearby steps and seeds, and stays below 2**31, so a pipeline stage added to it
    stays within NumPy's 2**32 bound."""
    assert _resumed_seed(42, 150) == 149084424
    assert _resumed_seed(42, 3) == 1285675614
    seeds = [_resumed_seed(42, step) for step in range(1, 500)]
    assert all(0 <= seed < 2**31 for seed in seeds)
    assert len(set(seeds)) == len(seeds)
    assert 42 not in seeds
    assert _resumed_seed(43, 150) != _resumed_seed(42, 150)


def test_reseed_for_resumed_step_seeds_the_four_generators_from_the_resumed_seed(monkeypatch):
    """As _set_seed seeds them from the resumed seed, with the stage added, and not as the
    run's start seeds them; every CUDA device takes the same seed."""
    cuda_seeds: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", cuda_seeds.append)
    reseed_for_resumed_step(42, 150, pp_rank=1)
    assert cuda_seeds and set(cuda_seeds) == {149084424 + 1}
    resumed = _draws()
    _set_seed(_resumed_seed(42, 150), pp_rank=1)
    expected = _draws()
    _set_seed(42, pp_rank=1)
    started = _draws()
    assert resumed == expected
    assert all(a != b for a, b in zip(resumed, started, strict=True))


def test_set_seed_varies_with_pp_rank():
    """Different PP stages must get different seeds (for per-stage dropout variation)."""
    _set_seed(42, pp_rank=0)
    py_stage0 = [random.random() for _ in range(4)]

    _set_seed(42, pp_rank=1)
    py_stage1 = [random.random() for _ in range(4)]

    assert py_stage0 != py_stage1, "PP rank offset not applied to seed"


class _Mesh:
    """The parts of a DeviceMesh ``init_distributed`` reads, for one pipeline stage."""

    mesh_dim_names = ("pp", "dp_shard")

    def __init__(self, pp_rank: int) -> None:
        self.pp_rank = pp_rank

    def __getitem__(self, name: str) -> _Mesh:
        return self

    def get_local_rank(self) -> int:
        return self.pp_rank


def _draws_after_init(monkeypatch: pytest.MonkeyPatch, rank: int, pp_rank: int) -> list[float]:
    """Python ``random``'s first draws after ``init_distributed`` as ``rank`` of 4 on a stage.

    Several processes need CUDA, so the ranks see it, with ``set_device`` stubbed.
    """
    from kempnerforge.config.schema import DistributedConfig
    from kempnerforge.distributed import setup

    monkeypatch.setattr(setup, "get_world_info", lambda: (rank, rank % 2, 4))
    monkeypatch.setattr(setup, "_set_nccl_env", lambda: None)
    monkeypatch.setattr(setup.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(setup.dist, "get_backend", lambda group=None: "gloo")
    monkeypatch.setattr(setup.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(setup.torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(setup, "init_device_mesh", lambda **kwargs: _Mesh(pp_rank))
    monkeypatch.setattr(setup, "_barrier_with_timeout", lambda seconds, reason: None)
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "29500")
    setup.init_distributed(DistributedConfig(pp=2), seed=42)
    return [random.random() for _ in range(4)]


def test_set_seed_same_across_dp_ranks(monkeypatch):
    """DP replicas must share the seed so dropout masks agree (within a PP stage).

    ``init_distributed`` seeds global ranks 0 and 1, the two data-parallel replicas
    of stage 0, alike, and rank 2 on stage 1 otherwise: the seed takes the stage
    and never the global rank.
    """
    assert "rank" not in inspect.signature(_set_seed).parameters
    stage0_rank0 = _draws_after_init(monkeypatch, rank=0, pp_rank=0)
    stage0_rank1 = _draws_after_init(monkeypatch, rank=1, pp_rank=0)
    stage1_rank2 = _draws_after_init(monkeypatch, rank=2, pp_rank=1)

    assert stage0_rank0 == stage0_rank1, (
        "Same PP stage across DP replicas must produce the same Python random sequence"
    )
    assert stage0_rank0 != stage1_rank2


def test_a_single_process_is_seeded_as_pipeline_stage_zero(monkeypatch):
    """With one process, ``init_distributed`` seeds as every rank of stage 0 does."""
    from kempnerforge.config.schema import DistributedConfig
    from kempnerforge.distributed import setup

    stage0 = _draws_after_init(monkeypatch, rank=0, pp_rank=0)
    monkeypatch.setattr(setup, "get_world_info", lambda: (0, 0, 1))

    assert setup.init_distributed(DistributedConfig(), seed=42) is None
    assert [random.random() for _ in range(4)] == stage0


def _draw_each() -> list[float]:
    """The next draw of Python ``random``, NumPy and torch on CPU."""
    return [random.random(), float(np.random.random()), float(torch.rand(()))]


def _start_alone(rank: int, world: int, port: int, out: str) -> None:
    """One process: whether it sees CUDA, whether ``init_distributed`` built a mesh, and the
    draws after it, written to ``out``."""
    from kempnerforge.config.schema import DistributedConfig
    from kempnerforge.distributed import setup

    os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1")
    mesh = setup.init_distributed(DistributedConfig(), seed=42)
    report = {"cuda": torch.cuda.is_available(), "mesh": mesh is not None, "draws": _draw_each()}
    Path(out).write_text(json.dumps(report))


def test_one_process_starts_on_a_machine_without_cuda(monkeypatch, tmp_path):
    """With CUDA hidden and ``set_device`` not stubbed, one process gets no mesh and is
    seeded as pipeline stage 0. It runs in a child that sees no GPU, so this holds on GPU
    hosts too. The expected draws are taken before the environment hides CUDA, since torch
    keeps the device count it first sees for the rest of the test process."""
    _set_seed(42, pp_rank=0)
    expected = _draw_each()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    out = tmp_path / "alone.json"
    spawn(_start_alone, 1, str(out))

    assert json.loads(out.read_text()) == {"cuda": False, "mesh": False, "draws": expected}


def test_several_processes_without_cuda_are_refused_before_any_setup(monkeypatch):
    """Each process would select the GPU of its local rank, so ``init_distributed`` refuses
    them before it touches the environment or starts a process group. The message names the
    variables that set the process count, for a process that ``SLURM_NTASKS`` counts as one
    of several inside an allocation."""
    from kempnerforge.config.schema import DistributedConfig
    from kempnerforge.distributed import setup

    def set_up(*args, **kwargs) -> None:
        pytest.fail("init_distributed set something up for several processes without CUDA")

    monkeypatch.setattr(setup, "get_world_info", lambda: (1, 1, 4))
    monkeypatch.setattr(setup.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(setup.torch.cuda, "set_device", set_up)
    monkeypatch.setattr(setup, "_set_nccl_env", set_up)
    monkeypatch.setattr(setup.dist, "init_process_group", set_up)
    monkeypatch.setattr(setup, "init_device_mesh", set_up)

    with pytest.raises(RuntimeError, match="4 processes need a CUDA GPU each") as refused:
        setup.init_distributed(DistributedConfig(), seed=42)
    assert str(refused.value).endswith(
        "Run one process to train on CPU (WORLD_SIZE, or SLURM_NTASKS when it is unset, gives "
        "the number of processes)."
    )


def test_set_seed_matches_checkpoint_coverage():
    """Cold-start seeding must cover the same four RNGs the checkpoint path captures.

    The checkpoint.state module captures {python, numpy, torch_cpu, torch_cuda}.
    _set_seed should seed at least the three of those that are always present
    (torch_cuda is conditional on availability).
    """
    from kempnerforge.checkpoint.state import get_rng_state

    _set_seed(7)
    state_a = get_rng_state()

    _set_seed(7)
    state_b = get_rng_state()

    assert state_a["python"] == state_b["python"]
    np_a = state_a["numpy"]
    np_b = state_b["numpy"]
    assert np_a[0] == np_b[0]
    assert (np_a[1] == np_b[1]).all()
    assert torch.equal(state_a["torch_cpu"], state_b["torch_cpu"])
