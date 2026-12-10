"""Checkpoint saves across gloo ranks on CPU: under pipeline parallelism, and when a rank fails."""

from __future__ import annotations

import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.filesystem import FileSystemReader, FileSystemWriter
from torch.distributed.checkpoint.staging import DefaultStager
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor

from kempnerforge.checkpoint import manager as manager_module
from kempnerforge.config.checkpoint import AsyncCheckpointMode, CheckpointConfig
from kempnerforge.config.job import JobConfig
from kempnerforge.config.model import ModelConfig, MoEConfig
from kempnerforge.config.training import TrainConfig
from kempnerforge.distributed.parallel import apply_fsdp2
from kempnerforge.distributed.pipeline_parallel import build_stage_module
from kempnerforge.distributed.tensor_parallel import apply_tensor_parallel
from kempnerforge.model.transformer import Transformer
from kempnerforge.training.entry import build_checkpoint_manager, restore_checkpoint
from kempnerforge.training.runtime import PipelineBundle, RuntimeContext
from tests.gloo_ranks import (
    gloo_group,
    mark,
    run_to_outcomes,
    spawn,
    wait_for_outcome,
    write_outcome,
)

MODEL = ModelConfig(dim=32, n_layers=4, n_heads=4, vocab_size=64, max_seq_len=16)
STEP = 3
TOKENS = 96
AGREEMENT_TIMEOUT_S = 5


def _stage_members(rank: int, shape: tuple[int, ...], names: tuple[str, ...]) -> list[int]:
    """The ranks that share ``rank``'s ``pp`` coordinate in a row-major mesh of ``shape``."""
    pp_stride = math.prod(shape[names.index("pp") + 1 :])
    pp_size = shape[names.index("pp")]

    def stage(r: int) -> int:
        return r // pp_stride % pp_size

    return [r for r in range(math.prod(shape)) if stage(r) == stage(rank)]


def _stage(mesh: DeviceMesh, seed: int) -> torch.nn.Module:
    """This rank's pipeline stage (the model, without ``pp``), parallelized like ``build_model``."""
    torch.manual_seed(seed)
    names = mesh.mesh_dim_names or ()
    if "pp" in names:
        stage = build_stage_module(MODEL, mesh.get_local_rank("pp"), mesh["pp"].size())
    else:
        stage = Transformer(MODEL)
    if "tp" in names:
        apply_tensor_parallel(stage, mesh)
    fp32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
    apply_fsdp2(stage, mesh, mp_policy=fp32)
    return stage


def _stepped_optimizer(stage: torch.nn.Module) -> torch.optim.Optimizer:
    """AdamW after one step, so it holds moments to save."""
    optimizer = torch.optim.AdamW(stage.parameters(), lr=0.1)
    for p in stage.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    return optimizer


def _local(value: Any) -> Any:
    return value.to_local() if isinstance(value, DTensor) else value


def _assert_same(actual: Any, expected: Any) -> None:
    """Equal state, compared shard by shard, since both sides share one layout."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            _assert_same(actual[key], value)
    elif isinstance(expected, torch.Tensor):
        assert type(actual) is type(expected)
        assert torch.equal(_local(actual), _local(expected))
    else:
        assert actual == expected


def _job(
    rank: int, world: int, mesh: DeviceMesh, ckpt_dir: str, async_mode: AsyncCheckpointMode
) -> tuple[JobConfig, RuntimeContext, PipelineBundle | None]:
    """The config, runtime and pipeline ``build_checkpoint_manager`` takes on this rank."""
    config = JobConfig(
        model=MODEL,
        train=TrainConfig(batch_size=1, seq_len=16),
        checkpoint=CheckpointConfig(dir=ckpt_dir, async_mode=async_mode),
    )
    runtime = RuntimeContext(
        rank=rank,
        local_rank=rank,
        world_size=world,
        device=torch.device("cpu"),
        device_mesh=mesh,
    )
    if "pp" not in (mesh.mesh_dim_names or ()):
        return config, runtime, None
    pipeline = PipelineBundle(rank=mesh.get_local_rank("pp"), size=mesh["pp"].size(), schedule=None)
    return config, runtime, pipeline


def _check_save_and_resume(
    rank: int,
    world: int,
    port: int,
    shape: tuple[int, ...],
    names: tuple[str, ...],
    ckpt_dir: str,
    async_mode: AsyncCheckpointMode,
) -> None:
    """Save every stage through ``build_checkpoint_manager``, then resume a fresh model from it.

    Every rank records the step it resumed, which the loop reads to skip saving step 0 again.
    """
    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", shape, mesh_dim_names=names)
        pp_size = mesh["pp"].size()
        config, runtime, pipeline = _job(rank, world, mesh, ckpt_dir, async_mode)

        saved = _stage(mesh, seed=0)
        saved_optimizer = _stepped_optimizer(saved)
        manager = build_checkpoint_manager(config, runtime, saved, saved_optimizer, pipeline)
        manager.save(STEP, tokens_seen=TOKENS)
        manager.wait()

        step_dir = Path(ckpt_dir) / f"step_{STEP}"
        stage_dirs = sorted(d.name for d in step_dir.iterdir() if d.is_dir())
        assert stage_dirs == [f"pp{k}" for k in range(pp_size)], f"stage dirs: {stage_dirs}"
        missing = [name for name in stage_dirs if not (step_dir / name / ".metadata").is_file()]
        assert not missing, f"no .metadata in {missing}"
        assert dist.get_process_group_ranks(manager._process_group) == _stage_members(
            rank, shape, names
        )

        resumed = _stage(mesh, seed=1)
        resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.1)
        assert any(
            not torch.equal(_local(a), _local(b))
            for a, b in zip(resumed.state_dict().values(), saved.state_dict().values(), strict=True)
        )
        resume_manager = build_checkpoint_manager(
            config, runtime, resumed, resumed_optimizer, pipeline
        )
        assert restore_checkpoint(config, resumed, None, resume_manager) == (STEP, TOKENS)
        assert resume_manager.resumed_step == STEP
        _assert_same(resumed.state_dict(), saved.state_dict())
        _assert_same(resumed_optimizer.state_dict()["state"], saved_optimizer.state_dict()["state"])


class _LateWrite:
    """A blocking checkpoint write that starts ``delay`` seconds late, as on a slow stage."""

    def __init__(self, delay: float) -> None:
        self.delay = delay

    def save(self, state_dict: dict, checkpoint_id: str, process_group: Any = None) -> None:
        time.sleep(self.delay)
        dcp.save(state_dict, checkpoint_id=checkpoint_id, process_group=process_group)

    def wait(self) -> None:
        return None


class _LateFlush:
    """An async checkpoint write whose background flush starts ``delay`` seconds late."""

    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future: Future | None = None

    def save(self, state_dict: dict, checkpoint_id: str, process_group: Any = None) -> None:
        self.wait()
        self.future = self.pool.submit(self._write, state_dict, checkpoint_id, process_group)

    def _write(self, state_dict: dict, checkpoint_id: str, process_group: Any) -> None:
        time.sleep(self.delay)
        dcp.save(state_dict, checkpoint_id=checkpoint_id, process_group=process_group)

    def wait(self) -> None:
        if self.future is not None:
            self.future.result()
            self.future = None


def _check_latest_waits_for_every_stage(
    rank: int, world: int, port: int, ckpt_dir: str, async_mode: AsyncCheckpointMode
) -> None:
    """The last stage writes late; rank 0 commits ``latest`` only once every stage has saved."""
    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("pp",))
        config, runtime, pipeline = _job(rank, world, mesh, ckpt_dir, async_mode)
        stage = _stage(mesh, seed=0)
        manager = build_checkpoint_manager(
            config, runtime, stage, _stepped_optimizer(stage), pipeline
        )
        if rank == world - 1:
            sync = async_mode == AsyncCheckpointMode.disabled
            manager._async_ckpt = _LateWrite(2.0) if sync else _LateFlush(2.0)
        complete_at_commit: dict[int, list[str]] = {}
        commit = manager._commit_latest

        def recording_commit(step: int, step_dir: Path) -> None:
            complete_at_commit[step] = sorted(
                d.name for d in step_dir.iterdir() if (d / ".metadata").is_file()
            )
            commit(step, step_dir)

        manager._commit_latest = recording_commit
        manager.save(STEP, tokens_seen=TOKENS)
        manager.wait()
        if rank == 0:
            expected = {STEP: [f"pp{k}" for k in range(world)]}
            assert complete_at_commit == expected, f"stages saved at commit: {complete_at_commit}"
            assert (Path(ckpt_dir) / "latest").resolve().name == f"step_{STEP}"


def _no_space_left(*args: Any, **kwargs: Any) -> Any:
    raise OSError(28, "No space left on device")


def _fail_part(rank: int, world: int, failing: str) -> None:
    """Make one rank's part of the save fail, as named by ``failing``.

    ``"shards"`` is the DCP write of the last rank, ``"staging"`` the copy of its state that an
    async save takes before that write starts, ``"metadata"`` the ``metadata.json`` that rank 0
    alone writes, and ``"pruning"`` rank 0's removal of old checkpoints once ``latest`` has moved.
    ``"mkdir"`` is the last rank's creation of the step directory, and ``"state_dict"`` its build
    of the model state, both before any rank writes.
    """
    if failing == "mkdir" and rank == world - 1:
        mkdir = Path.mkdir

        def mkdir_but_the_step(path: Path, *args: Any, **kwargs: Any) -> None:
            if path.name.startswith("step_"):
                _no_space_left()
            mkdir(path, *args, **kwargs)

        Path.mkdir = mkdir_but_the_step
    if failing == "state_dict" and rank == world - 1:
        manager_module.get_model_state_dict = _no_space_left
    if failing == "shards" and rank == world - 1:
        FileSystemWriter.write_data = _no_space_left
    if failing == "staging" and rank == world - 1:
        DefaultStager.stage = _no_space_left
    if failing == "pruning" and rank == 0:
        manager_module.CheckpointManager._cleanup = _no_space_left
    if failing == "metadata" and rank == 0:
        replace_file = manager_module._replace_file

        def replace_all_but_metadata(path: Path, text: str) -> None:
            if path.name == "metadata.json":
                _no_space_left()
            replace_file(path, text)

        manager_module._replace_file = replace_all_but_metadata


def _check_a_failed_save(
    rank: int,
    world: int,
    port: int,
    shape: tuple[int, ...],
    names: tuple[str, ...],
    ckpt_dir: str,
    async_mode: AsyncCheckpointMode,
    failing: str,
    saved_first: bool,
    out_dir: str,
) -> None:
    """One rank's part of the save fails; write how ``save`` and ``wait`` end on this rank.

    With ``saved_first``, step 1 is saved before the part starts failing.
    """
    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", shape, mesh_dim_names=names)
        config, runtime, pipeline = _job(rank, world, mesh, ckpt_dir, async_mode)
        stage = _stage(mesh, seed=0)
        manager = build_checkpoint_manager(
            config, runtime, stage, _stepped_optimizer(stage), pipeline
        )
        if saved_first:
            manager.save(1, tokens_seen=TOKENS)
        _fail_part(rank, world, failing)
        mark(out_dir, rank)
        try:
            manager.save(STEP, tokens_seen=TOKENS)
            manager.wait()
            outcome = "returned"
        except BaseException as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


def _outcomes(
    tmp_path: Path,
    shape: tuple[int, ...],
    names: tuple[str, ...],
    async_mode: AsyncCheckpointMode,
    failing: str,
    saved_first: bool = False,
) -> dict[int, str]:
    """How ``save`` and ``wait`` ended on each rank of ``_check_a_failed_save``, by rank.

    Fails the test when a rank is still in ``save()`` or ``wait()`` 45 seconds after every rank
    entered the save; start-up and exit do not count against that.
    """
    args = (shape, names, str(tmp_path / "ckpt"), async_mode, failing, saved_first)
    part = f"save() or wait() with the {failing} failing"
    return run_to_outcomes(
        _check_a_failed_save, math.prod(shape), args, tmp_path / "outcomes", part=part, part_s=45
    )


def _check_a_save_whose_agreement_times_out(
    rank: int, world: int, port: int, ckpt_dir: str, out_dir: str
) -> None:
    """The last rank cannot create the step directory, and rank 0 starts its save only once the
    last rank has written its outcome, so the last rank's wait in the agreement before the write
    runs past the manager group's ``AGREEMENT_TIMEOUT_S`` first. Writes how ``save`` ended on
    this rank: a line for the error and one for each of its notes.
    """
    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp_shard",))
        config, runtime, pipeline = _job(rank, world, mesh, ckpt_dir, AsyncCheckpointMode.disabled)
        config.distributed.nccl_timeout_sec = AGREEMENT_TIMEOUT_S
        stage = _stage(mesh, seed=0)
        manager = build_checkpoint_manager(
            config, runtime, stage, _stepped_optimizer(stage), pipeline
        )
        _fail_part(rank, world, "mkdir")
        mark(out_dir, rank)
        if rank == 0:
            wait_for_outcome(out_dir, world - 1)
        try:
            manager.save(STEP, tokens_seen=TOKENS)
            outcome = "returned"
        except BaseException as e:
            outcome = "\n".join([f"{type(e).__name__}: {e}", *getattr(e, "__notes__", ())])
        write_outcome(out_dir, rank, outcome)


def _assert_every_rank_raised(outcomes: dict[int, str], failed: list[int]) -> None:
    """The ranks in ``failed`` raised the failure itself, every other rank an error naming them."""
    for rank, outcome in outcomes.items():
        if rank in failed:
            assert "No space left on device" in outcome, f"rank {rank}: {outcome}"
        else:
            expected = f"RuntimeError: Checkpoint save failed on ranks {failed}"
            assert outcome == expected, f"rank {rank}: {outcome}"


class TestPipelineCheckpointSaveAndResume:
    @pytest.mark.parametrize(
        ("shape", "names", "async_mode"),
        [
            ((4,), ("pp",), AsyncCheckpointMode.disabled),
            ((4,), ("pp",), AsyncCheckpointMode.async_),
            ((2, 2), ("pp", "dp_shard"), AsyncCheckpointMode.disabled),
            ((2, 1, 2), ("pp", "dp_shard", "tp"), AsyncCheckpointMode.disabled),
            ((2, 2, 2), ("pp", "dp_shard", "tp"), AsyncCheckpointMode.disabled),
            ((2, 2, 2), ("pp", "dp_replicate", "dp_shard"), AsyncCheckpointMode.disabled),
        ],
        ids=["pp4", "pp4-async", "pp2-fsdp2", "pp2-tp2", "pp2-fsdp2-tp2", "pp2-hsdp"],
    )
    def test_every_stage_writes_a_checkpoint_that_resumes(self, tmp_path, shape, names, async_mode):
        """Each ``pp{k}`` directory gets its own ``.metadata`` and restores its stage exactly."""
        world = math.prod(shape)
        spawn(_check_save_and_resume, world, shape, names, str(tmp_path / "ckpt"), async_mode)


def _check_resume_skips_a_step_one_stage_never_saved(
    rank: int, world: int, port: int, root: str
) -> None:
    """Both stages save step 5; only stage 0 writes step 10; latest is gone (#468)."""
    with gloo_group(rank, world, port):
        groups = [dist.new_group([r], backend="gloo") for r in range(world)]
        model = torch.nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        model.weight.grad = torch.ones_like(model.weight)
        optimizer.step()
        config = JobConfig(checkpoint=CheckpointConfig(dir=root))
        config.distributed.pp = world
        manager = manager_module.CheckpointManager(
            config.checkpoint, model, optimizer, process_group=groups[rank], pp_rank=rank
        )
        with torch.no_grad():
            model.weight.fill_(5)
        manager.save(5, tokens_seen=50)
        if rank == 0:
            step_10 = Path(root) / "step_10"
            with torch.no_grad():
                model.weight.fill_(10)
            dcp.save(
                {"model": model.state_dict()},
                checkpoint_id=str(step_10 / "pp0"),
                process_group=groups[0],
            )
            manager._write_train_state(step_10, 10, 100, None, None, None)
            (Path(root) / "latest").unlink()
        dist.barrier()
        with torch.no_grad():
            model.weight.fill_(-1)
        assert restore_checkpoint(config, model, None, manager) == (5, 50)
        assert model.weight.item() == 5.0


class TestResumeScanNeedsEveryStage:
    def test_every_stage_resumes_from_the_newest_step_they_all_saved(self, tmp_path):
        """Without latest, a step one stage never wrote is skipped, not split across stages."""
        spawn(_check_resume_skips_a_step_one_stage_never_saved, 2, str(tmp_path / "ckpt"))


class TestLatestWaitsForEveryStage:
    @pytest.mark.parametrize(
        "async_mode", [AsyncCheckpointMode.disabled, AsyncCheckpointMode.async_], ids=str
    )
    def test_latest_names_a_step_only_after_every_stage_saved_it(self, tmp_path, async_mode):
        """Committing (and pruning) on rank 0 waits for the slowest stage's ``.metadata``."""
        spawn(_check_latest_waits_for_every_stage, 2, str(tmp_path / "ckpt"), async_mode)


@pytest.mark.timeout(360)
class TestAFailedSaveFailsEveryRank:
    """Each case runs under ``run_to_outcomes``: 240 s to reach the save, 45 s in it and 60 s
    to exit. The 360 s timeout covers all three and the 5 s grace period for stopping the ranks,
    so under CI's shorter default a hung case still fails with its phase's message."""

    @pytest.mark.parametrize(
        ("shape", "names", "async_mode", "failing", "failed"),
        [
            ((2,), ("pp",), AsyncCheckpointMode.disabled, "shards", [1]),
            ((2,), ("pp",), AsyncCheckpointMode.async_, "shards", [1]),
            ((2, 2), ("pp", "dp_shard"), AsyncCheckpointMode.disabled, "shards", [2, 3]),
            ((2, 2), ("pp", "dp_shard"), AsyncCheckpointMode.async_, "shards", [2, 3]),
            ((2, 2), ("pp", "dp_shard"), AsyncCheckpointMode.async_, "staging", [3]),
            ((2,), ("pp",), AsyncCheckpointMode.disabled, "metadata", [0]),
            ((2,), ("dp_shard",), AsyncCheckpointMode.disabled, "metadata", [0]),
            ((2,), ("dp_shard",), AsyncCheckpointMode.async_, "metadata", [0]),
            ((2,), ("dp_shard",), AsyncCheckpointMode.async_, "shards", [0, 1]),
        ],
        ids=[
            "pp2-shards",
            "pp2-async-shards",
            "pp2-fsdp2-shards",
            "pp2-fsdp2-async-shards",
            "pp2-fsdp2-async-staging",
            "pp2-metadata",
            "fsdp2-metadata",
            "fsdp2-async-metadata",
            "fsdp2-async-shards",
        ],
    )
    def test_every_rank_raises_and_latest_stays_unset(
        self, tmp_path, shape, names, async_mode, failing, failed
    ):
        """No rank is left waiting for one whose part failed, and none moves ``latest``.

        The ranks in ``failed`` raise the failure itself: the rank whose part failed, and the
        other ranks DCP saves with. Every other rank raises a ``RuntimeError`` naming them.
        """
        outcomes = _outcomes(tmp_path, shape, names, async_mode, failing)
        _assert_every_rank_raised(outcomes, failed)
        assert not (tmp_path / "ckpt" / "latest").exists()

    def test_a_save_that_fails_to_stage_still_commits_the_one_before(self, tmp_path):
        """The last rank cannot stage the next async save after every rank flushed step 1.

        That save raises on every rank and is never committed; ``latest`` names step 1.
        """
        outcomes = _outcomes(
            tmp_path,
            (2, 2),
            ("pp", "dp_shard"),
            AsyncCheckpointMode.async_,
            "staging",
            saved_first=True,
        )
        _assert_every_rank_raised(outcomes, [3])
        assert (tmp_path / "ckpt" / "latest").resolve().name == "step_1"

    @pytest.mark.parametrize(
        ("shape", "names", "async_mode", "failing", "failed"),
        [
            ((2,), ("dp_shard",), AsyncCheckpointMode.disabled, "mkdir", [1]),
            ((2,), ("dp_shard",), AsyncCheckpointMode.async_, "mkdir", [1]),
            ((2,), ("dp_shard",), AsyncCheckpointMode.disabled, "state_dict", [1]),
            ((2,), ("dp_shard",), AsyncCheckpointMode.async_, "state_dict", [1]),
            ((2,), ("pp",), AsyncCheckpointMode.async_, "mkdir", [1]),
            ((2, 2), ("pp", "dp_shard"), AsyncCheckpointMode.disabled, "state_dict", [3]),
        ],
        ids=[
            "fsdp2-mkdir",
            "fsdp2-async-mkdir",
            "fsdp2-state-dict",
            "fsdp2-async-state-dict",
            "pp2-async-mkdir",
            "pp2-fsdp2-state-dict",
        ],
    )
    def test_a_failure_before_the_write_stops_every_rank_before_it(
        self, tmp_path, shape, names, async_mode, failing, failed
    ):
        """The last rank cannot create the step directory or build its state.

        Every rank raises at the agreement before the write, well within the 45 s the case
        gets, though the failed rank stays alive and in the group until every rank has left
        the save: it raises its own error, every other rank one naming it. No rank writes a
        file, so ``latest`` stays unset.
        """
        outcomes = _outcomes(tmp_path, shape, names, async_mode, failing)
        _assert_every_rank_raised(outcomes, failed)
        assert [p for p in (tmp_path / "ckpt").rglob("*") if p.is_file()] == []
        assert not (tmp_path / "ckpt" / "latest").is_symlink()

    def test_the_failed_rank_raises_its_own_error_when_the_agreement_times_out(self, tmp_path):
        """The last rank cannot create the step directory, and rank 0 enters the agreement
        before the write only once the last rank's wait in it has timed out. The last rank
        still raises its own error, with the agreement's failure in a note, and rank 0's error
        notes the save that could not be agreed. No rank writes a file."""
        outcomes = run_to_outcomes(
            _check_a_save_whose_agreement_times_out,
            2,
            (str(tmp_path / "ckpt"),),
            tmp_path / "outcomes",
            part="save() with rank 0 late to the agreement before the write",
            part_s=45,
        )
        assert outcomes[1].startswith(
            "OSError: [Errno 28] No space left on device\n"
            "Checkpoint save could not be agreed across ranks: "
        ), outcomes[1]
        assert outcomes[0].endswith(
            "\nCheckpoint save succeeded on this rank but could not be agreed across ranks"
        ), outcomes[0]
        assert [p for p in (tmp_path / "ckpt").rglob("*") if p.is_file()] == []

    @pytest.mark.parametrize(
        ("shape", "names", "async_mode"),
        [
            ((2,), ("pp",), AsyncCheckpointMode.disabled),
            ((2,), ("dp_shard",), AsyncCheckpointMode.async_),
        ],
        ids=["pp2", "fsdp2-async"],
    )
    def test_a_pruning_error_once_latest_moved_fails_no_rank(
        self, tmp_path, shape, names, async_mode
    ):
        """Rank 0 cannot prune after moving ``latest``; the committed save returns on every rank."""
        outcomes = _outcomes(tmp_path, shape, names, async_mode, "pruning")
        assert outcomes == {0: "returned", 1: "returned"}
        assert (tmp_path / "ckpt" / "latest").resolve().name == f"step_{STEP}"


def _check_a_failed_read(
    rank: int,
    world: int,
    port: int,
    shape: tuple[int, ...],
    names: tuple[str, ...],
    root: str,
    exclude: list[str] | None,
    cut: str,
    out_dir: str,
) -> None:
    """Every rank saves step 3, then the shards ``cut`` matches in it are cut to 64 bytes;
    write how restoring step 3 ends on this rank.

    Without ``exclude`` the run resumes; with it, a new run warm starts from step 3 through
    ``checkpoint.load_path``, leaving out what ``exclude`` names.
    """
    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", shape, mesh_dim_names=names)
        saved = Path(root) / "saved"
        config, runtime, pipeline = _job(
            rank, world, mesh, str(saved), AsyncCheckpointMode.disabled
        )
        stage = _stage(mesh, seed=0)
        build_checkpoint_manager(config, runtime, stage, _stepped_optimizer(stage), pipeline).save(
            STEP, tokens_seen=TOKENS
        )
        dist.barrier()
        if rank == 1:
            for shard in (saved / f"step_{STEP}").glob(cut):
                shard.write_bytes(shard.read_bytes()[:64])
        dist.barrier()
        if exclude is not None:
            config.checkpoint.dir = str(Path(root) / "warm")
            config.checkpoint.load_path = str(saved / f"step_{STEP}")
            config.checkpoint.exclude_from_loading = exclude
        resumed = _stage(mesh, seed=1)
        optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.1)
        manager = build_checkpoint_manager(config, runtime, resumed, optimizer, pipeline)
        mark(out_dir, rank)
        try:
            restore_checkpoint(config, resumed, None, manager)
            outcome = "returned"
        except BaseException as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


SIGMOID_MOE = ModelConfig(
    dim=32,
    n_layers=2,
    n_heads=4,
    vocab_size=64,
    max_seq_len=16,
    moe=MoEConfig(num_experts=4, top_k=2, router="sigmoid_topk"),
)


def _failing_once(read_metadata):
    """``read_metadata`` that fails on its first call, as a transient file system error does."""
    failed: list[bool] = []

    def read(reader):
        if not failed:
            failed.append(True)
            raise OSError("Stale file handle")
        return read_metadata(reader)

    return read


def _check_a_failed_index_read(rank: int, world: int, port: int, root: str, out_dir: str) -> None:
    """Every rank saves an MoE model with the sigmoid router, whose derived buffers a load reads
    the DCP index for, then loads it without the optimizer state while rank 1's next read of
    the index fails; write how the load ends on this rank."""
    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp_shard",))
        torch.manual_seed(0)
        model = Transformer(SIGMOID_MOE)
        fp32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
        apply_fsdp2(model, mesh, mp_policy=fp32)
        config = CheckpointConfig(dir=root)
        manager_module.CheckpointManager(config, model, _stepped_optimizer(model)).save(STEP)
        dist.barrier()
        if rank == 1:
            FileSystemReader.read_metadata = _failing_once(FileSystemReader.read_metadata)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        manager = manager_module.CheckpointManager(config, model, optimizer)
        mark(out_dir, rank)
        try:
            manager.load(exclude_keys=["optimizer"])
            outcome = "returned"
        except BaseException as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


@pytest.mark.timeout(360)
class TestAFailedReadFailsEveryRank:
    """A checkpoint read that fails on some ranks, of the shards or of the DCP index, raises
    on every rank at once.

    Under PP each stage reads its ``pp{k}`` directory through its own process group, so DCP
    reports a failed read to that stage's ranks alone. The other stages used to go on and wait
    for them, in the agreement after the read or, on a load without the optimizer, in the
    train-state broadcast, until the group timed out; a weights-only warm start returned on
    them. Each case runs under ``run_to_outcomes``: 240 s to reach the load, 45 s in it and
    60 s to exit, within the class's 360 s timeout.
    """

    @pytest.mark.parametrize(
        ("shape", "names", "cut", "exclude", "failed"),
        [
            ((2,), ("pp",), "pp1/*.distcp", None, [1]),
            ((2,), ("pp",), "pp1/*.distcp", ["optimizer"], [1]),
            ((2,), ("pp",), "pp1/*.distcp", ["optimizer", "train_state"], [1]),
            ((2, 2), ("pp", "dp_shard"), "pp1/*.distcp", None, [2, 3]),
            ((2,), ("dp_shard",), "__1_*.distcp", None, [0, 1]),
        ],
        ids=[
            "pp2-resume",
            "pp2-warm-start",
            "pp2-weights-only",
            "pp2-fsdp2-resume",
            "fsdp2-resume",
        ],
    )
    def test_every_rank_raises_and_none_waits(self, tmp_path, shape, names, cut, exclude, failed):
        """The ranks in ``failed`` raise the read's error: the ranks of the stage whose read
        failed or, without PP, every rank, which DCP reads with. Every other rank raises a
        ``RuntimeError`` naming them."""
        outcomes = run_to_outcomes(
            _check_a_failed_read,
            math.prod(shape),
            (shape, names, str(tmp_path), exclude, cut),
            tmp_path / "outcomes",
            part="the load",
            part_s=45,
        )
        for rank, outcome in outcomes.items():
            if rank in failed:
                assert outcome.startswith("CheckpointException"), f"rank {rank}: {outcome}"
            else:
                expected = f"RuntimeError: Checkpoint load failed on ranks {failed}"
                assert outcome == expected, f"rank {rank}: {outcome}"

    @pytest.mark.parametrize("exclude", [None, ["optimizer"]], ids=["resume", "warm-start"])
    def test_without_a_process_group_the_load_raises_the_read_error(self, tmp_path, exclude):
        torch.manual_seed(0)
        model = Transformer(MODEL)
        config = CheckpointConfig(dir=str(tmp_path))
        manager_module.CheckpointManager(config, model, _stepped_optimizer(model)).save(STEP)
        for shard in (tmp_path / f"step_{STEP}").glob("*.distcp"):
            shard.write_bytes(shard.read_bytes()[:64])
        resumed = Transformer(MODEL)
        optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.1)
        manager = manager_module.CheckpointManager(config, resumed, optimizer)
        with pytest.raises(dcp.CheckpointException):
            manager.load(exclude_keys=exclude)

    def test_an_index_read_that_fails_on_one_rank_fails_every_rank(self, tmp_path):
        """A load without the optimizer state reads the DCP index on each rank for the sigmoid
        router's derived buffers. Rank 1's read fails; it used to raise alone while rank 0
        waited in the expert check's agreement until the group timed out."""
        outcomes = run_to_outcomes(
            _check_a_failed_index_read,
            2,
            (str(tmp_path / "ckpt"),),
            tmp_path / "outcomes",
            part="the load",
            part_s=45,
        )
        assert outcomes == {
            0: "RuntimeError: Checkpoint load failed on ranks [1]",
            1: "OSError: Stale file handle",
        }

    def test_without_a_process_group_a_failed_index_read_raises_its_error(
        self, tmp_path, monkeypatch
    ):
        torch.manual_seed(0)
        model = Transformer(SIGMOID_MOE)
        config = CheckpointConfig(dir=str(tmp_path))
        manager_module.CheckpointManager(config, model, _stepped_optimizer(model)).save(STEP)
        failing = _failing_once(FileSystemReader.read_metadata)
        monkeypatch.setattr(FileSystemReader, "read_metadata", failing)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        manager = manager_module.CheckpointManager(config, model, optimizer)
        with pytest.raises(OSError, match="Stale file handle"):
            manager.load(exclude_keys=["optimizer"])
