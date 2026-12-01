"""An async checkpoint becomes ``latest`` once every rank's write has ended (#490).

The training loop drains it at the first step boundary at which no rank is still
writing it, instead of leaving ``latest`` on the checkpoint before it until the next
save, so a crash in between resumes from it. A rank whose write ends late holds the
commit back, and a write that fails on one rank is never committed.

Gloo ranks on CPU run the real ``run_training_loop`` with a real ``CheckpointManager``,
which saves through a gloo group of its own: on CPU the loop's NaN check reduces over
the default group, as DCP's background thread would for a save given no group, and two
threads reducing over one group can pair their reductions up differently on each rank.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from kempnerforge.config.checkpoint import AsyncCheckpointMode, DynamicCheckpointWindow
from tests.gloo_ranks import gloo_group, mark, run_to_outcomes, write_outcome

WORLD = 2
PG_TIMEOUT_S = 30
DEADLINE_S = 45
WRITE_TIMEOUT_S = 30
LATE_S = 2.0
STEP_S = 0.05
MAX_STEPS = 120


def _wait_for_the_write(manager: Any) -> None:
    """Block until this rank's write of the pending async save has ended, at most 30 s."""
    future = manager._async_ckpt._pending_future
    if future is not None:
        future.exception(timeout=WRITE_TIMEOUT_S)


class _LateRank:
    """An async save on one rank whose write starts ``before`` and ends ``after`` seconds late.

    ``before`` delays the DCP write itself, as on a stage that writes late; ``after`` delays
    the end of the write past DCP's own, as on a rank whose last file closes late. ``ended``
    is created as the write ends.
    """

    def __init__(self, ended: Path, before: float = 0.0, after: float = 0.0) -> None:
        self.ended = ended
        self.before = before
        self.after = after
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future: Future | None = None

    @property
    def is_pending(self) -> bool:
        return self.future is not None

    @property
    def is_flushing(self) -> bool:
        return self.future is not None and not self.future.done()

    def save(self, state_dict: dict, checkpoint_id: str, process_group: Any = None) -> None:
        self.wait()
        staged = copy.deepcopy(state_dict)
        self.future = self.pool.submit(self._write, staged, checkpoint_id, process_group)

    def _write(self, state_dict: dict, checkpoint_id: str, process_group: Any) -> None:
        time.sleep(self.before)
        dcp.save(state_dict, checkpoint_id=checkpoint_id, process_group=process_group)
        time.sleep(self.after)
        self.ended.touch()

    def wait(self) -> None:
        if self.future is not None:
            self.future.result()
            self.future = None


def _no_space_left(*args: Any, **kwargs: Any) -> Any:
    raise OSError(28, "No space left on device")


def _session(rank: int, world: int, config: Any, step_fn: Any, layout: str) -> Any:
    """A loop session on this rank whose real manager saves as ``layout`` says.

    ``"dp"`` is one DCP save over every rank, through a gloo group of the manager's own;
    ``"pp"`` gives each rank a stage of its own, which it saves through a group of one.
    """
    from kempnerforge.checkpoint.manager import CheckpointManager
    from tests.unit.test_train_entry import make_session

    session = make_session(config, step_fn=step_fn)
    session.runtime = dataclasses.replace(
        session.runtime, rank=rank, local_rank=rank, world_size=world
    )
    if layout == "pp":
        stages = [dist.new_group([r], backend="gloo") for r in range(world)]
        manager = CheckpointManager(
            config.checkpoint,
            session.model,
            session.optimizer,
            process_group=stages[rank],
            pp_rank=rank,
            pp_size=world,
        )
    else:
        manager = CheckpointManager(
            config.checkpoint,
            session.model,
            session.optimizer,
            process_group=dist.new_group(backend="gloo"),
        )
    session.checkpointer = manager
    return session


def _config(root: str, mode: AsyncCheckpointMode, max_steps: int) -> Any:
    from tests.unit.test_train_entry import make_config

    config = make_config(max_steps=max_steps)
    config.checkpoint.dir = root
    config.checkpoint.async_mode = mode
    config.distributed.nccl_timeout_sec = PG_TIMEOUT_S
    return config


def _crash_after_a_finished_write(
    rank: int, world: int, port: int, mode: AsyncCheckpointMode, root: str, out_dir: str
) -> None:
    """Save steps 2 and 4, crash in step 6 once step 4's write has ended, then auto-resume.

    The step that ends at 5 waits until this rank's write of step 4 has ended, so step 5's
    vote finds no rank still writing it. The crash comes before the step-6 save, so nothing
    but that vote can have moved ``latest`` to step 4.
    """
    with gloo_group(rank, world, port, timeout=timedelta(seconds=PG_TIMEOUT_S)):
        try:
            from kempnerforge.checkpoint.manager import CheckpointManager
            from kempnerforge.training.entry import restore_checkpoint
            from kempnerforge.training.loop import run_training_loop, text_step
            from tests.unit.test_train_entry import TinyTextModel

            config = _config(root, mode, max_steps=8)
            config.checkpoint.interval = 2

            def step_fn(session: Any, step: int) -> Any:
                if step == 4:
                    _wait_for_the_write(session.checkpointer)
                if step == 5:
                    raise RuntimeError("crash in step 6")
                return text_step(session, step)

            session = _session(rank, world, config, step_fn, "dp")
            mark(out_dir, rank)
            try:
                run_training_loop(session)
                crashed = "no crash"
            except RuntimeError as e:
                crashed = str(e)
            resumed = TinyTextModel()
            manager = CheckpointManager(
                config.checkpoint,
                resumed,
                torch.optim.SGD(resumed.parameters(), lr=0.05),
                process_group=dist.new_group(backend="gloo"),
            )
            step, _ = restore_checkpoint(config, resumed, None, manager)
            outcome = f"{crashed}; resumed at step {step}"
        except BaseException as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


def _late_rank_holds_the_commit(
    rank: int, world: int, port: int, layout: str, root: str, out_dir: str
) -> None:
    """Save step 2, then the final step; the last rank's write of each ends ``LATE_S`` late.

    Rank 0 writes, as JSON, each commit it made: the step it named, the step the loop had
    reached, whether the last rank's write had ended, and the DCP indexes on disk.
    """
    with gloo_group(rank, world, port, timeout=timedelta(seconds=PG_TIMEOUT_S)):
        try:
            from kempnerforge.training.loop import run_training_loop, text_step

            config = _config(root, AsyncCheckpointMode.async_, max_steps=MAX_STEPS)
            config.checkpoint.interval = 1000
            config.checkpoint.dyn_ckpt_window = DynamicCheckpointWindow(start=2, stop=2)
            reached = [0]

            def step_fn(session: Any, step: int) -> Any:
                reached[0] = step
                time.sleep(STEP_S)
                return text_step(session, step)

            session = _session(rank, world, config, step_fn, layout)
            manager = session.checkpointer
            ended = Path(out_dir, "late_write_ended")
            if rank == world - 1:
                late = {"before": LATE_S} if layout == "pp" else {"after": LATE_S}
                manager._async_ckpt = _LateRank(ended, **late)
            commits: list[dict] = []
            commit = manager._commit_latest

            def recording_commit(step: int, step_dir: Path) -> None:
                indexes = sorted(str(p.relative_to(step_dir)) for p in step_dir.rglob(".metadata"))
                at = reached[0] + 1
                commits.append(
                    {"step": step, "at": at, "ended": ended.exists(), "indexes": indexes}
                )
                commit(step, step_dir)

            manager._commit_latest = recording_commit
            mark(out_dir, rank)
            run_training_loop(session)
            outcome = json.dumps(commits) if rank == 0 else "returned"
        except BaseException as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


def _a_write_fails_on_one_rank(
    rank: int, world: int, port: int, layout: str, root: str, out_dir: str
) -> None:
    """The last rank's write of step 2 fails; write the step at which the loop raised."""
    with gloo_group(rank, world, port, timeout=timedelta(seconds=PG_TIMEOUT_S)):
        try:
            from torch.distributed.checkpoint.filesystem import FileSystemWriter

            from kempnerforge.training.loop import run_training_loop, text_step

            config = _config(root, AsyncCheckpointMode.async_, max_steps=MAX_STEPS)
            config.checkpoint.interval = 1000
            config.checkpoint.dyn_ckpt_window = DynamicCheckpointWindow(start=2, stop=2)
            reached = [0]

            def step_fn(session: Any, step: int) -> Any:
                reached[0] = step
                time.sleep(STEP_S)
                return text_step(session, step)

            session = _session(rank, world, config, step_fn, layout)
            if rank == world - 1:
                FileSystemWriter.write_data = _no_space_left
            mark(out_dir, rank)
            try:
                run_training_loop(session)
                outcome = "returned"
            except BaseException as e:
                outcome = f"{type(e).__name__}: {e}"
            outcome = f"raised after step {reached[0] + 1}: {outcome}"
        except BaseException as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


def _outcomes(tmp_path: Path, target: Any, case: Any) -> dict[int, str]:
    """How ``target`` ended on each rank, run under ``run_to_outcomes``.

    The ranks get 240 s to reach the loop, 45 s in it and 60 s to exit; each test carries a
    360 s timeout, which covers the three and the 5 s grace period for stopping the ranks.
    """
    args = (case, str(tmp_path / "ckpt"))
    return run_to_outcomes(
        target, WORLD, args, tmp_path / "outcomes", part="run_training_loop()", part_s=DEADLINE_S
    )


@pytest.mark.timeout(360)
class TestAFinishedAsyncSaveIsPublished:
    @pytest.mark.parametrize(
        "mode", [AsyncCheckpointMode.async_, AsyncCheckpointMode.async_pinned], ids=str
    )
    def test_a_crash_before_the_next_save_resumes_from_it(self, tmp_path, mode):
        """Step 4's write ended on both ranks before the crash, so the resume takes step 4.

        Before, ``latest`` still named step 2, which the step-4 save had committed, and the
        resume trained steps 3 and 4 again.
        """
        outcomes = _outcomes(tmp_path, _crash_after_a_finished_write, mode)
        assert outcomes == {r: "crash in step 6; resumed at step 4" for r in range(WORLD)}
        ckpt = tmp_path / "ckpt"
        assert (ckpt / "latest").resolve() == (ckpt / "step_4").resolve()

    @pytest.mark.parametrize("layout", ["dp", "pp"])
    def test_latest_waits_for_the_last_rank_to_finish_writing(self, tmp_path, layout):
        """The last rank's write of step 2 ends 2 s after rank 0's; the commit waits for it.

        ``"dp"``: one DCP save over both ranks, whose part on the last rank ends late.
        ``"pp"``: each rank saves a stage of its own, and the last stage writes late, so
        rank 0's stage is durable first. Either way rank 0 moves ``latest`` to step 2 only
        once the last rank's write has ended, with every stage's index on disk, at a step
        boundary well before the run's last step, whose save would have committed it.
        """
        outcomes = _outcomes(tmp_path, _late_rank_holds_the_commit, layout)
        assert outcomes[1] == "returned"
        first = json.loads(outcomes[0])[0]
        indexes = ["pp0/.metadata", "pp1/.metadata"] if layout == "pp" else [".metadata"]
        assert first == {"step": 2, "at": first["at"], "ended": True, "indexes": indexes}
        assert first["at"] < MAX_STEPS, f"step 2 committed only at the run's end: {first}"
        ckpt = tmp_path / "ckpt"
        assert (ckpt / "latest").resolve() == (ckpt / f"step_{MAX_STEPS}").resolve()

    @pytest.mark.parametrize("layout", ["dp", "pp"])
    def test_a_write_that_fails_on_one_rank_is_never_published(self, tmp_path, layout):
        """The last rank's write of step 2 fails; every rank raises at a step boundary soon
        after, well before the run's end, and ``latest`` is never written.

        ``"dp"``: DCP's save spans both ranks, so both raise the failure itself.
        ``"pp"``: only the last stage's write fails, rank 0's stage is durable, and rank 0
        raises an error naming the failed rank.
        """
        outcomes = _outcomes(tmp_path, _a_write_fails_on_one_rank, layout)
        for rank, outcome in outcomes.items():
            prefix, error = outcome.split(": ", 1)
            assert int(prefix.removeprefix("raised after step ")) < MAX_STEPS, outcome
            if layout == "pp" and rank == 0:
                assert error == "RuntimeError: Checkpoint save failed on ranks [1]", outcome
            else:
                assert "No space left on device" in error, outcome
        assert not (tmp_path / "ckpt" / "latest").exists()
