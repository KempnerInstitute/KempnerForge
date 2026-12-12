"""Every rank takes the same branch where the training loop's ranks could split.

A shutdown or a failed NCCL check seen on one rank stops every rank (#307), a rank
that the vote stops arms its own forced-exit timer, the loop destroys only the
control group it made, and a NaN loss on one rank skips the step on every rank
(#375). A run resumed partway through a run of NaN steps restores the same NaN
count on every rank, so every rank stops at the step the uninterrupted run stops at.
Every rank times the shutdown vote and logs its mean on each logged step (#564).
With ``train.nan_max_rollbacks`` every rank rolls back together, to the same checkpoint,
also when only one rank's NaN count calls for it, and an FSDP2 run gets back the shards it
saved (#2).

Two gloo ranks run the real ``run_training_loop``, or ``run_training`` for the
resume, and only one of them sees the event. The loop tests start the ranks with
CUDA hidden, so ``NaNDetector.check_loss`` reduces its flag on the CPU and the NaN
cases run the loop's real cross-rank check, after which every rank runs its
``on_nan_step`` hooks.
"""

from __future__ import annotations

import dataclasses
import math
import os
import signal
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from tests.gloo_ranks import gloo_group, mark, run_to_outcomes, spawn, write_outcome

WORLD = 2
PG_TIMEOUT_S = 30
DEADLINE_S = 45
VOTE_TIMEOUT_S = 10
SAVE_ROUNDS = 10
VOTES_PER_SAVE = 100


def _check_any_rank(rank: int, world: int, port: int, flags: tuple[bool, ...]) -> None:
    from kempnerforge.distributed.utils import any_rank, new_control_group

    with gloo_group(rank, world, port, timeout=timedelta(seconds=PG_TIMEOUT_S)):
        group = new_control_group(PG_TIMEOUT_S)
        assert any_rank(flags[rank], group) is any(flags)


def _check_any_rank_each(
    rank: int, world: int, port: int, flags: tuple[tuple[bool, ...], ...]
) -> None:
    from kempnerforge.distributed.utils import any_rank_each, new_control_group

    with gloo_group(rank, world, port, timeout=timedelta(seconds=PG_TIMEOUT_S)):
        group = new_control_group(PG_TIMEOUT_S)
        assert any_rank_each(flags[rank], group) == [
            any(column) for column in zip(*flags, strict=True)
        ]


def _vote_beside_async_saves(
    rank: int, world: int, port: int, case: str, root: str, out_dir: str
) -> None:
    """Cast votes on the control group while each of a run of async saves is in flight.

    ``dcp.async_save`` runs gloo collectives on the default group from a background
    thread; votes cast on that same group deadlock within a few saves. Both groups
    time out after ``VOTE_TIMEOUT_S``, so a vote on the wrong group fails fast.
    """
    import torch.distributed.checkpoint as dcp

    from kempnerforge.distributed.utils import any_rank, new_control_group

    with gloo_group(rank, world, port, timeout=timedelta(seconds=VOTE_TIMEOUT_S)):
        try:
            group = new_control_group(VOTE_TIMEOUT_S)
            state = {f"w{k}": torch.full((256, 256), float(k)) for k in range(64)}
            mark(out_dir, rank)
            wrong = 0
            for i in range(SAVE_ROUNDS):
                future = dcp.async_save(state, checkpoint_id=f"{root}/save_{i}")
                last = i == SAVE_ROUNDS - 1
                for _ in range(VOTES_PER_SAVE):
                    wrong += any_rank(rank == 1 and last, group) is not last
                future.result()
            outcome = f"rounds={SAVE_ROUNDS} wrong={wrong}"
        except BaseException as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


def _signal_on(signaled_step: int):
    """A text step body that sends its process SIGUSR1 in step ``signaled_step``."""
    from kempnerforge.training.loop import text_step

    def step_fn(session, step):
        result = text_step(session, step)
        if step == signaled_step:
            os.kill(os.getpid(), signal.SIGUSR1)
        return result

    return step_fn


def _nan_step_hooks(seen: list[tuple[int, int, bool, bool, int]]):
    """A ``HookRunner`` whose hook appends to ``seen``, at each ``on_nan_step``, the step, the
    NaN count, ``rollback_recommended``, whether this rank's own loss was finite, and the
    number of ranks an all-reduce the hook runs there counts."""
    from kempnerforge.training.hooks import HookRunner, TrainingHook

    class NaNSteps(TrainingHook):
        def on_nan_step(self, ctx) -> None:
            ranks = torch.ones(1)
            dist.all_reduce(ranks)
            finite = math.isfinite(ctx.loss)
            seen.append(
                (ctx.step, ctx.consecutive_nans, ctx.rollback_recommended, finite, int(ranks))
            )

    return HookRunner([NaNSteps()])


def _group_lifetime(loop, session) -> str:
    """Run the loop with no control group, then with the caller's own, and report on both."""
    from kempnerforge.distributed.utils import any_rank, new_control_group

    groups = dist.distributed_c10d._world.pg_map
    before = len(groups)
    loop.run_training_loop(session)
    made = f"left={len(groups) - before} cleared={session.control_group is None}"
    mine = new_control_group(PG_TIMEOUT_S)
    session.control_group = mine
    loop.run_training_loop(session)
    return f"{made} kept={session.control_group is mine} works={any_rank(True, mine)}"


def _run_loop(rank: int, world: int, port: int, case: str, root: str, out_dir: str) -> None:
    """Run the loop on one rank and write how it ended."""
    with gloo_group(rank, world, port, timeout=timedelta(seconds=PG_TIMEOUT_S)):
        try:
            import kempnerforge.training.loop as loop
            from kempnerforge.checkpoint.manager import CheckpointManager
            from tests.unit.test_train_entry import (
                FakeCheckpointManager,
                FakeShutdownHandler,
                _nan_on,
                make_config,
                make_session,
            )

            config = make_config(max_steps=6)
            config.checkpoint.dir = root
            config.checkpoint.interval = 100
            config.distributed.nccl_timeout_sec = PG_TIMEOUT_S
            signaled = rank == 1 and case in ("shutdown", "shutdown-dcp")
            overrides: dict = {"shutdown_handler": FakeShutdownHandler(2 if signaled else None)}
            if case in ("nan", "nan-hook") and rank == 0:
                overrides["step_fn"] = _nan_on({1})
            if case == "timer":
                from kempnerforge.resilience.signal_handler import ShutdownHandler

                overrides["shutdown_handler"] = ShutdownHandler(timeout_sec=300)
                overrides["shutdown_handler"].register()
                if rank == 1:
                    overrides["step_fn"] = _signal_on(1)
            nan_steps: list[tuple[int, int, bool, bool, int]] = []
            if case == "nan-hook":
                overrides["hooks"] = _nan_step_hooks(nan_steps)
            session = make_session(config, **overrides)
            session.runtime = dataclasses.replace(
                session.runtime, rank=rank, local_rank=rank, world_size=world
            )
            if case == "shutdown-dcp":
                session.checkpointer = CheckpointManager(
                    config.checkpoint, session.model, session.optimizer
                )
            if case == "health":
                config.train.nccl_health_check_interval = 2
                loop.check_nccl_health = lambda: rank != 1
            logged: list[tuple[int, dict]] = []
            if case == "vote-time":
                config.metrics.log_interval = 3
                session.tracker.log_eval = lambda m, s: logged.append((s, dict(m)))
            mark(out_dir, rank)
            if case == "groups":
                outcome = _group_lifetime(loop, session)
            else:
                step, _ = loop.run_training_loop(session)
                ckpt = session.checkpointer
                saves = ckpt.saved_steps if isinstance(ckpt, FakeCheckpointManager) else None
                outcome = f"step={step} saves={saves} nans={session.nan_detector.state.total_nans}"
                if case == "nan-hook":
                    outcome += f" hook={nan_steps}"
            if case == "timer":
                outcome += f" armed={session.shutdown_handler._timer is not None}"
                session.shutdown_handler.finish()
            if case == "vote-time":
                key = "distributed/shutdown_vote_ms"
                ms = {s: m[key] for s, m in logged if key in m}
                outcome += f" vote_ms_at={list(ms)} positive={all(v > 0 for v in ms.values())}"
        except BaseException as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


def _train_through_nans(
    rank: int, world: int, port: int, case: str, root: str, out_dir: str
) -> None:
    """Run ``run_training`` on one rank and write each step it ran and the NaN count it met.

    Rank 0 alone sees a NaN loss, in every step, and three in a row stop the run. In
    ``"save"`` rank 1 alone asks to shut down after two steps, so the run saves step 2 with
    two NaN steps counted; ``"resume"`` resumes that checkpoint.
    """
    with gloo_group(rank, world, port, timeout=timedelta(seconds=PG_TIMEOUT_S)):
        try:
            import kempnerforge.training.entry as entry
            from kempnerforge.training.loop import text_step
            from tests.unit.test_train_entry import (
                FakeShutdownHandler,
                TinyTextModel,
                _nan_on,
                _runtime,
                _stub_entry,
                make_config,
            )

            config = make_config(max_steps=10, nan_max_consecutive=3)
            config.checkpoint.dir = root
            config.checkpoint.interval = 100
            config.distributed.nccl_timeout_sec = PG_TIMEOUT_S
            runtime = dataclasses.replace(_runtime(), rank=rank, local_rank=rank, world_size=world)
            shutdown_after = 2 if case == "save" and rank == 1 else None
            body = _nan_on(set(range(10))) if rank == 0 else text_step
            seen: list[tuple[int, int]] = []

            def step_fn(session, step):
                seen.append((step, session.nan_detector.state.consecutive_nans))
                return body(session, step)

            with pytest.MonkeyPatch.context() as patch:
                _stub_entry(patch, TinyTextModel(), real_checkpoints=True)
                patch.setattr(entry, "setup_distributed", lambda _config: runtime)
                patch.setattr(
                    entry, "ShutdownHandler", lambda **_kw: FakeShutdownHandler(shutdown_after)
                )
                mark(out_dir, rank)
                entry.run_training(config, step_fn=step_fn)
            outcome = f"steps={[s for s, _ in seen]} counts={[c for _, c in seen]}"
        except BaseException as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


def _roll_back_through_nans(
    rank: int, world: int, port: int, case: str, root: str, out_dir: str
) -> None:
    """Run ``run_training`` with rollbacks on one rank and write the steps it ran.

    Rank 0 alone sees a NaN loss, on the first visit of the iterations that start at steps 3
    and 4. Two NaN steps in a row roll back, so both ranks go back to step 2, the newest
    checkpoint, and run on to step 6. In ``"vote"`` only the iteration that starts at step 3
    is NaN, and rank 1 rolls back after one NaN step while rank 0 waits for two, so rank 1
    alone recommends the rollback there, and the ranks' agreement rolls both back.
    """
    with gloo_group(rank, world, port, timeout=timedelta(seconds=PG_TIMEOUT_S)):
        try:
            import kempnerforge.training.entry as entry
            from kempnerforge.training.loop import text_step
            from tests.unit.test_train_entry import (
                FakeShutdownHandler,
                TinyTextModel,
                _runtime,
                _stub_entry,
                make_config,
            )

            alone = case == "vote" and rank == 1
            config = make_config(
                max_steps=6, nan_max_consecutive=1 if alone else 2, nan_max_rollbacks=1
            )
            config.checkpoint.dir = root
            config.checkpoint.interval = 2
            config.distributed.nccl_timeout_sec = PG_TIMEOUT_S
            runtime = dataclasses.replace(_runtime(), rank=rank, local_rank=rank, world_size=world)
            nan_steps = (3,) if case == "vote" else (3, 4)
            visits: dict[int, int] = {}
            seen: list[int] = []

            def step_fn(session, step):
                visits[step] = visits.get(step, 0) + 1
                seen.append(step)
                result = text_step(session, step)
                if rank == 0 and step in nan_steps and visits[step] == 1:
                    result = dataclasses.replace(result, loss=float("nan"))
                return result

            with pytest.MonkeyPatch.context() as patch:
                _stub_entry(patch, TinyTextModel(), real_checkpoints=True)
                patch.setattr(entry, "setup_distributed", lambda _config: runtime)
                patch.setattr(entry, "ShutdownHandler", lambda **_kw: FakeShutdownHandler())
                mark(out_dir, rank)
                entry.run_training(config, step_fn=step_fn)
            final = torch.load(Path(root) / "step_6" / "train_state.pt", weights_only=False)
            outcome = f"steps={seen} rollbacks={final.get('nan_rollbacks')}"
        except BaseException as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


def _roll_back_under_fsdp2(
    rank: int, world: int, port: int, case: str, root: str, out_dir: str
) -> None:
    """Train an FSDP2-sharded model twice and write whether both runs end with the same shards.

    The second run rolls back, without a cut, from the NaN loss rank 0 alone sees in the first
    visit of the iterations that start at steps 3 and 4, so it runs steps 3 to 6 again from
    the checkpoint of step 2: its shards, its AdamW moments and the random tokens each rank
    draws then match the first run's, which saw no NaN.
    """
    with gloo_group(rank, world, port, timeout=timedelta(seconds=PG_TIMEOUT_S)):
        try:
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import MixedPrecisionPolicy

            from kempnerforge.checkpoint.manager import CheckpointManager
            from kempnerforge.distributed.parallel import apply_fsdp2
            from kempnerforge.distributed.utils import get_dp_info
            from kempnerforge.model.transformer import Transformer
            from kempnerforge.resilience.health import NaNDetector
            from kempnerforge.training.loop import run_training_loop, text_step
            from tests.unit.test_train_entry import _runtime, make_config, make_session

            mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp_shard",))
            fp32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
            shards: list[dict[str, torch.Tensor]] = []
            seen: list[int] = []
            for run in ("plain", "rolled"):
                config = make_config(
                    max_steps=6,
                    nan_max_consecutive=2,
                    nan_max_rollbacks=1,
                    nan_rollback_lr_factor=1.0,
                )
                config.checkpoint.dir = f"{root}/{run}"
                config.checkpoint.interval = 2
                config.distributed.nccl_timeout_sec = PG_TIMEOUT_S
                torch.manual_seed(0)
                model = Transformer(config.model)
                apply_fsdp2(model, mesh, mp_policy=fp32)
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0 / (1 + s))
                visits: dict[int, int] = {}

                def step_fn(session, step, run=run, visits=visits):
                    visits[step] = visits.get(step, 0) + 1
                    if run == "rolled":
                        seen.append(step)
                    result = text_step(session, step)
                    nan = run == "rolled" and rank == 0 and step in (3, 4)
                    if nan and visits[step] == 1:
                        result = dataclasses.replace(result, loss=float("nan"))
                    return result

                session = make_session(
                    config,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step_fn=step_fn,
                    nan_detector=NaNDetector(action="warn", max_consecutive=2),
                )
                session.runtime = dataclasses.replace(
                    _runtime(), rank=rank, local_rank=rank, world_size=world, device_mesh=mesh
                )
                session.checkpointer = CheckpointManager(
                    config.checkpoint, model, optimizer, dp_info=get_dp_info(mesh)
                )
                if run == "plain":
                    mark(out_dir, rank)
                run_training_loop(session)
                shards.append(
                    {key: value.to_local().clone() for key, value in model.state_dict().items()}
                )
            plain, rolled = shards
            same = plain.keys() == rolled.keys() and all(
                torch.equal(plain[key], rolled[key]) for key in plain
            )
            outcome = f"steps={seen} same_shards={same}"
        except BaseException as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


def _outcomes(
    tmp_path: Path, case: str, target=_run_loop, part: str = "run_training_loop()"
) -> dict[int, str]:
    """How ``target`` ended on each rank, by rank, run under ``run_to_outcomes``.

    The ranks get 240 s to reach ``part``, 45 s in it and 60 s to exit, so start-up and exit do
    not count against ``part``. Each test that calls this carries a 360 s timeout, which covers
    all three and the 5 s grace period for stopping the ranks, so CI's shorter default does not
    cut a hung case short. A rank that has finished waits to leave the group for the group's
    timeout, 30 s for the loop and 10 s for the votes, so a hung case usually fails with that
    wait's error naming the stuck rank, or with the phase message if that comes first.
    """
    args = (case, str(tmp_path / "ckpt"))
    return run_to_outcomes(target, WORLD, args, tmp_path / "outcomes", part=part, part_s=DEADLINE_S)


class TestAnyRank:
    def test_without_a_group_it_is_the_local_flag(self):
        from kempnerforge.distributed.utils import any_rank

        assert any_rank(True, None) is True
        assert any_rank(False, None) is False

    def test_no_control_group_without_a_process_group(self):
        from kempnerforge.distributed.utils import new_control_group

        assert new_control_group(PG_TIMEOUT_S) is None

    @pytest.mark.parametrize("flags", [(False, False), (False, True), (True, True)], ids=str)
    def test_every_rank_gets_the_same_answer(self, flags):
        spawn(_check_any_rank, WORLD, flags)

    def test_each_flag_without_a_group_is_the_local_flag(self):
        from kempnerforge.distributed.utils import any_rank_each

        assert any_rank_each([True, False], None) == [True, False]

    @pytest.mark.parametrize(
        "flags",
        [
            ((False, False), (False, False)),
            ((True, False), (False, False)),
            ((False, True), (True, False)),
        ],
        ids=str,
    )
    def test_each_flag_is_reduced_on_its_own(self, flags):
        """One all-reduce answers every flag, each over every rank's value of it."""
        spawn(_check_any_rank_each, WORLD, flags)

    @pytest.mark.timeout(360)
    def test_votes_stay_right_while_async_saves_run(self, tmp_path):
        """The control group is not the default group that ``dcp.async_save`` also uses."""
        outcomes = _outcomes(
            tmp_path, "votes", target=_vote_beside_async_saves, part="the votes beside async saves"
        )
        assert outcomes == {r: f"rounds={SAVE_ROUNDS} wrong=0" for r in range(WORLD)}


@pytest.mark.timeout(360)
class TestLoopStopsOnEveryRank:
    @pytest.fixture(autouse=True)
    def _hide_cuda(self, monkeypatch):
        """Start the ranks with CUDA hidden, so the loop's NaN check reduces a CPU flag."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def test_a_shutdown_seen_on_one_rank_stops_every_rank_at_that_step(self, tmp_path):
        outcomes = _outcomes(tmp_path, "shutdown")
        assert outcomes == {r: "step=2 saves=[2] nans=0" for r in range(WORLD)}

    def test_a_rank_the_vote_stops_arms_its_forced_exit_timer(self, tmp_path):
        """Only rank 1 gets SIGUSR1; rank 0 stops on the vote and is bounded by its own timer."""
        outcomes = _outcomes(tmp_path, "timer")
        assert outcomes == {r: "step=2 saves=[2] nans=0 armed=True" for r in range(WORLD)}

    def test_every_rank_writes_the_emergency_checkpoint(self, tmp_path):
        """The real manager: one DCP save over both ranks, committed as ``latest``."""
        outcomes = _outcomes(tmp_path, "shutdown-dcp")
        assert outcomes == {r: "step=2 saves=None nans=0" for r in range(WORLD)}
        ckpt = tmp_path / "ckpt"
        assert (ckpt / "latest").resolve() == (ckpt / "step_2").resolve()
        assert (ckpt / "step_2" / ".metadata").is_file()

    def test_an_unhealthy_rank_stops_and_fails_every_rank(self, tmp_path):
        """Every rank leaves the loop at the same step, saves nothing and raises."""
        outcomes = _outcomes(tmp_path, "health")
        failed = (
            "RuntimeError: NCCL health check failed at step 2 on at least one rank; "
            "every rank stopped without a final save"
        )
        assert outcomes == {r: failed for r in range(WORLD)}

    def test_the_loop_destroys_only_the_control_group_it_made(self, tmp_path):
        """A loop-made group is gone after the loop; a group the caller passed in still works."""
        outcomes = _outcomes(tmp_path, "groups")
        assert outcomes == {r: "left=0 cleared=True kept=True works=True" for r in range(WORLD)}

    def test_a_nan_on_one_rank_skips_the_step_on_every_rank(self, tmp_path):
        """Rank 0's NaN loss makes both ranks skip step 1, and both still finish (#375)."""
        outcomes = _outcomes(tmp_path, "nan")
        assert outcomes == {r: "step=6 saves=[6] nans=1" for r in range(WORLD)}

    def test_a_nan_on_one_rank_runs_the_nan_step_hooks_on_every_rank(self, tmp_path):
        """Both ranks' hooks see skipped step 2 with a count of 1, rank 1's with its own loss
        finite, and an all-reduce the hook runs there counts both ranks."""
        outcomes = _outcomes(tmp_path, "nan-hook")
        assert outcomes == {
            0: "step=6 saves=[6] nans=1 hook=[(2, 1, False, False, 2)]",
            1: "step=6 saves=[6] nans=1 hook=[(2, 1, False, True, 2)]",
        }

    @pytest.mark.timeout(720)
    def test_a_resume_in_a_nan_run_stops_every_rank_where_the_run_would(self, tmp_path):
        """Rank 0 alone sees NaN losses, and rank 1 alone asks to shut down after two steps.

        Both ranks resume the count of two that the emergency checkpoint saved, so both stop
        at step 2, their first step after the resume, as the uninterrupted run does. Two
        spawns, so the test carries twice the timeout ``_outcomes`` describes.
        """
        root = str(tmp_path / "ckpt")
        outcomes = {
            case: run_to_outcomes(
                _train_through_nans,
                WORLD,
                (case, root),
                tmp_path / case,
                part="run_training()",
                part_s=DEADLINE_S,
            )
            for case in ("save", "resume")
        }
        assert outcomes == {
            "save": {r: "steps=[0, 1] counts=[0, 1]" for r in range(WORLD)},
            "resume": {r: "steps=[2] counts=[2]" for r in range(WORLD)},
        }


@pytest.mark.timeout(360)
class TestRollbackOnEveryRank:
    @pytest.fixture(autouse=True)
    def _hide_cuda(self, monkeypatch):
        """Start the ranks with CUDA hidden, so the loop's NaN check reduces a CPU flag."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def test_a_nan_on_one_rank_rolls_every_rank_back_to_the_same_checkpoint(self, tmp_path):
        """Both ranks skip steps 4 and 5, roll back to step 2 together, run steps 3 to 6 again
        and save the rollback with step 6."""
        outcomes = _outcomes(tmp_path, "nan", target=_roll_back_through_nans, part="run_training()")
        expected = "steps=[0, 1, 2, 3, 4, 2, 3, 4, 5] rollbacks=1"
        assert outcomes == {r: expected for r in range(WORLD)}

    def test_a_rank_whose_count_alone_reached_the_threshold_rolls_back_with_every_rank(
        self, tmp_path
    ):
        """Rank 1 recommends the rollback at the first NaN step and rank 0 does not; the ranks
        agree on it, so both go back to step 2 there instead of rank 1 going back alone."""
        outcomes = _outcomes(
            tmp_path, "vote", target=_roll_back_through_nans, part="run_training()"
        )
        expected = "steps=[0, 1, 2, 3, 2, 3, 4, 5] rollbacks=1"
        assert outcomes == {r: expected for r in range(WORLD)}

    def test_an_fsdp2_run_rolls_back_to_the_shards_it_saved(self, tmp_path):
        """Each rank holds half of every parameter; after the rollback both end with the
        shards of the run that saw no NaN, bit for bit."""
        outcomes = _outcomes(
            tmp_path, "fsdp2", target=_roll_back_under_fsdp2, part="two FSDP2 training runs"
        )
        assert outcomes == {
            r: "steps=[0, 1, 2, 3, 4, 2, 3, 4, 5] same_shards=True" for r in range(WORLD)
        }


@pytest.mark.timeout(360)
class TestShutdownVoteTime:
    @pytest.fixture(autouse=True)
    def _hide_cuda(self, monkeypatch):
        """Start the ranks with CUDA hidden, so the loop's NaN check reduces a CPU flag."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def test_every_rank_times_the_vote_on_the_loops_control_group(self, tmp_path):
        """With a metrics interval of 3, steps 1, 3 and 6 log a positive mean on both ranks."""
        outcomes = _outcomes(tmp_path, "vote-time")
        expected = "step=6 saves=[6] nans=0 vote_ms_at=[1, 3, 6] positive=True"
        assert outcomes == {r: expected for r in range(WORLD)}
