"""Unit tests for the supervisor that resubmits a preempted run.

No test runs a SLURM command: every ``sbatch``, ``sacct`` and ``scancel`` goes to
``FakeScheduler``, and time moves only when the code under test sleeps on ``FakeClock``.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import signal
import subprocess
from pathlib import Path

import pytest

from kempnerforge.config.loader import load_config
from kempnerforge.resilience import supervisor as supervisor_module
from kempnerforge.resilience.supervisor import (
    DEFAULT_POLL_INTERVAL_SEC,
    MIN_POLL_INTERVAL_SEC,
    MIN_SUBMIT_GAP_SEC,
    JobState,
    Slurm,
    SlurmError,
    Supervisor,
    SupervisorResult,
    fixed_size_reason,
    newest_checkpoint_step,
    run_slurm,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = str(ROOT / "configs" / "train" / "debug.toml")
SCRIPT = "scripts/slurm/multinode.sh"
POLL = DEFAULT_POLL_INTERVAL_SEC
RESIZE = "--checkpoint.ignore_rank_state_mismatch=true"
LIMIT_MIN = "2880"
LIMIT_SEC = 172800


@pytest.fixture(autouse=True)
def _no_slurm_command(monkeypatch):
    """Fail a test that would start a real SLURM command instead of the fake one."""

    def refuse(argv, **kwargs):
        raise AssertionError(f"a test started {argv}")

    monkeypatch.setattr(supervisor_module.subprocess, "run", refuse)


class FakeClock:
    """Monotonic seconds that move only when the code under test sleeps."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _save(checkpoint_dir: Path, step: int, lineage: dict | None = None) -> None:
    """A ``step_N`` that auto-resume counts as complete, with ``latest`` pointing at it.

    Its ``metadata.json`` records ``lineage`` as ``resumed_from`` when one is given, as a run
    started from ``checkpoint.resume_path`` records the checkpoint it started from.
    """
    step_dir = checkpoint_dir / f"step_{step}"
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / ".metadata").write_text("")
    (step_dir / "train_state.pt").write_bytes(b"")
    meta: dict = {"step": step}
    if lineage is not None:
        meta["resumed_from"] = lineage
    (step_dir / "metadata.json").write_text(json.dumps(meta))
    latest = checkpoint_dir / "latest"
    if latest.is_symlink():
        latest.unlink()
    latest.symlink_to(step_dir.name)


class FakeScheduler:
    """Answers ``sbatch``, ``sacct`` and ``scancel`` for scripted jobs, without SLURM.

    The n-th job ``sbatch`` submits reports the entries of ``jobs[n]``, one per ``sacct``, and
    then its last entry again. An entry is a state, or a ``(state, step)`` pair that first saves
    a checkpoint at ``step``, as the job's training would, or ``(state, step, elapsed, limit)``
    with the run time in seconds and the time limit as ``sacct`` prints it, in minutes; it is
    otherwise 600 s into a 2880-minute limit. ``existing`` holds jobs that are in the queue
    before any submission. ``scancel`` turns a job ``CANCELLED``, unless ``refuse_cancel`` says
    how many cancels to refuse first; ``lose_cancel_reply`` says how many cancels take effect
    but report an error, as when the reply is lost. A state of ``""`` prints nothing, as
    ``sacct`` does for a job its accounting has no record of. A checkpoint a job saves records
    ``lineage`` as its ``resumed_from``, when one is given.
    """

    def __init__(
        self,
        jobs,
        checkpoint_dir: Path,
        existing=None,
        refuse_cancel: int = 0,
        lose_cancel_reply: int = 0,
        lineage: dict | None = None,
    ):
        self._scripts = [list(job) for job in jobs]
        self._lineage = lineage
        self._checkpoint_dir = checkpoint_dir
        self._jobs: dict[str, list] = {k: list(v) for k, v in (existing or {}).items()}
        self._submitted = 0
        self._refuse_cancel = refuse_cancel
        self._lose_cancel_reply = lose_cancel_reply
        self.calls: list[list[str]] = []

    def __call__(self, argv) -> str:
        argv = list(argv)
        self.calls.append(argv)
        if argv[0] == "sbatch":
            job_id = str(100 + self._submitted)
            self._jobs[job_id] = self._scripts[self._submitted]
            self._submitted += 1
            return f"{job_id}\n"
        if argv[0] == "sacct":
            job_id = argv[argv.index("--jobs") + 1]
            entries = self._jobs[job_id]
            entry = entries.pop(0) if len(entries) > 1 else entries[0]
            fields = entry if isinstance(entry, tuple) else (entry,)
            state, step, elapsed, limit = (*fields, None, None, None)[:4]
            if step is not None:
                _save(self._checkpoint_dir, step, self._lineage)
            exit_code = "1:0" if state == "FAILED" else "0:0"
            elapsed = 600 if elapsed is None else elapsed
            limit = LIMIT_MIN if limit is None else limit
            return f"{job_id}|{state}|{exit_code}|{elapsed}|{limit}\n" if state else ""
        if argv[0] == "scancel":
            if self._refuse_cancel:
                self._refuse_cancel -= 1
                raise SlurmError("scancel exited with status 1: Socket timed out")
            self._jobs[argv[1]] = ["CANCELLED"]
            if self._lose_cancel_reply:
                self._lose_cancel_reply -= 1
                raise SlurmError("scancel exited with status 1: Socket timed out")
            return ""
        raise AssertionError(f"unexpected command {argv}")

    def commands(self, name: str) -> list[list[str]]:
        return [call for call in self.calls if call[0] == name]

    def nodes(self) -> list[int]:
        """The node count of each submission, in order."""
        return [
            int(next(a for a in call if a.startswith("--nodes=")).removeprefix("--nodes="))
            for call in self.commands("sbatch")
        ]


def _supervise(
    tmp_path: Path,
    jobs,
    *,
    nodes=(8,),
    config: str = CONFIG,
    overrides=(),
    existing=None,
    refuse_cancel: int = 0,
    lose_cancel_reply: int = 0,
    resizable: bool | None = None,
    lineage: dict | None = None,
    **kwargs,
) -> tuple[Supervisor, FakeScheduler, FakeClock]:
    """A supervisor of a 100-step run checkpointed under ``tmp_path``, on a fake scheduler.

    A run given several node counts sets ``checkpoint.ignore_rank_state_mismatch`` unless
    ``resizable`` is False. The jobs' checkpoints record ``lineage`` (see ``FakeScheduler``).
    """
    clock = FakeClock()
    scheduler = FakeScheduler(
        jobs, tmp_path / "ckpt", existing, refuse_cancel, lose_cancel_reply, lineage
    )
    resize = [RESIZE] if (len(nodes) > 1 if resizable is None else resizable) else []
    supervisor = Supervisor(
        SCRIPT,
        config,
        [f"--checkpoint.dir={tmp_path / 'ckpt'}", "--train.max_steps=100", *overrides, *resize],
        nodes,
        slurm=Slurm(scheduler, clock=clock, sleep=clock.sleep),
        clock=clock,
        sleep=clock.sleep,
        **kwargs,
    )
    return supervisor, scheduler, clock


def _mixture_config(tmp_path: Path) -> str:
    """A config whose data is a weighted ``[[data.datasets]]`` mixture."""
    path = tmp_path / "mixture.toml"
    path.write_text(
        '[[data.datasets]]\npath = "/data/a"\nweight = 0.7\n\n'
        '[[data.datasets]]\npath = "/data/b"\nweight = 0.3\n'
    )
    return str(path)


class TestResubmit:
    def test_a_preempted_job_is_submitted_again_and_resumes(self, tmp_path):
        """The resubmitted job runs the same config, so it resumes from the checkpoint the
        preempted one saved and takes the run to train.max_steps."""
        supervisor, scheduler, _ = _supervise(
            tmp_path,
            [
                ["PENDING", ("RUNNING", 50), "PREEMPTED"],
                ["PENDING", ("RUNNING", 80), ("COMPLETED", 100)],
            ],
        )
        result = supervisor.run()
        assert result == SupervisorResult(True, result.reason, 1)
        assert "step 100 of 100: finished" in result.reason
        first, second = scheduler.commands("sbatch")
        assert first == second
        assert first[-4:] == [
            SCRIPT,
            CONFIG,
            f"--checkpoint.dir={tmp_path / 'ckpt'}",
            "--train.max_steps=100",
        ]
        assert "--no-requeue" in first
        assert newest_checkpoint_step(supervisor._config) == 100

    @pytest.mark.parametrize("state", ["BOOT_FAIL", "NODE_FAIL", "PREEMPTED"])
    def test_a_preemption_or_node_failure_is_submitted_again(self, tmp_path, state):
        supervisor, scheduler, _ = _supervise(tmp_path, [["RUNNING", state], [("COMPLETED", 100)]])
        assert supervisor.run().finished
        assert len(scheduler.commands("sbatch")) == 2

    @pytest.mark.parametrize("end", ["PREEMPTED", ("COMPLETED", 50, LIMIT_SEC, LIMIT_MIN)])
    def test_a_resubmission_asks_for_the_largest_size_again(self, tmp_path, end):
        """A job that ran on fewer nodes after a step-down is resubmitted at the first size,
        after a preemption or a stop at its time limit."""
        supervisor, scheduler, _ = _supervise(
            tmp_path,
            [["PENDING"], ["RUNNING", end], [("COMPLETED", 100)]],
            nodes=(8, 4),
            pending_limit_sec=POLL,
        )
        assert supervisor.run().finished
        assert scheduler.nodes() == [8, 4, 8]


class TestStepDown:
    def test_a_job_pending_past_the_limit_is_submitted_on_fewer_nodes(self, tmp_path):
        """Each size gets the pending limit from its submission, down to the last size, which
        waits as long as it takes."""
        supervisor, scheduler, clock = _supervise(
            tmp_path,
            [["PENDING"], ["PENDING"], ["PENDING"] * 8 + [("COMPLETED", 100)]],
            nodes=(8, 4, 2),
            pending_limit_sec=3 * POLL,
        )
        assert supervisor.run().finished
        assert scheduler.nodes() == [8, 4, 2]
        assert [call[1] for call in scheduler.commands("scancel")] == ["100", "101"]
        first_cancel = scheduler.calls.index(scheduler.commands("scancel")[0])
        assert len(scheduler.commands("sacct")) == 3 + 3 + 9
        assert [c[0] for c in scheduler.calls[: first_cancel + 1]] == ["sbatch"] + ["sacct"] * 3 + [
            "scancel"
        ]
        assert clock.now == (3 + 3 + 9) * POLL

    def test_a_job_within_the_limit_is_left_waiting(self, tmp_path):
        supervisor, scheduler, _ = _supervise(
            tmp_path,
            [["PENDING"] * 5 + [("COMPLETED", 100)]],
            nodes=(8, 4),
            pending_limit_sec=6 * POLL,
        )
        assert supervisor.run().finished
        assert scheduler.nodes() == [8]
        assert scheduler.commands("scancel") == []

    def test_a_job_that_started_waits_again_from_scratch(self, tmp_path):
        """A job SLURM put back in the queue after it ran gets the full limit again."""
        supervisor, scheduler, _ = _supervise(
            tmp_path,
            [["PENDING", "RUNNING"] + ["PENDING"] * 2 + [("COMPLETED", 100)]],
            nodes=(8, 4),
            pending_limit_sec=2 * POLL,
        )
        assert supervisor.run().finished
        assert scheduler.commands("scancel") == []

    def test_a_refused_cancel_submits_nothing_until_a_cancel_succeeds(self, tmp_path):
        """A job that may still be queued is never doubled: the smaller size waits for its
        cancel."""
        supervisor, scheduler, _ = _supervise(
            tmp_path,
            [["PENDING"], [("COMPLETED", 100)]],
            nodes=(8, 4),
            pending_limit_sec=POLL,
            refuse_cancel=1,
        )
        assert supervisor.run().finished
        names = [call[0] for call in scheduler.calls]
        assert names == ["sbatch", "sacct", "scancel", "sacct", "scancel", "sbatch", "sacct"]
        assert scheduler.nodes() == [8, 4]

    def test_a_cancel_whose_reply_was_lost_still_steps_down(self, tmp_path):
        """SLURM cancelled the job though scancel reported an error, so the next check finds
        it cancelled, by the step-down, which goes on."""
        supervisor, scheduler, _ = _supervise(
            tmp_path,
            [["PENDING"], [("COMPLETED", 100)]],
            nodes=(8, 4),
            pending_limit_sec=POLL,
            lose_cancel_reply=1,
        )
        result = supervisor.run()
        assert result == SupervisorResult(True, result.reason, 0)
        names = [call[0] for call in scheduler.calls]
        assert names == ["sbatch", "sacct", "scancel", "sacct", "sbatch", "sacct"]
        assert scheduler.nodes() == [8, 4]

    def test_a_job_that_runs_after_a_failed_cancel_is_watched_as_usual(self, tmp_path):
        """Once the job runs, the failed cancel is over: a later cancel, by someone else,
        stops the supervisor."""
        supervisor, scheduler, _ = _supervise(
            tmp_path,
            [["PENDING", "RUNNING", "CANCELLED"]],
            nodes=(8, 4),
            pending_limit_sec=POLL,
            refuse_cancel=1,
        )
        result = supervisor.run()
        assert not result.finished
        assert "Job 100 ended CANCELLED" in result.reason
        assert scheduler.nodes() == [8]

    def test_a_job_cancelled_at_the_smallest_size_stops(self, tmp_path):
        """With no smaller size to go to, the step-down tries no cancel, so a cancel by
        someone else stops the supervisor instead of asking for fewer nodes."""
        supervisor, scheduler, _ = _supervise(
            tmp_path,
            [["PENDING"], ["PENDING", "PENDING", "CANCELLED"]],
            nodes=(8, 4),
            pending_limit_sec=POLL,
        )
        result = supervisor.run()
        assert not result.finished
        assert "Job 101 ended CANCELLED" in result.reason
        assert scheduler.nodes() == [8, 4]
        assert [call[1] for call in scheduler.commands("scancel")] == ["100"]


class TestMaxRestarts:
    def test_the_supervisor_stops_after_max_restarts(self, tmp_path):
        supervisor, scheduler, _ = _supervise(
            tmp_path, [["RUNNING", "PREEMPTED"]] * 3, max_restarts=2
        )
        result = supervisor.run()
        assert not result.finished
        assert result.restarts == 2
        assert "ended PREEMPTED (exit code 0:0) after 2 restarts" in result.reason
        assert len(scheduler.commands("sbatch")) == 3

    def test_a_step_down_is_not_a_restart(self, tmp_path):
        supervisor, scheduler, _ = _supervise(
            tmp_path,
            [["PENDING"], [("COMPLETED", 100)]],
            nodes=(8, 4),
            pending_limit_sec=POLL,
            max_restarts=0,
        )
        result = supervisor.run()
        assert result.finished
        assert result.restarts == 0
        assert scheduler.nodes() == [8, 4]

    def test_no_restarts_allowed_stops_at_the_first_preemption(self, tmp_path):
        supervisor, scheduler, _ = _supervise(tmp_path, [["PREEMPTED"]], max_restarts=0)
        assert not supervisor.run().finished
        assert len(scheduler.commands("sbatch")) == 1


class TestStops:
    def test_a_completed_job_that_reached_max_steps_finishes_the_run(self, tmp_path):
        supervisor, scheduler, _ = _supervise(tmp_path, [["RUNNING", ("COMPLETED", 100)]])
        result = supervisor.run()
        assert result == SupervisorResult(True, result.reason, 0)
        assert len(scheduler.commands("sbatch")) == 1

    def test_a_job_that_completed_early_is_not_submitted_again(self, tmp_path):
        """A job stopped at its time limit, by SIGUSR1 or by the NaN check also ends
        COMPLETED; the supervisor stops and says how far the run got."""
        supervisor, scheduler, _ = _supervise(tmp_path, [["RUNNING", ("COMPLETED", 60)]])
        result = supervisor.run()
        assert not result.finished
        assert "newest checkpoint at step 60 of 100" in result.reason
        assert len(scheduler.commands("sbatch")) == 1

    @pytest.mark.parametrize("state", ["FAILED", "OUT_OF_MEMORY", "TIMEOUT", "CANCELLED"])
    def test_a_failure_stops_the_supervisor(self, tmp_path, state):
        supervisor, scheduler, _ = _supervise(tmp_path, [["RUNNING", state]])
        result = supervisor.run()
        assert not result.finished
        assert f"ended {state}" in result.reason
        assert len(scheduler.commands("sbatch")) == 1

    @pytest.mark.parametrize(
        "state", ["FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "PREEMPTED", "NODE_FAIL"]
    )
    def test_a_run_at_max_steps_is_finished_whatever_the_end_state(self, tmp_path, state):
        """A job that saved train.max_steps and then ended badly, as in its teardown, leaves
        nothing to train, so it is not submitted again."""
        supervisor, scheduler, _ = _supervise(tmp_path, [[("RUNNING", 100), state]])
        result = supervisor.run()
        assert result == SupervisorResult(True, result.reason, 0)
        assert f"ended {state}" in result.reason
        assert result.reason.endswith("is at step 100 of 100: finished")
        assert len(scheduler.commands("sbatch")) == 1

    def test_a_failure_names_its_exit_code(self, tmp_path):
        supervisor, _, _ = _supervise(tmp_path, [["FAILED"]])
        assert "ended FAILED (exit code 1:0)" in supervisor.run().reason

    def test_a_run_that_already_finished_submits_nothing(self, tmp_path):
        _save(tmp_path / "ckpt", 100)
        supervisor, scheduler, _ = _supervise(tmp_path, [])
        result = supervisor.run()
        assert result.finished
        assert scheduler.calls == []

    def test_a_failed_sbatch_stops_the_supervisor(self, tmp_path):
        """sbatch may have queued the job before it failed, so the supervisor does not retry."""

        def refuse(argv):
            raise SlurmError("sbatch exited with status 1: Socket timed out on send/recv")

        clock = FakeClock()
        supervisor = Supervisor(
            SCRIPT,
            CONFIG,
            [f"--checkpoint.dir={tmp_path}"],
            [8],
            slurm=Slurm(refuse, clock=clock, sleep=clock.sleep),
            clock=clock,
            sleep=clock.sleep,
        )
        result = supervisor.run()
        assert not result.finished
        assert "check squeue" in result.reason
        assert clock.sleeps == []

    def test_an_hour_without_a_state_stops_it(self, tmp_path):
        supervisor, scheduler, clock = _supervise(tmp_path, [[""]])
        result = supervisor.run()
        assert not result.finished
        assert "no state for job 100" in result.reason
        assert clock.now == 3600
        assert len(scheduler.commands("sacct")) == 3600 / POLL
        assert scheduler.commands("scancel") == []

    def test_the_hour_without_a_state_counts_from_the_last_state(self, tmp_path):
        """A job seen running for hours is not dropped at its first missing state."""
        supervisor, _, _ = _supervise(tmp_path, [["RUNNING"] * 12 + ["", ("COMPLETED", 100)]])
        assert supervisor.run().finished

    def test_a_long_poll_interval_reads_a_missing_state_again(self, tmp_path):
        """At an hour between checks, one missing state is not yet the hour without one."""
        supervisor, _, clock = _supervise(
            tmp_path, [["", ("COMPLETED", 100)]], poll_interval_sec=3600
        )
        assert supervisor.run().finished
        assert clock.now == 7200

    def test_a_long_poll_interval_waits_three_checks_without_a_state(self, tmp_path):
        supervisor, scheduler, clock = _supervise(tmp_path, [[""]], poll_interval_sec=3600)
        result = supervisor.run()
        assert not result.finished
        assert "no state for job 100 for 10800 s" in result.reason
        assert clock.now == 10800
        assert len(scheduler.commands("sacct")) == 3

    def test_a_sacct_error_is_read_again_at_the_next_poll(self, tmp_path):
        failures = iter([SlurmError("sacct exited with status 1: slurmdbd down")])
        supervisor, scheduler, _ = _supervise(tmp_path, [[("COMPLETED", 100)]])
        state = supervisor._slurm.state

        def flaky(job_id):
            error = next(failures, None)
            if error is not None:
                raise error
            return state(job_id)

        supervisor._slurm.state = flaky
        assert supervisor.run().finished


def _source(tmp_path: Path) -> tuple[Path, list[str], dict]:
    """Step 5 of another run, the override that starts this run from it with
    ``checkpoint.resume_path``, and the lineage this run's checkpoints record for it."""
    _save(tmp_path / "source", 5)
    source = tmp_path / "source" / "step_5"
    lineage = {"path": str(source.resolve()), "step": 5}
    return source, [f"--checkpoint.resume_path={source}"], lineage


REFUSED_AT_STARTUP = (
    "Submitted nothing, since a worker would refuse the checkpoint in checkpoint.dir at startup: "
)


class TestARunStartedFromResumePath:
    """``checkpoint.resume_path`` names source A; ``checkpoint.dir`` holds the run's own
    checkpoints, or another run's, which a worker's start refuses."""

    @pytest.mark.parametrize("source", ["kept", "removed"])
    def test_a_completed_run_whose_checkpoint_records_its_source_is_finished(
        self, tmp_path, source
    ):
        """The newest checkpoint is at train.max_steps and records the source, also once the
        source is gone from its path, moved aside here, as a worker's start compares the
        recorded path without reading it."""
        named, overrides, lineage = _source(tmp_path)
        _save(tmp_path / "ckpt", 100, lineage)
        if source == "removed":
            named.parent.rename(tmp_path / "moved")
            assert not named.exists()
        supervisor, scheduler, _ = _supervise(tmp_path, [], overrides=overrides)
        result = supervisor.run()
        assert result == SupervisorResult(True, result.reason, 0)
        assert result.reason.endswith("is at step 100 of 100: finished, nothing to submit")
        assert scheduler.calls == []

    @pytest.mark.parametrize(
        ("recorded", "found"),
        [
            (None, "records no source, so its run was not started from checkpoint.resume_path"),
            (
                {"path": "/runs/b/step_9", "step": 9},
                "continues a run started from '/runs/b/step_9'",
            ),
        ],
        ids=["missing", "conflicting"],
    )
    @pytest.mark.parametrize("step", [100, 50], ids=["completed", "short_of_max_steps"])
    def test_another_runs_checkpoint_is_refused_before_any_submission(
        self, tmp_path, recorded, found, step
    ):
        """An unrelated run's checkpoint in checkpoint.dir, at train.max_steps or short of it,
        records no source or another one: the supervisor neither counts the run finished nor
        submits a worker, which would refuse that checkpoint at startup, and says why."""
        _, overrides, _ = _source(tmp_path)
        _save(tmp_path / "ckpt", step, recorded)
        supervisor, scheduler, _ = _supervise(tmp_path, [], overrides=overrides)
        result = supervisor.run()
        assert result == SupervisorResult(False, result.reason, 0)
        assert result.reason.startswith(REFUSED_AT_STARTUP)
        assert found in result.reason
        assert f"step_{step}" in result.reason
        assert scheduler.calls == []

    def test_a_worker_whose_checkpoints_record_the_source_finishes_the_run(self, tmp_path):
        """checkpoint.dir starts empty, so the first job starts from the source, and the
        checkpoint it saves at train.max_steps records it."""
        _, overrides, lineage = _source(tmp_path)
        supervisor, scheduler, _ = _supervise(
            tmp_path, [["RUNNING", ("COMPLETED", 100)]], overrides=overrides, lineage=lineage
        )
        result = supervisor.run()
        assert result == SupervisorResult(True, result.reason, 0)
        assert "Job 100 completed and the newest checkpoint is at step 100" in result.reason
        assert len(scheduler.commands("sbatch")) == 1

    @pytest.mark.parametrize("end", ["COMPLETED", "FAILED"])
    def test_the_check_comes_first_once_a_job_ends(self, tmp_path, end):
        """A job the supervisor adopted ends while checkpoint.dir holds another run's checkpoint
        at train.max_steps, which records no source: the run is not finished, and nothing is
        submitted."""
        _, overrides, _ = _source(tmp_path)
        supervisor, scheduler, _ = _supervise(
            tmp_path,
            [],
            existing={"555": ["RUNNING", (end, 100)]},
            job_id="555",
            overrides=overrides,
        )
        result = supervisor.run()
        assert result == SupervisorResult(False, result.reason, 0)
        ended = "completed" if end == "COMPLETED" else "ended FAILED (exit code 1:0)"
        assert result.reason.startswith(f"Job 555 {ended}, but the supervisor does not count")
        assert "a worker would refuse the checkpoint in checkpoint.dir at startup" in result.reason
        assert "records no source" in result.reason
        assert scheduler.commands("sbatch") == []


class TestTimeLimit:
    def test_a_job_that_completed_at_its_time_limit_is_submitted_again(
        self, tmp_path, monkeypatch, caplog
    ):
        """The worker saves and exits before SLURM ends it, so it completes short of
        train.max_steps; the next job resumes and finishes the run."""
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        at_limit = ("COMPLETED", 50, LIMIT_SEC - 900, LIMIT_MIN)
        supervisor, scheduler, clock = _supervise(
            tmp_path, [[("RUNNING", 40), at_limit], [("COMPLETED", 100)]]
        )
        with caplog.at_level(logging.WARNING):
            result = supervisor.run()
        assert result == SupervisorResult(True, result.reason, 1)
        assert scheduler.nodes() == [8, 8]
        assert len(scheduler.commands("sacct")) == 3
        assert clock.sleeps == [POLL] * 3
        assert (
            f"Job 100 completed at its time limit ({LIMIT_SEC - 900} s of {LIMIT_SEC} s) with the "
            f"newest checkpoint at step 50 of 100; submitting it again (restart 1 of 10)"
        ) in caplog.text

    def test_a_job_that_completed_well_before_its_limit_stops(self, tmp_path):
        """A stop on SIGUSR1 or on the NaN check is not submitted again."""
        early = ("COMPLETED", 50, LIMIT_SEC - 901, LIMIT_MIN)
        supervisor, scheduler, _ = _supervise(tmp_path, [[early]])
        result = supervisor.run()
        assert not result.finished
        assert f"well before its {LIMIT_SEC} s time limit" in result.reason
        assert len(scheduler.commands("sbatch")) == 1

    @pytest.mark.parametrize("limit", ["UNLIMITED", "Partition_Limit", ""])
    def test_a_job_whose_limit_is_unknown_stops(self, tmp_path, limit):
        supervisor, scheduler, _ = _supervise(tmp_path, [[("COMPLETED", 50, LIMIT_SEC, limit)]])
        result = supervisor.run()
        assert not result.finished
        assert "SLURM gives no time limit for it" in result.reason
        assert len(scheduler.commands("sbatch")) == 1

    @pytest.mark.parametrize("state", ["FAILED", "TIMEOUT"])
    def test_a_save_that_missed_the_limit_stops(self, tmp_path, state):
        """A worker whose emergency save did not finish before the limit ends FAILED or
        TIMEOUT at that limit, and only a completion there is submitted again."""
        supervisor, scheduler, _ = _supervise(tmp_path, [[(state, 50, LIMIT_SEC, LIMIT_MIN)]])
        result = supervisor.run()
        assert not result.finished
        assert f"Job 100 ended {state}" in result.reason
        assert len(scheduler.commands("sbatch")) == 1

    def test_a_stop_at_the_time_limit_counts_against_max_restarts(self, tmp_path):
        at_limit = ("COMPLETED", 50, LIMIT_SEC, LIMIT_MIN)
        supervisor, scheduler, _ = _supervise(tmp_path, [[at_limit], [at_limit]], max_restarts=1)
        result = supervisor.run()
        assert not result.finished
        assert result.restarts == 1
        assert result.reason.startswith("Job 101 completed at its time limit")
        assert result.reason.endswith("after 1 restarts, the most max_restarts allows")
        assert len(scheduler.commands("sbatch")) == 2

    def test_max_steps_wins_over_the_time_limit(self, tmp_path):
        at_limit = ("COMPLETED", 100, LIMIT_SEC, LIMIT_MIN)
        supervisor, scheduler, _ = _supervise(tmp_path, [[at_limit]])
        result = supervisor.run()
        assert result == SupervisorResult(True, result.reason, 0)
        assert len(scheduler.commands("sbatch")) == 1


class TestPollingPolicy:
    @pytest.mark.parametrize("seconds", [0.0, 30.0, 59.9, math.nan])
    def test_polling_more_than_once_a_minute_is_refused(self, tmp_path, seconds):
        with pytest.raises(ValueError, match="at most once a minute"):
            _supervise(tmp_path, [], poll_interval_sec=seconds)

    def test_once_a_minute_is_allowed(self, tmp_path):
        supervisor, scheduler, clock = _supervise(
            tmp_path, [["RUNNING", ("COMPLETED", 100)]], poll_interval_sec=MIN_POLL_INTERVAL_SEC
        )
        assert supervisor.run().finished
        assert clock.sleeps == [MIN_POLL_INTERVAL_SEC] * 2

    def test_the_default_is_every_ten_minutes(self, tmp_path):
        supervisor, _, _ = _supervise(tmp_path, [])
        assert supervisor.poll_interval_sec == DEFAULT_POLL_INTERVAL_SEC == 600

    def test_each_read_of_the_state_follows_a_full_interval(self, tmp_path):
        """sacct runs only after a sleep of the whole interval, also around a step-down and a
        resubmission."""
        supervisor, scheduler, clock = _supervise(
            tmp_path,
            [["PENDING"], ["PREEMPTED"], ["RUNNING", ("COMPLETED", 100)]],
            nodes=(8, 4),
            pending_limit_sec=POLL,
        )
        assert supervisor.run().finished
        assert scheduler.nodes() == [8, 4, 8]
        assert len(scheduler.commands("sacct")) == 4
        assert clock.sleeps == [POLL] * 4

    def test_sbatch_calls_start_a_second_apart(self):
        clock = FakeClock()
        slurm = Slurm(lambda argv: "7\n", clock=clock, sleep=clock.sleep)
        assert slurm.submit(SCRIPT, [CONFIG], 2) == "7"
        assert clock.sleeps == []
        slurm.submit(SCRIPT, [CONFIG], 2)
        assert clock.sleeps == [MIN_SUBMIT_GAP_SEC] == [1.0]
        clock.now += 5.0
        slurm.submit(SCRIPT, [CONFIG], 2)
        assert clock.sleeps == [1.0]


class TestFixedSize:
    def test_several_sizes_need_the_rank_state_flag(self, tmp_path):
        """Auto-resume refuses another world size without the flag, so a stepped-down job
        would fail at its resume."""
        with pytest.raises(ValueError, match="need checkpoint.ignore_rank_state_mismatch = true"):
            _supervise(tmp_path, [], nodes=(8, 4), resizable=False)

    def test_one_size_needs_no_flag(self, tmp_path):
        supervisor, _, _ = _supervise(tmp_path, [], nodes=(8,), resizable=False)
        assert supervisor.nodes == [8]

    def test_a_mixture_can_step_down(self, tmp_path):
        """A weighted mixture saves a position in one global sample order, which resumes on
        any data-parallel size, so it takes several node counts with the flag."""
        supervisor, _, _ = _supervise(tmp_path, [], config=_mixture_config(tmp_path), nodes=(8, 4))
        assert supervisor._config.data.datasets
        assert fixed_size_reason(supervisor._config) is None
        assert supervisor.nodes == [8, 4]

    def test_a_mixture_still_needs_the_rank_state_flag(self, tmp_path):
        with pytest.raises(ValueError, match="need checkpoint.ignore_rank_state_mismatch = true"):
            _supervise(
                tmp_path, [], config=_mixture_config(tmp_path), nodes=(8, 4), resizable=False
            )

    def test_a_stream_cannot_step_down(self, tmp_path):
        with pytest.raises(ValueError, match="streams data.hf_dataset_name"):
            _supervise(
                tmp_path,
                [],
                nodes=(8, 4),
                overrides=["--data.hf_dataset_name=org/corpus", "--data.hf_streaming=true"],
            )

    def test_a_stream_keeps_its_one_size(self, tmp_path):
        supervisor, scheduler, _ = _supervise(
            tmp_path,
            [["PENDING"] * 4 + ["PREEMPTED"], [("COMPLETED", 100)]],
            overrides=["--data.hf_dataset_name=org/corpus", "--data.hf_streaming=true"],
            nodes=(8,),
            pending_limit_sec=POLL,
        )
        assert supervisor.run().finished
        assert scheduler.nodes() == [8, 8]
        assert scheduler.commands("scancel") == []

    def test_a_single_dataset_or_no_data_can_change_size(self):
        assert fixed_size_reason(load_config(CONFIG, cli_args=[])) is None
        assert (
            fixed_size_reason(load_config(CONFIG, cli_args=["--data.dataset_path=/data/a"])) is None
        )
        assert (
            fixed_size_reason(load_config(CONFIG, cli_args=["--data.hf_dataset_name=org/corpus"]))
            is None
        )

    @pytest.mark.parametrize("nodes", [(), (4, 8), (8, 8), (8, 0)])
    def test_nodes_must_decrease(self, tmp_path, nodes):
        with pytest.raises(ValueError, match="largest first"):
            _supervise(tmp_path, [], nodes=nodes)

    def test_a_vlm_run_can_change_size(self, tmp_path):
        """A VLM run reads its data in a global sample order, so it takes several node
        counts."""
        path = tmp_path / "vlm.toml"
        path.write_text(
            "[model]\ndim = 64\nn_layers = 2\nn_heads = 4\nn_kv_heads = 4\nvocab_size = 256\n"
            'max_seq_len = 128\n\n[vision_encoder]\ntype = "random"\nnum_tokens = 16\n\n'
            '[vlm]\narch = "joint_decoder"\nmax_text_len = 32\n\n'
            '[data]\nhf_dataset_name = "org/captions"\n'
        )
        supervisor, _, _ = _supervise(tmp_path, [], config=str(path), nodes=(8, 4))
        assert supervisor._config.is_vlm
        assert fixed_size_reason(supervisor._config) is None
        assert supervisor.nodes == [8, 4]


class TestSettings:
    def test_a_negative_max_restarts_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="max_restarts must be 0 or more, got -1"):
            _supervise(tmp_path, [], max_restarts=-1)

    @pytest.mark.parametrize("seconds", [-1.0, math.nan])
    def test_a_negative_or_unknown_pending_limit_is_refused(self, tmp_path, seconds):
        with pytest.raises(ValueError, match="pending_limit_sec must be 0 or more"):
            _supervise(tmp_path, [], pending_limit_sec=seconds)

    @pytest.mark.parametrize("job_id", ["", "abc", "4242;cluster", "4242_1"])
    def test_a_job_id_that_is_not_a_number_is_refused(self, tmp_path, job_id):
        """An ID with a cluster suffix, as sbatch prints it, or an array task's, is not a job
        the supervisor can watch with sacct."""
        with pytest.raises(ValueError, match="job_id must be a SLURM job ID"):
            _supervise(tmp_path, [], job_id=job_id)


class TestAdoptedJob:
    def test_a_given_job_is_watched_instead_of_submitting_one(self, tmp_path):
        supervisor, scheduler, _ = _supervise(
            tmp_path,
            [[("COMPLETED", 100)]],
            existing={"555": ["RUNNING", "PREEMPTED"]},
            job_id="555",
        )
        assert supervisor.job_id == "555"
        assert supervisor.run().finished
        assert [call[0] for call in scheduler.calls[:3]] == ["sacct", "sacct", "sbatch"]
        assert scheduler.nodes() == [8]

    def test_a_given_job_that_completed_at_its_time_limit_is_submitted_again(self, tmp_path):
        supervisor, scheduler, _ = _supervise(
            tmp_path,
            [[("COMPLETED", 100)]],
            existing={"555": [("COMPLETED", 50, LIMIT_SEC, LIMIT_MIN)]},
            job_id="555",
            nodes=(8, 4),
        )
        result = supervisor.run()
        assert result == SupervisorResult(True, result.reason, 1)
        assert scheduler.nodes() == [8]

    def test_a_given_job_that_is_cancelled_stops(self, tmp_path):
        """The supervisor tried no cancel for a job it did not submit, so it does not take a
        cancel by someone else for a step-down."""
        supervisor, scheduler, _ = _supervise(
            tmp_path,
            [],
            existing={"555": ["PENDING", "PENDING", "CANCELLED"]},
            job_id="555",
            nodes=(8, 4),
            pending_limit_sec=POLL,
        )
        result = supervisor.run()
        assert not result.finished
        assert "Job 555 ended CANCELLED" in result.reason
        assert scheduler.commands("sbatch") == scheduler.commands("scancel") == []

    def test_a_given_job_is_not_stepped_down(self, tmp_path):
        """The supervisor did not choose its size, so it waits for it."""
        supervisor, scheduler, _ = _supervise(
            tmp_path,
            [],
            existing={"555": ["PENDING"] * 5 + [("COMPLETED", 100)]},
            job_id="555",
            nodes=(8, 4),
            pending_limit_sec=POLL,
        )
        assert supervisor.run().finished
        assert scheduler.commands("scancel") == scheduler.commands("sbatch") == []


class TestSlurmCommands:
    def test_sbatch_sets_nodes_and_no_requeue_after_the_given_options(self):
        calls = []
        slurm = Slurm(lambda argv: calls.append(list(argv)) or "42;cluster\n")
        job_id = slurm.submit(SCRIPT, [CONFIG, "--train.max_steps=9"], 4, ["--partition=p"])
        assert job_id == "42"
        assert calls == [
            [
                "sbatch",
                "--partition=p",
                "--parsable",
                "--no-requeue",
                "--nodes=4",
                SCRIPT,
                CONFIG,
                "--train.max_steps=9",
            ]
        ]

    def test_sbatch_without_a_job_id_raises(self):
        with pytest.raises(SlurmError, match="instead of a job ID"):
            Slurm(lambda argv: "Submitted batch job\n").submit(SCRIPT, [], 1)

    def test_sacct_reads_the_state_and_exit_code(self):
        calls = []
        printed = "42|CANCELLED by 1234|0:15\n"
        state = Slurm(lambda argv: calls.append(list(argv)) or printed).state("42")
        assert state is not None
        assert (state.state, state.exit_code) == ("CANCELLED", "0:15")
        assert calls[0][:3] == ["sacct", "--jobs", "42"]
        assert "--allocations" in calls[0]

    def test_sacct_reads_the_run_time_and_the_time_limit(self):
        calls = []
        printed = "42|COMPLETED|0:0|172740|2880\n"
        state = Slurm(lambda argv: calls.append(list(argv)) or printed).state("42")
        assert state == JobState("COMPLETED", "0:0", 172740, 172800)
        assert "--format=JobID,State,ExitCode,ElapsedRaw,TimelimitRaw" in calls[0]
        unlimited = Slurm(lambda argv: "42|COMPLETED|0:0|172740|UNLIMITED\n").state("42")
        assert unlimited == JobState("COMPLETED", "0:0", 172740, None)

    def test_sacct_without_a_record_gives_none(self):
        assert Slurm(lambda argv: "").state("42") is None
        assert Slurm(lambda argv: "43|RUNNING|0:0\n").state("42") is None

    def test_scancel_names_the_job(self):
        calls = []
        Slurm(lambda argv: calls.append(list(argv)) or "").cancel("42")
        assert calls == [["scancel", "42"]]

    def test_commands_run_without_the_jobs_slurm_variables(self, monkeypatch):
        """Variables that describe the supervisor's own job do not reach the worker's srun."""
        seen = {}

        def fake_run(argv, **kwargs):
            seen.update(kwargs["env"])
            return subprocess.CompletedProcess(argv, 0, stdout="ok\n", stderr="")

        monkeypatch.setattr(supervisor_module.subprocess, "run", fake_run)
        monkeypatch.setenv("SLURM_JOB_ID", "1")
        monkeypatch.setenv("SLURM_MEM_PER_CPU", "4000")
        monkeypatch.setenv("SLURM_CONF", "/etc/slurm/slurm.conf")
        monkeypatch.setenv("KEMPNERFORGE_SHUTDOWN_LEAD_SEC", "300")
        assert run_slurm(["sacct", "--jobs", "1"]) == "ok\n"
        assert "SLURM_JOB_ID" not in seen
        assert "SLURM_MEM_PER_CPU" not in seen
        assert seen["SLURM_CONF"] == "/etc/slurm/slurm.conf"
        assert seen["KEMPNERFORGE_SHUTDOWN_LEAD_SEC"] == "300"

    @pytest.mark.parametrize(
        "error",
        [
            FileNotFoundError(2, "No such file or directory", "sbatch"),
            subprocess.TimeoutExpired(["sacct"], 300),
        ],
        ids=["not-installed", "timed-out"],
    )
    def test_a_command_that_cannot_start_or_finish_raises(self, monkeypatch, error):
        """A missing SLURM command, or one that runs past five minutes, raises SlurmError, the
        error the supervisor handles."""

        def fail(argv, **kwargs):
            raise error

        monkeypatch.setattr(supervisor_module.subprocess, "run", fail)
        with pytest.raises(SlurmError, match="failed: ") as raised:
            run_slurm(["sacct", "--jobs", "1"])
        assert raised.value.__cause__ is error

    def test_a_sacct_that_times_out_is_read_again_at_the_next_check(self, tmp_path, monkeypatch):
        """Through run_slurm, a sacct past its timeout does not stop the supervisor, which
        reads the state again at its next check."""
        checkpoint_dir = tmp_path / "ckpt"
        answers = iter(
            [
                subprocess.CompletedProcess(["sbatch"], 0, "100\n", ""),
                subprocess.TimeoutExpired(["sacct"], 300),
                subprocess.CompletedProcess(["sacct"], 0, "100|COMPLETED|0:0|600|2880\n", ""),
            ]
        )

        def run(argv, **kwargs):
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            if argv[0] == "sacct":
                _save(checkpoint_dir, 100)
            return answer

        monkeypatch.setattr(supervisor_module.subprocess, "run", run)
        clock = FakeClock()
        supervisor = Supervisor(
            SCRIPT,
            CONFIG,
            [f"--checkpoint.dir={checkpoint_dir}", "--train.max_steps=100"],
            [8],
            slurm=Slurm(run_slurm, clock=clock, sleep=clock.sleep),
            clock=clock,
            sleep=clock.sleep,
        )
        result = supervisor.run()
        assert result == SupervisorResult(True, result.reason, 0)
        assert clock.now == 2 * POLL

    def test_a_failing_command_raises(self, monkeypatch):
        monkeypatch.setattr(
            supervisor_module.subprocess,
            "run",
            lambda argv, **kwargs: subprocess.CompletedProcess(argv, 1, "", "Invalid job id\n"),
        )
        with pytest.raises(SlurmError, match="exited with status 1: Invalid job id"):
            run_slurm(["scancel", "1"])


def _supervise_script():
    """``scripts/supervise.py`` as a module."""
    spec = importlib.util.spec_from_file_location(
        "kempnerforge_supervise", ROOT / "scripts" / "supervise.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestSuperviseScript:
    def test_a_poll_interval_under_a_minute_exits_with_usage_error(self, capsys):
        script = _supervise_script()
        with pytest.raises(SystemExit) as stopped:
            script.main(["--nodes=4", "--poll-interval-sec=30", SCRIPT, CONFIG])
        assert stopped.value.code == 2
        assert "at most once a minute" in capsys.readouterr().err

    @pytest.mark.parametrize("finished,code", [(True, 0), (False, 1)])
    def test_options_and_overrides_reach_the_supervisor(self, monkeypatch, finished, code):
        script = _supervise_script()
        built = {}

        class Recorder:
            job_id = None

            def __init__(self, *args, **kwargs):
                built.update(args=args, kwargs=kwargs)

            def run(self):
                return SupervisorResult(finished, "reason", 0)

        monkeypatch.setattr(script, "Supervisor", Recorder)
        handler = signal.getsignal(signal.SIGTERM)
        argv = [
            "--nodes=8,4,2",
            "--max-restarts=20",
            "--sbatch-arg=--partition=p",
            "--sbatch-arg=--time=3-00:00:00",
            SCRIPT,
            CONFIG,
            "--train.max_steps=50000",
            "--data.dataset_path=/data/a",
        ]
        assert script.main(argv) == code
        assert signal.getsignal(signal.SIGTERM) is handler
        assert built["args"] == (
            SCRIPT,
            CONFIG,
            ["--train.max_steps=50000", "--data.dataset_path=/data/a"],
            [8, 4, 2],
        )
        assert built["kwargs"]["max_restarts"] == 20
        assert built["kwargs"]["sbatch_args"] == ["--partition=p", "--time=3-00:00:00"]
        assert built["kwargs"]["poll_interval_sec"] == DEFAULT_POLL_INTERVAL_SEC

    def test_the_first_sigterm_stops_the_supervisor_and_the_rest_are_ignored(self):
        script = _supervise_script()
        previous = signal.getsignal(signal.SIGTERM)
        try:
            with pytest.raises(SystemExit) as stopped:
                script._exit_on_signal(signal.SIGTERM, None)
            assert stopped.value.code == 128 + signal.SIGTERM
            assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
        finally:
            signal.signal(signal.SIGTERM, previous)

    def test_a_second_sigterm_still_lets_it_name_the_job_it_leaves(self, monkeypatch):
        """In a batch job the supervisor gets SIGTERM from SLURM and again from uv run; the
        second arrives while it writes the message."""
        script = _supervise_script()
        warned = []

        class Stopped:
            job_id = "77"

            def __init__(self, *args, **kwargs):
                pass

            def run(self):
                script._exit_on_signal(signal.SIGTERM, None)

        def warn(message):
            os.kill(os.getpid(), signal.SIGTERM)
            warned.append(message)

        def unexpected(signum, frame):
            raise AssertionError("a SIGTERM reached the test's own handler")

        monkeypatch.setattr(script, "Supervisor", Stopped)
        monkeypatch.setattr(script.logger, "warning", warn)
        previous = signal.signal(signal.SIGTERM, unexpected)
        try:
            with pytest.raises(SystemExit) as stopped:
                script.main(["--nodes=4", SCRIPT, CONFIG])
        finally:
            signal.signal(signal.SIGTERM, previous)
        assert stopped.value.code == 128 + signal.SIGTERM
        assert len(warned) == 1
        assert "start the supervisor with --job-id=77" in warned[0]

    def test_a_stopped_supervisor_names_the_job_it_leaves(self, monkeypatch, caplog):
        """SIGTERM at the supervisor's own time limit leaves the worker running, and the log
        says how to watch it again."""
        script = _supervise_script()

        class Stopped:
            job_id = "77"

            def __init__(self, *args, **kwargs):
                pass

            def run(self):
                raise SystemExit(143)

        monkeypatch.setattr(script, "Supervisor", Stopped)
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        with caplog.at_level(logging.WARNING), pytest.raises(SystemExit) as stopped:
            script.main(["--nodes=4", SCRIPT, CONFIG])
        assert stopped.value.code == 143
        assert "start the supervisor with --job-id=77" in caplog.text
