"""Resubmit a training job that SLURM preempted, on fewer nodes while the queue is full.

A ``Supervisor`` runs on a long-lived CPU allocation. It submits the training job (the
worker), reads the worker's state from ``sacct`` once per poll interval, and when the worker
ends preempted or on a node failure, submits it again. The new job resumes from the newest
checkpoint in ``checkpoint.dir`` through auto-resume (``resolve_resume_path``), and DCP loads
that checkpoint on another number of GPUs, which ``checkpoint.ignore_rank_state_mismatch``
allows. Each submission asks for the first node count in the list; a job still pending
``pending_limit_sec`` after its submission is cancelled and submitted again with the next
smaller count. The supervisor stops when a worker ends with the newest checkpoint at
``train.max_steps``, whatever its end state, when the worker ends any other way, or after
``max_restarts`` resubmissions.

Every SLURM command goes through one runner, ``run_slurm`` unless a test passes a fake
scheduler. As FASRC asks of a program that submits and watches jobs, the supervisor reads job
states from ``sacct``, at most once a minute and every 10 minutes by default, and starts an
``sbatch`` at least a second after the previous one returned.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from kempnerforge.config.job import JobConfig
from kempnerforge.config.loader import load_config
from kempnerforge.resilience.elastic import resolve_resume_path

logger = logging.getLogger(__name__)

MIN_POLL_INTERVAL_SEC = 60.0
DEFAULT_POLL_INTERVAL_SEC = 600.0
MIN_SUBMIT_GAP_SEC = 1.0
RESUBMIT_STATES = frozenset({"PREEMPTED", "NODE_FAIL", "BOOT_FAIL"})

_WAITING = frozenset({"PENDING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD"})
_RUNNING = frozenset(
    {
        "RUNNING",
        "COMPLETING",
        "CONFIGURING",
        "RESIZING",
        "SIGNALING",
        "STAGE_OUT",
        "STOPPED",
        "SUSPENDED",
    }
)
_COMMAND_TIMEOUT_SEC = 300.0
_NO_STATE_LIMIT_SEC = 3600.0

Runner = Callable[[Sequence[str]], str]


class SlurmError(RuntimeError):
    """A SLURM command failed, or printed something the supervisor cannot read."""


def run_slurm(argv: Sequence[str]) -> str:
    """Run a SLURM command and return what it printed.

    The command gets this process's environment without its ``SLURM_*`` variables, except
    ``SLURM_CONF``. In the supervisor's own job those describe that job, ``sbatch`` passes the
    environment on to the worker, and ``srun`` reads ``SLURM_*`` variables as options for its
    job step, so the supervisor's request would mix into the worker's: a supervisor job that
    asked for ``--mem-per-cpu``, for one, would leave ``SLURM_MEM_PER_CPU`` beside the worker's
    own ``SLURM_MEM_PER_NODE``, which ``srun`` refuses.

    Raises:
        SlurmError: The command could not start, ran for more than five minutes, or exited
            with a nonzero status.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_") or k == "SLURM_CONF"}
    command = shlex.join(argv)
    try:
        done = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            env=env,
            timeout=_COMMAND_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SlurmError(f"{command} failed: {error}") from error
    if done.returncode != 0:
        raise SlurmError(f"{command} exited with status {done.returncode}: {done.stderr.strip()}")
    return done.stdout


@dataclass(frozen=True)
class JobState:
    """A job's state as ``sacct`` reports it, such as ``PENDING``, and its exit code, ``1:0``."""

    state: str
    exit_code: str = ""


class Slurm:
    """The ``sbatch``, ``sacct`` and ``scancel`` commands of a supervisor, through one runner.

    ``runner`` takes a command as a list of arguments and returns what it printed, raising
    ``SlurmError`` when the command fails; a test passes a fake scheduler. ``submit`` sleeps
    when needed so that an ``sbatch`` starts at least ``MIN_SUBMIT_GAP_SEC`` after the previous
    one returned.
    """

    def __init__(
        self,
        runner: Runner = run_slurm,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._run = runner
        self._clock = clock
        self._sleep = sleep
        self._last_submit: float | None = None

    def submit(
        self, script: str, script_args: Sequence[str], nodes: int, sbatch_args: Sequence[str] = ()
    ) -> str:
        """Submit ``script`` on ``nodes`` nodes and return the job ID.

        The options the supervisor sets come after ``sbatch_args``, so they win over a repeat
        there and over the script's ``#SBATCH`` lines: ``--nodes``, and ``--no-requeue``, so
        that a preempted job ends as ``PREEMPTED`` instead of returning to the queue at its size.

        Raises:
            SlurmError: ``sbatch`` failed or printed no job ID. It may still have queued the
                job, so the caller must not submit again blindly.
        """
        if self._last_submit is not None:
            wait = self._last_submit + MIN_SUBMIT_GAP_SEC - self._clock()
            if wait > 0:
                self._sleep(wait)
        argv = [
            "sbatch",
            *sbatch_args,
            "--parsable",
            "--no-requeue",
            f"--nodes={nodes}",
            script,
            *script_args,
        ]
        try:
            printed = self._run(argv)
        finally:
            self._last_submit = self._clock()
        job_id = printed.strip().split(";")[0]
        if not job_id.isdigit():
            raise SlurmError(f"sbatch printed {printed.strip()!r} instead of a job ID")
        return job_id

    def state(self, job_id: str) -> JobState | None:
        """The job's state from ``sacct``, or None while SLURM's accounting has no record of it."""
        printed = self._run(
            [
                "sacct",
                "--jobs",
                job_id,
                "--allocations",
                "--noheader",
                "--parsable2",
                "--format=JobID,State,ExitCode",
            ]
        )
        for line in printed.splitlines():
            fields = line.strip().split("|")
            if len(fields) >= 2 and fields[0] == job_id and fields[1].strip():
                return JobState(fields[1].split()[0], fields[2] if len(fields) > 2 else "")
        return None

    def cancel(self, job_id: str) -> None:
        """Cancel the job."""
        self._run(["scancel", job_id])


def fixed_size_reason(config: JobConfig) -> str | None:
    """Why the run's data position resumes only on the data-parallel size that saved it.

    Follows ``build_data_pipeline``. A weighted ``[[data.datasets]]`` mixture saves each rank's
    own count, and a ``data.hf_streaming`` stream saves a count of batches in a split that
    depends on the data-parallel size, so the loader refuses either on another size. A single
    dataset, the dataset of a VLM run and a run without data save a position in the epoch's
    global sample order, which resumes on any size, and give None.
    """
    if config.is_vlm:
        return None
    if config.data.datasets:
        return (
            "it reads a [[data.datasets]] mixture, whose saved data position counts each "
            "data-parallel rank's own samples"
        )
    if not config.data.dataset_path and config.data.hf_dataset_name and config.data.hf_streaming:
        return (
            "it streams data.hf_dataset_name (data.hf_streaming), whose saved position counts "
            "batches of a split that depends on the data-parallel size"
        )
    return None


def newest_checkpoint_step(config: JobConfig) -> int | None:
    """The step of the checkpoint that auto-resume would load from ``checkpoint.dir``.

    None when there is none, or when its directory is not named ``step_N``.
    """
    num_stages = config.distributed.pp if config.distributed.pp > 1 else None
    path = resolve_resume_path(config.checkpoint.dir, num_stages)
    match = re.fullmatch(r"step_(\d+)", path.name) if path is not None else None
    return int(match.group(1)) if match else None


def _exit_code(status: JobState) -> str:
    """`` (exit code 1:0)`` for a state that has one, else nothing."""
    return f" (exit code {status.exit_code})" if status.exit_code else ""


@dataclass(frozen=True)
class SupervisorResult:
    """How a supervised run ended.

    ``finished`` is True when the newest checkpoint reached ``train.max_steps``. ``reason``
    says why the supervisor stopped, and ``restarts`` counts its resubmissions after a
    preemption or a node failure.
    """

    finished: bool
    reason: str
    restarts: int


@dataclass
class _Job:
    """A worker job: its ID, and the index in ``nodes`` it was submitted at (None if adopted)."""

    job_id: str
    index: int | None


class Supervisor:
    """Submit a training job and submit it again after a preemption or a node failure.

    Every job runs ``script`` with ``config_path`` and ``overrides`` as its arguments, as
    ``scripts/slurm/multinode.sh`` takes them, so each one trains the same config and resumes
    from the newest checkpoint in its ``checkpoint.dir``. A submission asks for ``nodes[0]``
    nodes. A job still waiting in the queue ``pending_limit_sec`` after its submission is
    cancelled and submitted with the next count in ``nodes``, down to the last. A job that ends
    ``PREEMPTED``, ``NODE_FAIL`` or ``BOOT_FAIL`` is submitted again at ``nodes[0]``, up to
    ``max_restarts`` times; the step-down does not count. ``run`` reports the run finished
    when a job ends, in any state, with the newest checkpoint at ``train.max_steps``. Short of
    that it stops when the job completes, since a stop at the time limit, on ``SIGUSR1`` or on
    the NaN check also ends ``COMPLETED``, and when it ends in any other state, failed, timed
    out or cancelled, and leaves the run as it is.

    The config is loaded here, as the worker loads it, to read ``checkpoint.dir``,
    ``train.max_steps`` and whether the run can change size. Several node counts need
    ``checkpoint.ignore_rank_state_mismatch``, without which auto-resume refuses another world
    size, and data that resumes on another data-parallel size (``fixed_size_reason``).

    Args:
        script: The batch script to submit.
        config_path: The training config, the script's first argument.
        overrides: Config overrides (``--section.key=value``), the script's other arguments.
        nodes: The node counts to ask for, largest first, each once.
        max_restarts: How many times to resubmit after a preemption or a node failure.
        pending_limit_sec: How long a job may wait in the queue before the step-down.
        poll_interval_sec: Seconds between two reads of the job's state, at least
            ``MIN_POLL_INTERVAL_SEC``.
        sbatch_args: More ``sbatch`` options, such as ``--partition=<name>``.
        job_id: A worker job to watch first instead of submitting one, such as one that a
            previous supervisor left running. Its size is not known, so it is not stepped down.
        slurm: The SLURM commands; by default ``run_slurm`` runs them with ``clock`` and
            ``sleep``.
        clock: Monotonic time in seconds.
        sleep: Sleeps for a number of seconds.

    Raises:
        ValueError: A setting out of range, ``nodes`` empty or not decreasing, or more than one
            node count for a run that cannot change size.
    """

    def __init__(
        self,
        script: str,
        config_path: str,
        overrides: Sequence[str],
        nodes: Sequence[int],
        *,
        max_restarts: int = 10,
        pending_limit_sec: float = 3600.0,
        poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
        sbatch_args: Sequence[str] = (),
        job_id: str | None = None,
        slurm: Slurm | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        nodes = list(nodes)
        if not nodes or any(n < 1 for n in nodes) or nodes != sorted(set(nodes), reverse=True):
            raise ValueError(
                f"nodes must list positive node counts, largest first, each once; got {nodes}"
            )
        if not poll_interval_sec >= MIN_POLL_INTERVAL_SEC:
            raise ValueError(
                f"poll_interval_sec is {poll_interval_sec:g}, but the supervisor reads SLURM at "
                f"most once a minute, the most FASRC allows a program that watches jobs: use "
                f"{MIN_POLL_INTERVAL_SEC:g} or more ({DEFAULT_POLL_INTERVAL_SEC:g} by default)"
            )
        if max_restarts < 0:
            raise ValueError(f"max_restarts must be 0 or more, got {max_restarts}")
        if not pending_limit_sec >= 0:
            raise ValueError(f"pending_limit_sec must be 0 or more, got {pending_limit_sec:g}")
        if job_id is not None and not job_id.isdigit():
            raise ValueError(f"job_id must be a SLURM job ID, got {job_id!r}")
        config = load_config(config_path, cli_args=list(overrides))
        reason = fixed_size_reason(config)
        if reason is not None and len(nodes) > 1:
            raise ValueError(
                f"This run cannot change size: {reason}, so it resumes only on the "
                f"data-parallel size that saved it. Give one node count instead of {nodes}."
            )
        if len(nodes) > 1 and not config.checkpoint.ignore_rank_state_mismatch:
            raise ValueError(
                f"Several node counts ({nodes}) need checkpoint.ignore_rank_state_mismatch = "
                f"true: a job on another number of nodes resumes on another world size, which "
                f"auto-resume refuses without it. With it, such a resume keeps the step, model, "
                f"optimizer, scheduler and data position, and restarts the random streams from "
                f"the run's seeds."
            )
        self.script = script
        self.nodes = nodes
        self.max_restarts = max_restarts
        self.pending_limit_sec = pending_limit_sec
        self.poll_interval_sec = poll_interval_sec
        self.sbatch_args = list(sbatch_args)
        self.restarts = 0
        self._config = config
        self._script_args = [config_path, *overrides]
        self._slurm = slurm or Slurm(clock=clock, sleep=sleep)
        self._clock = clock
        self._sleep = sleep
        self._job = _Job(job_id, None) if job_id is not None else None
        self._waiting_since: float | None = None
        self._last_state_at = clock()

    @property
    def job_id(self) -> str | None:
        """The worker job being watched, None before the first submission."""
        return self._job.job_id if self._job is not None else None

    def run(self) -> SupervisorResult:
        """Watch the worker until the run finishes, fails, or uses up its restarts.

        A run whose newest checkpoint already reached ``train.max_steps`` submits nothing.
        A failed ``sbatch`` stops the supervisor, since it may have queued the job anyway.
        """
        max_steps = self._config.train.max_steps
        try:
            if self._job is None:
                step = newest_checkpoint_step(self._config)
                if step is not None and step >= max_steps:
                    return self._result(
                        True,
                        f"The newest checkpoint is at step {step} of {max_steps}: finished, "
                        f"nothing to submit",
                    )
                self._submit(0)
            while True:
                self._sleep(self.poll_interval_sec)
                job = self._job
                assert job is not None
                status = self._read_state(job)
                if status is None:
                    silent = self._clock() - self._last_state_at
                    if silent >= _NO_STATE_LIMIT_SEC:
                        return self._result(
                            False,
                            f"SLURM gave no state for job {job.job_id} for {silent:.0f} s; "
                            f"stopped watching it and left it as it is",
                        )
                    continue
                if status.state in _WAITING:
                    self._step_down_if_waited(job)
                    continue
                if status.state in _RUNNING:
                    self._waiting_since = None
                    continue
                step = newest_checkpoint_step(self._config)
                if step is not None and step >= max_steps:
                    ended = (
                        "completed"
                        if status.state == "COMPLETED"
                        else f"ended {status.state}{_exit_code(status)}"
                    )
                    return self._result(
                        True,
                        f"Job {job.job_id} {ended} and the newest checkpoint is at step {step} "
                        f"of {max_steps}: finished",
                    )
                if status.state in RESUBMIT_STATES and self.restarts < self.max_restarts:
                    self.restarts += 1
                    logger.warning(
                        f"Job {job.job_id} ended {status.state}; submitting it again "
                        f"(restart {self.restarts} of {self.max_restarts})"
                    )
                    self._submit(0)
                    continue
                return self._result(False, self._ended(job, status, step, max_steps))
        except SlurmError as error:
            return self._result(
                False,
                f"{error}. sbatch may have queued a job anyway: check squeue before you "
                f"supervise this run again",
            )

    def _submit(self, index: int) -> None:
        """Submit the worker at ``nodes[index]`` nodes and watch it from now on."""
        nodes = self.nodes[index]
        job_id = self._slurm.submit(self.script, self._script_args, nodes, self.sbatch_args)
        self._job = _Job(job_id, index)
        self._waiting_since = self._last_state_at = self._clock()
        logger.info(f"Submitted job {job_id} on {nodes} node{'s' if nodes > 1 else ''}")

    def _read_state(self, job: _Job) -> JobState | None:
        """The job's state, or None, with a warning, when SLURM gives none this time."""
        try:
            status = self._slurm.state(job.job_id)
        except SlurmError as error:
            logger.warning(f"Could not read the state of job {job.job_id}: {error}")
            return None
        if status is None:
            logger.warning(f"sacct has no record of job {job.job_id} yet")
            return None
        self._last_state_at = self._clock()
        return status

    def _step_down_if_waited(self, job: _Job) -> None:
        """Cancel a job that waited past the pending limit, and submit it on fewer nodes."""
        now = self._clock()
        if self._waiting_since is None:
            self._waiting_since = now
            return
        waited = now - self._waiting_since
        if job.index is None or job.index + 1 >= len(self.nodes) or waited < self.pending_limit_sec:
            return
        try:
            self._slurm.cancel(job.job_id)
        except SlurmError as error:
            logger.warning(
                f"Could not cancel job {job.job_id} to ask for fewer nodes: {error}; "
                f"trying again at the next check"
            )
            return
        logger.warning(
            f"Job {job.job_id} waited {waited:.0f} s for {self.nodes[job.index]} nodes, past the "
            f"{self.pending_limit_sec:.0f} s limit: cancelled it, asking for "
            f"{self.nodes[job.index + 1]} instead"
        )
        self._submit(job.index + 1)

    def _ended(self, job: _Job, status: JobState, step: int | None, max_steps: int) -> str:
        """Why a job that ended in ``status`` short of ``max_steps`` is not submitted again."""
        if status.state == "COMPLETED":
            at = (
                f"with the newest checkpoint at step {step} of {max_steps}"
                if step is not None
                else "without a checkpoint"
            )
            return (
                f"Job {job.job_id} completed {at}: training stopped before train.max_steps (at "
                f"its time limit, on a SIGUSR1 or on the NaN check), so the supervisor does not "
                f"submit it again"
            )
        if status.state in RESUBMIT_STATES:
            return (
                f"Job {job.job_id} ended {status.state}{_exit_code(status)} after "
                f"{self.restarts} restarts, the most max_restarts allows"
            )
        return (
            f"Job {job.job_id} ended {status.state}{_exit_code(status)}, which the supervisor "
            f"does not submit again"
        )

    def _result(self, finished: bool, reason: str) -> SupervisorResult:
        """The result, logged."""
        (logger.info if finished else logger.error)(reason)
        return SupervisorResult(finished, reason, self.restarts)
