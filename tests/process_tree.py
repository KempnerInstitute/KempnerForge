"""End a test's subprocess and every process below it, even those in sessions of their own.

``torchrun`` starts each rank in a session of its own, so a kill of the launcher, of its process
group or of its session leaves the ranks running, and holding their GPUs, into the next tests.
These helpers find the processes below the launcher through the parent links in ``/proc``
instead, so they need Linux.
"""

from __future__ import annotations

import contextlib
import io
import os
import signal
import subprocess
import time
from pathlib import Path

from tests.child_output import traceback_or_tail

STOP_WAIT_S = 5.0
EXIT_WAIT_S = 60.0


def _stat(path: Path) -> list[str] | None:
    """The fields of a ``/proc`` stat file after the command name, or None once it is gone.

    The command name is the name of the process or thread as raw bytes, which need not be UTF-8:
    ``prctl(PR_SET_NAME)`` takes any bytes, and Python 3.14 names threads after
    ``threading.Thread.name``, cut at 15 bytes. Only the fields after it, all ASCII, are decoded.
    A read that fails for another reason than the process being gone, such as ``EMFILE``, raises.
    """
    try:
        return path.read_bytes().rsplit(b")", 1)[1].decode().split()
    except (FileNotFoundError, ProcessLookupError):
        return None


def _tasks(pid: int) -> list[Path]:
    """The ``/proc`` directories of the threads of ``pid``, or none once ``pid`` is gone.

    A listing that the reaping of ``pid`` interrupts fails with ``ProcessLookupError`` rather
    than ``FileNotFoundError``, and Python 3.12's ``Path.glob`` lets that error through. Both
    count as ``pid`` being gone, as in ``_stat``; any other ``OSError``, such as ``EMFILE``,
    raises, so that a listing that fails is reported rather than taken for an empty one.
    """
    tasks = Path(f"/proc/{pid}/task")
    try:
        return [tasks / tid for tid in os.listdir(tasks)]
    except (FileNotFoundError, ProcessLookupError):
        return []


def _children(pid: int) -> list[int]:
    """The processes whose parent is ``pid``, read from ``/proc``."""
    found: list[int] = []
    for task in _tasks(pid):
        with contextlib.suppress(FileNotFoundError, ProcessLookupError):
            found += map(int, (task / "children").read_text().split())
    return found


def descendants(pid: int) -> list[int]:
    """Every process below ``pid``, read from ``/proc``."""
    found: list[int] = []
    for child in _children(pid):
        found += [child, *descendants(child)]
    return found


def _threads_in(pid: int, states: tuple[str, ...]) -> bool:
    """Whether each thread of ``pid`` that ``/proc`` still lists is in one of ``states``."""
    for task in _tasks(pid):
        fields = _stat(task / "stat")
        if fields is not None and fields[0] not in states:
            return False
    return True


def _stop(pid: int, deadline: float) -> None:
    """Send ``pid`` SIGSTOP and wait until each of its threads has halted, or until ``deadline``.

    A process the signal cannot reach, because it is gone or refuses it, is not waited for.
    """
    try:
        os.kill(pid, signal.SIGSTOP)
    except OSError:
        return
    while not _threads_in(pid, ("T", "t", "Z", "X")) and time.monotonic() < deadline:
        time.sleep(0.01)


def _stop_below(pid: int, deadline: float, stopped: list[tuple[int, str]]) -> None:
    """Stop every process below the stopped ``pid``, each before its own children are listed.

    Each process goes into ``stopped`` with its start time before it is sent SIGSTOP.
    """
    for child in _children(pid):
        fields = _stat(Path(f"/proc/{child}/stat"))
        if fields is not None:
            stopped.append((child, fields[19]))
            _stop(child, deadline)
            _stop_below(child, deadline, stopped)


def _running(pid: int, start: str) -> bool:
    """Whether a thread of the process that started as ``pid`` at ``start`` has yet to exit.

    Every thread counts: a main thread that has exited shows ``Z`` while the others still run.
    """
    fields = _stat(Path(f"/proc/{pid}/stat"))
    return fields is not None and fields[19] == start and not _threads_in(pid, ("Z", "X"))


def kill_tree(process: subprocess.Popen) -> None:
    """Kill ``process`` and every process below it, then wait until each of them has exited.

    Each process is stopped with SIGSTOP before its children are listed. A stopped process
    starts no other and reaps no child that exits, so the list misses no process, and no PID on
    it can pass to an unrelated process before the kill. The SIGKILLs go from the bottom of the
    tree up, and ``process`` is killed and reaped last even when a signal to another process
    fails. A process below it has ended once each of its threads has exited, before its new
    parent reaps it. Nothing is signaled once ``process`` has been reaped, as its PID may then
    belong to another process. Raises ``RuntimeError`` naming the processes still running
    ``EXIT_WAIT_S`` seconds after the kill. An ``OSError`` from ``/proc`` other than a process
    being gone, such as ``EMFILE``, is raised once the processes stopped by then and
    ``process`` are killed; processes not yet listed may then still be running.
    """
    if process.returncode is not None:
        return
    deadline = time.monotonic() + STOP_WAIT_S
    stopped: list[tuple[int, str]] = []
    try:
        _stop(process.pid, deadline)
        _stop_below(process.pid, deadline, stopped)
    finally:
        try:
            for pid, _ in reversed(stopped):
                with contextlib.suppress(OSError):
                    os.kill(pid, signal.SIGKILL)
        finally:
            process.kill()
            process.wait()
    deadline = time.monotonic() + EXIT_WAIT_S
    while running := [pid for pid, start in stopped if _running(pid, start)]:
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"processes {running} below {process.pid} were still running "
                f"{EXIT_WAIT_S:g} s after SIGKILL"
            )
        time.sleep(0.05)


def end_tree(process: subprocess.Popen) -> str:
    """End ``process`` and every process below it with ``kill_tree``, without raising its error.

    Returns the error as text, or "" once every process has ended, so the caller can report it
    beside its own failure, not in its place. The error is ``kill_tree``'s, naming the
    processes still running after the kill, or an ``OSError`` from reading ``/proc``.
    """
    try:
        kill_tree(process)
    except (RuntimeError, OSError) as error:
        return str(error)
    return ""


def _text(output: bytes, errors: str) -> str:
    """Decode ``output`` as ``text=True`` does, with ``errors`` for the bytes that do not decode.

    ``text=True`` decodes with the ``io.TextIOWrapper`` defaults: the locale's encoding, and
    universal newlines.
    """
    return io.TextIOWrapper(io.BytesIO(output), errors=errors).read()


def _rest_of_output(process: subprocess.Popen) -> tuple[str, str]:
    """Read the rest of the output of the killed ``process``, for ``EXIT_WAIT_S`` seconds at most.

    A process outside the killed tree, such as one orphaned before the kill, can hold the pipes
    open; the output read by then is returned. Bytes that do not decode, such as a character
    that the kill cut short, are replaced, so that the run still raises its timeout.
    """
    try:
        stdout, stderr = process.communicate(timeout=EXIT_WAIT_S)
    except subprocess.TimeoutExpired as held:
        stdout, stderr = held.output or b"", held.stderr or b""
    return _text(stdout, "replace"), _text(stderr, "replace")


def run(
    cmd: list[str],
    *,
    timeout: float,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
) -> subprocess.CompletedProcess:
    """Run ``cmd`` as ``subprocess.run`` with ``capture_output=True`` and ``text=True`` does.

    ``subprocess.run`` kills only ``cmd`` when ``timeout`` runs out. Here a timeout, or anything
    else that interrupts the run, such as a test timeout, ends ``cmd`` and every process below
    it with ``end_tree`` before it propagates, with a note naming any process still running
    after the kill, or the ``/proc`` error that cut the kill short. The
    ``subprocess.TimeoutExpired`` raised on timeout carries the run's output as text, any bytes
    that do not decode replaced, and its first note is an excerpt of that output for the report.
    """
    with subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=cwd
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            unended = end_tree(process)
            stdout, stderr = _rest_of_output(process)
            error = subprocess.TimeoutExpired(cmd, timeout, output=stdout, stderr=stderr)
            error.add_note(f"Output of the run:\n{traceback_or_tail(stdout + stderr, 2000)}")
            if unended:
                error.add_note(unended)
            raise error from None
        except BaseException as error:
            if unended := end_tree(process):
                error.add_note(unended)
            raise
    return subprocess.CompletedProcess(
        cmd, process.returncode, _text(stdout, "strict"), _text(stderr, "strict")
    )
