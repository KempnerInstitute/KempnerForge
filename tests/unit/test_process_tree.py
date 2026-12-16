"""The process-tree helpers in ``tests/process_tree.py``, which the e2e and smoke runs use.

The tree under test stands in for a ``torchrun`` run: a launcher starts each rank in a session
of its own, as ``torchrun`` does, and each rank starts a worker in its session, as a data
loader does.
"""

from __future__ import annotations

import errno
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from tests import process_tree

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")

TREE = """
import os
import subprocess
import sys
import time
from pathlib import Path

role, out = sys.argv[1], Path(sys.argv[2])


def record(name, pid):
    (out / f"{name}.part").write_text(f"{pid} {os.getsid(pid)}")
    (out / f"{name}.part").rename(out / name)


if role == "launcher":
    print("launcher stdout", flush=True)
    print("launcher stderr", file=sys.stderr, flush=True)
    for rank in range(2):
        command = [sys.executable, __file__, f"rank{rank}", str(out)]
        subprocess.Popen(command, start_new_session=True)
else:
    worker = subprocess.Popen(["sleep", "60"])
    record(f"worker{role[4:]}", worker.pid)
record(role, os.getpid())
time.sleep(60)
"""
NAMES = ("launcher", "rank0", "rank1", "worker0", "worker1")
ORPHANING = 'echo before; (sleep 60 & echo $! > "$1.part" && mv "$1.part" "$1"); exec sleep 60'
MAIN_THREAD_EXITS = """
import ctypes
import threading
import time

threading.Thread(target=time.sleep, args=(60,), daemon=True).start()
ctypes.CDLL(None).pthread_exit(None)
"""


class _Interrupt(BaseException):
    """Stands in for a test timeout that interrupts the run."""


def _launcher(tmp_path: Path) -> tuple[list[str], Path]:
    """The command that starts the tree, and the directory where its processes record themselves."""
    script, out = tmp_path / "tree.py", tmp_path / "out"
    script.write_text(TREE)
    out.mkdir()
    return [sys.executable, str(script), "launcher", str(out)], out


def _wait_for(*paths: Path) -> None:
    """Wait until each of ``paths`` exists, for 30 s at most."""
    deadline = time.monotonic() + 30
    while missing := [path.name for path in paths if not path.exists()]:
        assert time.monotonic() < deadline, f"{missing} still missing after 30 s"
        time.sleep(0.05)


def _tree(out: Path) -> dict[str, tuple[int, ...]]:
    """Wait until every process of the tree has started; map each name to its PID and session."""
    _wait_for(*(out / name for name in NAMES))
    return {name: tuple(map(int, (out / name).read_text().split())) for name in NAMES}


def _start_tree(tmp_path: Path, **popen) -> tuple[subprocess.Popen, dict[str, tuple[int, ...]]]:
    """Start the tree and wait until every process of it has started; end it if that fails."""
    cmd, out = _launcher(tmp_path)
    launcher = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **popen)
    try:
        return launcher, _tree(out)
    except BaseException:
        process_tree.kill_tree(launcher)
        raise


def _below(tree: dict[str, tuple[int, ...]]) -> set[int]:
    """The PIDs of the ranks and workers, the processes below the launcher."""
    return {pid for name, (pid, _) in tree.items() if name != "launcher"}


def _time_out_once(monkeypatch: pytest.MonkeyPatch, started: Callable[[], object]) -> None:
    """Start a run's timeout once ``started`` returns, so a slow start cannot cut the run short."""
    communicate = subprocess.Popen.communicate

    def once_started(self, *args, **kwargs):
        started()
        return communicate(self, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "communicate", once_started)


def _running(pid: int) -> bool:
    """Whether ``pid`` is a process that has not exited.

    A zombie (``Z``) has exited, and so has a process that its new parent is reaping (``X``).
    """
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state not in ("Z", "X")


def _named(message: str) -> set[int]:
    """The PIDs that a ``kill_tree`` error names as still running."""
    match = re.search(r"processes \[([\d, ]+)\] below", message)
    assert match, message
    return {int(pid) for pid in match.group(1).split(", ")}


class TestDescendants:
    def test_finds_ranks_in_sessions_of_their_own_and_their_workers(self, tmp_path):
        launcher, tree = _start_tree(tmp_path, start_new_session=True)
        try:
            below = process_tree.descendants(launcher.pid)
        finally:
            process_tree.kill_tree(launcher)
        assert sorted(below) == sorted(_below(tree))
        for rank, worker in (("rank0", "worker0"), ("rank1", "worker1")):
            assert tree[rank][1] == tree[rank][0] == tree[worker][1] != tree["launcher"][1]
        assert launcher.returncode is not None
        assert [name for name, (pid, _) in tree.items() if _running(pid)] == []


class TestKillTree:
    def test_stops_the_tree_first_and_kills_it_from_the_bottom_up(self, tmp_path, monkeypatch):
        """Each process is stopped before the first SIGKILL, and killed before its parent."""
        launcher, tree = _start_tree(tmp_path)
        pid = {name: number for name, (number, _) in tree.items()}
        sent: list[tuple[int, int]] = []
        kill = os.kill

        def recorded(target: int, sig: int) -> None:
            sent.append((target, sig))
            kill(target, sig)

        monkeypatch.setattr(os, "kill", recorded)
        process_tree.kill_tree(launcher)
        stops = [target for target, sig in sent if sig == signal.SIGSTOP]
        kills = [target for target, sig in sent if sig == signal.SIGKILL]
        assert sorted(stops) == sorted(pid.values())
        assert sent[: len(stops)] == [(target, signal.SIGSTOP) for target in stops]
        assert kills[-1] == pid["launcher"]
        for rank, worker in (("rank0", "worker0"), ("rank1", "worker1")):
            assert kills.index(pid[worker]) < kills.index(pid[rank])

    def test_waits_for_the_processes_below_and_names_any_still_running(self, tmp_path, monkeypatch):
        """``kill_tree`` returns once each process below has exited, or raises naming those left."""
        launcher, tree = _start_tree(tmp_path)
        monkeypatch.setattr(process_tree, "_running", lambda pid, start: True)
        monkeypatch.setattr(process_tree, "EXIT_WAIT_S", 0.2)
        with pytest.raises(RuntimeError, match="still running") as raised:
            process_tree.kill_tree(launcher)
        assert _named(str(raised.value)) == _below(tree)
        assert launcher.returncode is not None

    def test_a_process_runs_while_any_of_its_threads_does(self):
        """A main thread that has exited shows ``Z`` while the process's other threads run on."""
        with subprocess.Popen([sys.executable, "-c", MAIN_THREAD_EXITS]) as process:
            try:
                stat = Path(f"/proc/{process.pid}/stat")
                deadline = time.monotonic() + 30
                while (fields := process_tree._stat(stat)) is None or fields[0] != "Z":
                    assert time.monotonic() < deadline, "the main thread did not exit within 30 s"
                    time.sleep(0.05)
                assert process.poll() is None
                assert process_tree._running(process.pid, fields[19])
            finally:
                process.kill()

    def test_signals_nothing_once_the_process_is_reaped(self, monkeypatch):
        """A reaped process's PID may belong to another process by then."""
        process = subprocess.Popen(["true"])
        process.wait()
        sent = []
        monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append((pid, sig)))
        process_tree.kill_tree(process)
        assert sent == []


class TestRun:
    def test_a_timeout_ends_the_launcher_and_every_process_below_it(self, tmp_path, monkeypatch):
        """The ranks and their workers have ended when ``TimeoutExpired`` is raised.

        A process started beside the launcher keeps running.
        """
        cmd, out = _launcher(tmp_path)
        _time_out_once(monkeypatch, lambda: _tree(out))
        with subprocess.Popen(["sleep", "60"]) as bystander:
            try:
                with pytest.raises(subprocess.TimeoutExpired) as raised:
                    process_tree.run(cmd, timeout=1)
                assert bystander.poll() is None
            finally:
                bystander.kill()
        tree = _tree(out)
        assert [name for name, (pid, _) in tree.items() if _running(pid)] == []
        assert not Path(f"/proc/{tree['launcher'][0]}").exists()
        error = raised.value
        assert error.timeout == 1
        assert (error.stdout, error.stderr) == ("launcher stdout\n", "launcher stderr\n")
        assert error.__notes__ == ["Output of the run:\nlauncher stdout\nlauncher stderr\n"]

    def test_an_interrupted_run_ends_the_launcher_and_every_process_below_it(
        self, tmp_path, monkeypatch
    ):
        cmd, out = _launcher(tmp_path)

        def interrupted(self, *args, **kwargs):
            _tree(out)
            raise _Interrupt

        monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)
        with pytest.raises(_Interrupt):
            process_tree.run(cmd, timeout=60)
        assert [name for name, (pid, _) in _tree(out).items() if _running(pid)] == []

    def test_a_timeout_raises_while_a_process_outside_the_tree_holds_the_output(
        self, tmp_path, monkeypatch
    ):
        """A process orphaned before the timeout is outside the tree but holds the pipes open.

        The run reads the output for ``EXIT_WAIT_S`` seconds after the kill, then raises with what
        it has read, instead of waiting for that process to exit.
        """
        path = tmp_path / "orphan"
        _time_out_once(monkeypatch, lambda: _wait_for(path))
        monkeypatch.setattr(process_tree, "EXIT_WAIT_S", 1.0)
        start = time.monotonic()
        with pytest.raises(subprocess.TimeoutExpired) as raised:
            process_tree.run(["sh", "-c", ORPHANING, "sh", str(path)], timeout=1)
        took = time.monotonic() - start
        orphan = int(path.read_text())
        held_on = _running(orphan)
        if held_on:
            os.kill(orphan, signal.SIGKILL)
        assert held_on
        assert took < 20
        assert (raised.value.stdout, raised.value.stderr) == ("before\n", "")

    def test_a_timeout_names_the_processes_the_kill_left_running_and_keeps_the_output(
        self, tmp_path, monkeypatch
    ):
        """The ``kill_tree`` error becomes a note after the output's, not the error raised."""
        cmd, out = _launcher(tmp_path)
        _time_out_once(monkeypatch, lambda: _tree(out))
        monkeypatch.setattr(process_tree, "_running", lambda pid, start: True)
        monkeypatch.setattr(process_tree, "EXIT_WAIT_S", 0.2)
        with pytest.raises(subprocess.TimeoutExpired) as raised:
            process_tree.run(cmd, timeout=1)
        error = raised.value
        output, unended = error.__notes__
        assert output == "Output of the run:\nlauncher stdout\nlauncher stderr\n"
        assert _named(unended) == _below(_tree(out))
        assert (error.stdout, error.stderr) == ("launcher stdout\n", "launcher stderr\n")

    def test_an_interrupt_names_the_processes_the_kill_left_running(self, tmp_path, monkeypatch):
        cmd, out = _launcher(tmp_path)

        def interrupted(self, *args, **kwargs):
            _tree(out)
            raise _Interrupt

        monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)
        monkeypatch.setattr(process_tree, "_running", lambda pid, start: True)
        monkeypatch.setattr(process_tree, "EXIT_WAIT_S", 0.2)
        with pytest.raises(_Interrupt) as raised:
            process_tree.run(cmd, timeout=60)
        assert [_named(note) for note in raised.value.__notes__] == [_below(_tree(out))]

    def test_a_process_that_refuses_the_signals_neither_hangs_the_run_nor_keeps_the_launcher(
        self, tmp_path, monkeypatch
    ):
        """An ``os.kill`` that fails for one process stops neither the kill nor the reaping."""
        cmd, out = _launcher(tmp_path)
        _time_out_once(monkeypatch, lambda: _tree(out))
        kill = os.kill

        def refusing(target: int, sig: int) -> None:
            if target == _tree(out)["worker0"][0]:
                raise PermissionError(errno.EPERM, os.strerror(errno.EPERM))
            kill(target, sig)

        monkeypatch.setattr(os, "kill", refusing)
        monkeypatch.setattr(process_tree, "EXIT_WAIT_S", 1.0)
        with pytest.raises(subprocess.TimeoutExpired) as raised:
            process_tree.run(cmd, timeout=1)
        tree = _tree(out)
        running = [name for name, (pid, _) in tree.items() if _running(pid)]
        if "worker0" in running:
            kill(tree["worker0"][0], signal.SIGKILL)
        assert running == ["worker0"]
        assert not Path(f"/proc/{tree['launcher'][0]}").exists()
        assert _named(raised.value.__notes__[-1]) == {tree["worker0"][0]}

    def test_a_run_that_ends_returns_its_exit_code_and_output(self, tmp_path):
        (tmp_path / "here").write_text("in cwd")
        code = (
            "import os, sys; print(open('here').read(), os.environ['TREE_TEST']); "
            "print('to stderr', file=sys.stderr); sys.exit(3)"
        )
        result = process_tree.run(
            [sys.executable, "-c", code],
            timeout=60,
            env={**os.environ, "TREE_TEST": "set"},
            cwd=str(tmp_path),
        )
        assert result.returncode == 3
        assert (result.stdout, result.stderr) == ("in cwd set\n", "to stderr\n")
