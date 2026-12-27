"""The process-tree helpers in ``tests/process_tree.py``, which the e2e and smoke runs use.

The tree under test stands in for a ``torchrun`` run: a launcher starts each rank in a session
of its own, as ``torchrun`` does, and each rank starts a worker in its session, as a data
loader does.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from tests import process_tree

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")

TREE = """
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

PR_SET_NAME = 15
role, out, rename = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]


def record(name, pid):
    (out / f"{name}.part").write_text(f"{pid} {os.getsid(pid)}")
    (out / f"{name}.part").rename(out / name)


if role == "launcher":
    print("launcher stdout", flush=True)
    print("launcher stderr", file=sys.stderr, flush=True)
    for rank in range(2):
        command = [sys.executable, __file__, f"rank{rank}", str(out), *rename]
        subprocess.Popen(command, start_new_session=True)
else:
    if rename:
        ctypes.CDLL(None).prctl(PR_SET_NAME, bytes.fromhex(rename[0]), 0, 0, 0)
    worker = subprocess.Popen(["sleep", "60"])
    record(f"worker{role[4:]}", worker.pid)
record(role, os.getpid())
time.sleep(60)
"""
NAMES = ("launcher", "rank0", "rank1", "worker0", "worker1")
ORPHANING = (
    "printf 'before\\351\\n'; "
    '(sleep 60 & echo $! > "$1.part" && mv "$1.part" "$1"); exec sleep 60'
)
MAIN_THREAD_EXITS = """
import ctypes
import threading
import time

threading.Thread(target=time.sleep, args=(60,), daemon=True).start()
ctypes.CDLL(None).pthread_exit(None)
"""
PRINTS = """
import sys
import time
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    stream.buffer.write(bytes.fromhex(sys.argv[1]))
    stream.flush()
if sys.argv[2:]:
    Path(sys.argv[2]).touch()
    time.sleep(60)
"""
PR_SET_CHILD_SUBREAPER = 36


class _Interrupt(BaseException):
    """Stands in for a test timeout that interrupts the run."""


def _launcher(tmp_path: Path, name: bytes = b"") -> tuple[list[str], Path]:
    """The command that starts the tree, and the directory where its processes record themselves.

    With ``name``, each rank gives itself that name with ``prctl(PR_SET_NAME)`` as it starts.
    """
    script, out = tmp_path / "tree.py", tmp_path / "out"
    script.write_text(TREE)
    out.mkdir()
    rename = [name.hex()] if name else []
    return [sys.executable, str(script), "launcher", str(out), *rename], out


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
    The stat file is read as bytes, as the name of a process need not be UTF-8.
    """
    try:
        state = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()[0]
    except OSError:
        return False
    return state not in (b"Z", b"X")


def _named(message: str) -> set[int]:
    """The PIDs that a ``kill_tree`` error names as still running."""
    match = re.search(r"processes \[([\d, ]+)\] below", message)
    assert match, message
    return {int(pid) for pid in match.group(1).split(", ")}


def _reaped(pid: int) -> bool:
    """Wait until ``pid``, if it is a child of this process, has exited, then reap it.

    Returns whether it was reaped: a process that is not a child, or has not exited within
    30 s, is not.
    """
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            if os.waitpid(pid, os.WNOHANG)[0] == pid:
                return True
        except ChildProcessError:
            return False
        time.sleep(0.01)
    return False


@contextlib.contextmanager
def _adopting_orphans(tree: dict[str, tuple[int, ...]]) -> Iterator[None]:
    """Make this process the subreaper of the processes orphaned below it, while inside.

    A process of ``tree`` that the test kills then stays a zombie until this process reaps it,
    where init would reap it at once. At the end, each process below the launcher that is still
    a child of this process is killed and reaped, ranks before workers, so that a run that left
    them running fails the test at once and leaves none behind.
    """
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    assert prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0, os.strerror(ctypes.get_errno())
    try:
        yield
    finally:
        for pid in (tree[name][0] for name in NAMES[1:] if name in tree):
            with contextlib.suppress(ChildProcessError):
                if os.waitpid(pid, os.WNOHANG) == (0, 0):
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
        prctl(PR_SET_CHILD_SUBREAPER, 0, 0, 0, 0)


def _listing_fails(
    monkeypatch: pytest.MonkeyPatch, fails: Callable[[int], bool], error: int = errno.ESRCH
) -> None:
    """Make each listing of ``/proc/<pid>/task`` fail with ``error`` once ``fails(pid)``.

    ``ESRCH`` raises ``ProcessLookupError``, as the kernel's listing does when the process is
    reaped during it. Python lists the directory through ``os.stat``, ``os.scandir`` or
    ``os.listdir``, by version and call.
    """

    def failing(listing: Callable) -> Callable:
        def listed(path=".", *args, **kwargs):
            match = re.fullmatch(r"/proc/(\d+)/task/?", str(path))
            if match and fails(int(match.group(1))):
                raise OSError(error, os.strerror(error), str(path))
            return listing(path, *args, **kwargs)

        return listed

    for name in ("stat", "scandir", "listdir"):
        monkeypatch.setattr(os, name, failing(getattr(os, name)))


def _reads_fail(monkeypatch: pytest.MonkeyPatch, error: int) -> None:
    """Make each read of a file under ``/proc`` raise the ``OSError`` for ``error``."""

    def failing(read: Callable) -> Callable:
        def read_or_fail(path: Path, *args, **kwargs):
            if str(path).startswith("/proc/"):
                raise OSError(error, os.strerror(error), str(path))
            return read(path, *args, **kwargs)

        return read_or_fail

    for name in ("read_text", "read_bytes"):
        monkeypatch.setattr(Path, name, failing(getattr(Path, name)))


def _reaped_as_listed(
    monkeypatch: pytest.MonkeyPatch, tree: dict[str, tuple[int, ...]]
) -> list[int]:
    """Reap each process below the launcher of ``tree`` during a listing of its threads.

    That listing then fails, as ``_listing_fails`` makes it. ``tree`` is filled in once the
    tree has started. Returns the PIDs reaped so, in order.
    """
    reaped: list[int] = []

    def gone(pid: int) -> bool:
        if pid in _below(tree) and _reaped(pid):
            reaped.append(pid)
            return True
        return False

    _listing_fails(monkeypatch, gone)
    return reaped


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

    def test_a_process_reaped_as_its_threads_are_listed_has_none_below_it(
        self, tmp_path, monkeypatch
    ):
        """A rank that its parent lists, but whose own listing fails as on Python 3.12.

        Its worker is not reached; a rank that is really reaped has no worker left below it.
        """
        launcher, tree = _start_tree(tmp_path, start_new_session=True)
        try:
            with monkeypatch.context() as patched:
                _listing_fails(patched, lambda pid: pid == tree["rank0"][0])
                below = process_tree.descendants(launcher.pid)
        finally:
            process_tree.kill_tree(launcher)
        assert sorted(below) == sorted(_below(tree) - {tree["worker0"][0]})

    def test_a_read_that_the_reaping_of_its_process_interrupts_counts_as_gone(self, monkeypatch):
        """A read of a ``/proc`` file fails with ``ProcessLookupError`` once its process is reaped.

        ``_stat`` then finds no process, and ``_children`` no child.
        """
        _reads_fail(monkeypatch, errno.ESRCH)
        assert process_tree._stat(Path(f"/proc/{os.getpid()}/stat")) is None
        assert process_tree._children(os.getpid()) == []

    def test_a_read_that_fails_for_another_reason_raises(self, monkeypatch):
        """A ``/proc`` read that fails with ``EMFILE`` is not taken for a process that is gone."""
        _reads_fail(monkeypatch, errno.EMFILE)
        with pytest.raises(OSError) as stat:
            process_tree._stat(Path(f"/proc/{os.getpid()}/stat"))
        with pytest.raises(OSError) as children:
            process_tree._children(os.getpid())
        assert (stat.value.errno, children.value.errno) == (errno.EMFILE, errno.EMFILE)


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

    def test_a_timeout_raises_when_a_killed_process_is_reaped_as_its_threads_are_listed(
        self, tmp_path, monkeypatch
    ):
        """The wait after the kill counts a process reaped during a listing of it as ended.

        This process adopts the processes the kill orphans, so each stays a zombie until a
        listing of its threads reaps it and fails, as a listing did now and then on Python 3.12.
        """
        cmd, out = _launcher(tmp_path)
        tree: dict[str, tuple[int, ...]] = {}
        _time_out_once(monkeypatch, lambda: tree.update(_tree(out)))
        reaped = _reaped_as_listed(monkeypatch, tree)
        with _adopting_orphans(tree), pytest.raises(subprocess.TimeoutExpired) as raised:
            process_tree.run(cmd, timeout=1)
        assert sorted(reaped) == sorted(_below(tree))
        assert [name for name, (pid, _) in tree.items() if _running(pid)] == []
        assert raised.value.__notes__ == ["Output of the run:\nlauncher stdout\nlauncher stderr\n"]

    def test_an_interrupt_propagates_when_a_killed_process_is_reaped_as_its_threads_are_listed(
        self, tmp_path, monkeypatch
    ):
        cmd, out = _launcher(tmp_path)
        tree: dict[str, tuple[int, ...]] = {}

        def interrupted(self, *args, **kwargs):
            tree.update(_tree(out))
            raise _Interrupt

        monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)
        reaped = _reaped_as_listed(monkeypatch, tree)
        with _adopting_orphans(tree), pytest.raises(_Interrupt) as raised:
            process_tree.run(cmd, timeout=60)
        assert sorted(reaped) == sorted(_below(tree))
        assert [name for name, (pid, _) in tree.items() if _running(pid)] == []
        assert not hasattr(raised.value, "__notes__")

    def test_a_timeout_ends_a_tree_whose_ranks_have_names_that_are_not_utf_8(
        self, tmp_path, monkeypatch
    ):
        """``/proc`` shows the name of a process as raw bytes, which need not decode as text.

        Each rank names itself ``r`` and the byte 0xFF with ``prctl(PR_SET_NAME)``. ``_stat``
        still reads its fields, and the run raises its timeout with only the output note.
        """
        cmd, out = _launcher(tmp_path, name=b"r\xff")
        tree: dict[str, tuple[int, ...]] = {}
        names: list[bytes] = []
        fields: list[list[str] | None] = []

        def started() -> None:
            if tree:
                return
            tree.update(_tree(out))
            for rank in ("rank0", "rank1"):
                names.append(Path(f"/proc/{tree[rank][0]}/comm").read_bytes())
                fields.append(process_tree._stat(Path(f"/proc/{tree[rank][0]}/stat")))

        _time_out_once(monkeypatch, started)
        try:
            with pytest.raises(subprocess.TimeoutExpired) as raised:
                process_tree.run(cmd, timeout=1)
        finally:
            running = [name for name, (pid, _) in tree.items() if _running(pid)]
            for name in running:
                os.kill(tree[name][0], signal.SIGKILL)
        assert names == [b"r\xff\n", b"r\xff\n"]
        assert [stat is not None and stat[19].isdigit() for stat in fields] == [True, True]
        assert raised.value.__notes__ == ["Output of the run:\nlauncher stdout\nlauncher stderr\n"]
        assert running == []

    def test_a_timeout_names_a_proc_listing_that_failed_while_its_process_ran(
        self, tmp_path, monkeypatch
    ):
        """A listing that fails with ``EMFILE`` is not taken for that of a process that is gone.

        The kill stops there, so the error becomes a note after the output's, and the run
        still raises its timeout. The processes the kill did not reach hold the pipes open,
        so the output is read for ``EXIT_WAIT_S`` seconds; the test then kills them.
        """
        cmd, out = _launcher(tmp_path)
        tree: dict[str, tuple[int, ...]] = {}
        _time_out_once(monkeypatch, lambda: tree.update(_tree(out)))

        def rank0(pid: int) -> bool:
            return "rank0" in tree and pid == tree["rank0"][0]

        _listing_fails(monkeypatch, rank0, errno.EMFILE)
        monkeypatch.setattr(process_tree, "EXIT_WAIT_S", 1.0)
        try:
            with pytest.raises(subprocess.TimeoutExpired) as raised:
                process_tree.run(cmd, timeout=1)
        finally:
            for pid, _ in tree.values():
                if _running(pid):
                    os.kill(pid, signal.SIGKILL)
        listing = f"/proc/{tree['rank0'][0]}/task"
        assert raised.value.__notes__ == [
            "Output of the run:\nlauncher stdout\nlauncher stderr\n",
            f"[Errno {errno.EMFILE}] {os.strerror(errno.EMFILE)}: '{listing}'",
        ]

    def test_a_timeout_raises_while_a_process_outside_the_tree_holds_the_output(
        self, tmp_path, monkeypatch
    ):
        """A process orphaned before the timeout is outside the tree but holds the pipes open.

        The run reads the output for ``EXIT_WAIT_S`` seconds after the kill, then raises with what
        it has read, any bytes that do not decode replaced, instead of waiting for that process.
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
        assert (raised.value.stdout, raised.value.stderr) == ("before\ufffd\n", "")

    @pytest.mark.parametrize(
        ("printed", "read"),
        [(b"caf\xe9\n", "caf\ufffd\n"), (b"caf\xc3", "caf\ufffd")],
        ids=["not-utf-8", "cut-character"],
    )
    def test_a_timeout_raises_whatever_bytes_the_run_printed(
        self, tmp_path, monkeypatch, printed, read
    ):
        """Bytes that do not decode, such as a character the kill cut short, read as U+FFFD."""
        path = tmp_path / "printed"
        _time_out_once(monkeypatch, lambda: _wait_for(path))
        with pytest.raises(subprocess.TimeoutExpired) as raised:
            process_tree.run([sys.executable, "-c", PRINTS, printed.hex(), str(path)], timeout=1)
        error = raised.value
        assert (error.stdout, error.stderr) == (read, read)
        assert error.__notes__ == [f"Output of the run:\n{read}{read}"]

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

    def test_a_run_that_ends_decodes_its_output_as_subprocess_run_does(self):
        """With universal newlines, and ``UnicodeDecodeError`` for bytes that do not decode."""
        printed = b"caf\xc3\xa9\r\nx\r".hex()
        result = process_tree.run([sys.executable, "-c", PRINTS, printed], timeout=60)
        assert (result.stdout, result.stderr) == ("café\nx\n", "café\nx\n")
        with pytest.raises(UnicodeDecodeError):
            process_tree.run([sys.executable, "-c", PRINTS, b"caf\xe9\n".hex()], timeout=60)
