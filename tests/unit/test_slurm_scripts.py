"""Shutdown-signal handling in the SLURM launch scripts under ``scripts/slurm``."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

SLURM = Path(__file__).resolve().parents[2] / "scripts" / "slurm"
SCRIPTS = sorted(SLURM.glob("*.sh"))
SRUN_SCRIPTS = ("7b_requeue.sh", "multinode.sh", "13b_validation.sh")
FORWARD_ONCE = (
    'trap \'[ "$forwarded" = 1 ] || '
    '{ forwarded=1; kill -TERM "${launcher}" 2>/dev/null || true; }\' TERM USR1'
)

CHILD = """
import os, signal, sys, time
from pathlib import Path

out, code = Path(sys.argv[1]), int(sys.argv[2])
got = []
signal.signal(signal.SIGTERM, lambda s, f: got.append(s))
(out / "pid").write_text(str(os.getpid()))
(out / "pid").rename(out / "ready")
deadline = time.monotonic() + 60
while not got and time.monotonic() < deadline:
    time.sleep(0.02)
if not got:
    sys.exit(3)
time.sleep(1.0)
(out / "got").write_text(",".join(signal.Signals(s).name for s in got))
sys.exit(code)
"""


def sbatch_directives(path: Path) -> list[str]:
    """Return the ``#SBATCH`` lines sbatch reads: those before the first command."""
    directives = []
    for line in path.read_text().splitlines()[1:]:
        if line.startswith("#SBATCH"):
            directives.append(line.strip())
        elif line.strip() and not line.startswith("#"):
            break
    return directives


def test_the_launch_scripts_are_found():
    """The parametrized checks below run over these scripts."""
    names = {path.name for path in SCRIPTS}
    assert {
        *SRUN_SCRIPTS,
        "singlenode.sh",
        "_run_training.sh",
        "_run_distributed_tests.sh",
    } <= names


@pytest.mark.parametrize("name", SRUN_SCRIPTS)
def test_srun_scripts_signal_the_job_steps(name):
    """``--signal=B:`` reaches only the batch shell, never the srun-launched ranks."""
    directives = sbatch_directives(SLURM / name)
    assert "#SBATCH --signal=SIGTERM@120" in directives
    assert not any("--signal=B:" in line for line in directives)


def test_singlenode_signals_the_batch_shell_and_traps_it():
    """singlenode.sh has no job step, so it keeps ``B:`` and forwards the signal once."""
    script = SLURM / "singlenode.sh"
    assert "#SBATCH --signal=B:SIGTERM@120" in sbatch_directives(script)
    assert FORWARD_ONCE in [line.strip() for line in script.read_text().splitlines()]


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_no_script_exports_nccl_timeout(path):
    """Neither NCCL nor PyTorch reads NCCL_TIMEOUT."""
    assert "NCCL_TIMEOUT" not in path.read_text()


TRAINING_SCRIPTS = (*SRUN_SCRIPTS, "singlenode.sh", "interactive.sh", "_run_training.sh")


@pytest.mark.parametrize("name", TRAINING_SCRIPTS)
def test_training_launchers_export_the_malloc_thresholds(name):
    """glibc reads them at process start, so the forked loader workers return large frees."""
    lines = (SLURM / name).read_text().splitlines()
    assert "export MALLOC_MMAP_THRESHOLD_=1048576" in lines
    assert "export MALLOC_TRIM_THRESHOLD_=4194304" in lines


@pytest.mark.parametrize("name", TRAINING_SCRIPTS)
def test_training_launchers_default_omp_num_threads_to_one(name):
    """Unset, each rank sizes its OpenMP pool to all visible CPUs and its CPU ops stall the step."""
    lines = (SLURM / name).read_text().splitlines()
    assert 'export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"' in lines


LEAD_ENV = "KEMPNERFORGE_SHUTDOWN_LEAD_SEC"
TORCHRUN_CLOSE_TIMEOUT_S = 30
SIGNALED = (*SRUN_SCRIPTS, "singlenode.sh")


def signal_lead(path: Path) -> int | None:
    """The seconds before the time limit that the script's ``--signal`` asks for, if any."""
    leads = [
        d.rsplit("@", 1)[1] for d in sbatch_directives(path) if d.startswith("#SBATCH --signal")
    ]
    return int(leads[0]) if leads else None


def kill_after(name: str) -> int:
    """Seconds from the shutdown signal until the ranks the script launches may be killed.

    An srun-launched rank can be killed at the time limit, the ``--signal`` lead after the
    signal: SLURM's SIGTERM there can make srun kill its tasks at once (``KillWait`` later
    at the latest). torchrun kills singlenode.sh's workers 30 s after the signal it forwards.
    """
    lead = signal_lead(SLURM / name)
    assert lead is not None
    return min(lead, TORCHRUN_CLOSE_TIMEOUT_S) if name == "singlenode.sh" else lead


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_each_signaled_launcher_exports_the_lead_its_ranks_get(path):
    """An srun script exports its ``--signal`` lead unless one is already set, and singlenode.sh
    always exports torchrun's 30 s shutdown timeout, which no ``--signal`` lead changes; a
    script that asks for no signal exports none."""
    exports = [
        line.split("=", 1)[1]
        for line in path.read_text().splitlines()
        if line.startswith(f"export {LEAD_ENV}=")
    ]
    if path.name in SRUN_SCRIPTS:
        assert exports == [f'"${{{LEAD_ENV}:-{kill_after(path.name)}}}"']
    elif path.name in SIGNALED:
        assert exports == [str(kill_after(path.name))]
    else:
        assert signal_lead(path) is None and exports == []


def armed_timeouts(monkeypatch, lead: str | None) -> tuple[float, float]:
    """The forced-exit timeouts ``run_training`` gives the default config under ``lead``.

    Returns ``(timeout_sec, sigterm_timeout_sec)``: a ``SIGUSR1``'s and a ``SIGTERM``'s.
    """
    import kempnerforge.training.entry as entry
    from kempnerforge.config.job import JobConfig

    class Armed(Exception):
        pass

    def handler(timeout_sec: float, sigterm_timeout_sec: float) -> None:
        raise Armed(timeout_sec, sigterm_timeout_sec)

    if lead is None:
        monkeypatch.delenv(LEAD_ENV, raising=False)
    else:
        monkeypatch.setenv(LEAD_ENV, lead)
    monkeypatch.setattr(entry, "setup_distributed", lambda _config: None)
    monkeypatch.setattr(entry, "ShutdownHandler", handler)
    with pytest.raises(Armed) as armed:
        entry.run_training(JobConfig())
    return armed.value.args


def launch_env(tmp_path: Path, name: str, lead: str | None) -> dict[str, str]:
    """The environment the script hands its launcher, with ``lead`` set beforehand, or unset."""
    head, launcher = {**LAUNCHERS, "13b_validation.sh": ([], "srun")}[name]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        launcher: f'#!/bin/sh\nenv > "{tmp_path}/env"\n',
        "ip": "#!/bin/sh\nexit 0\n",
        "ss": "#!/bin/sh\nexit 0\n",
        "scontrol": "#!/bin/sh\necho node1\n",
    }
    for tool, body in stubs.items():
        (bin_dir / tool).write_text(body)
        (bin_dir / tool).chmod(0o755)
    env = {key: value for key, value in os.environ.items() if key != LEAD_ENV}
    env.update(PATH=f"{bin_dir}:{os.environ['PATH']}", SLURM_JOB_ID="1", SLURM_NNODES="1")
    env["SLURM_JOB_NODELIST"] = "node1"
    if lead is not None:
        env[LEAD_ENV] = lead
    result = subprocess.run(
        ["bash", str(SLURM / name), *head],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return dict(
        line.split("=", 1) for line in (tmp_path / "env").read_text().splitlines() if "=" in line
    )


@pytest.mark.skipif(sys.platform == "win32", reason="needs bash")
@pytest.mark.parametrize("name", SIGNALED)
def test_the_forced_exit_fires_before_the_launcher_can_kill_the_ranks(tmp_path, monkeypatch, name):
    """The script's environment reaches ``train.py``, whose default timer fires first (#556).

    A stub launcher records the environment the script hands it; ``run_training`` then sets
    the forced-exit timeouts under that environment with ``train.shutdown_timeout_sec`` unset.
    Without the lead a ``SIGTERM``'s timer waited 600 s, long after the ranks were killed, so
    a hung emergency save ended in a kill with no ``Graceful shutdown timed out`` in the log.
    A ``SIGUSR1``, the manual stop that no kill follows, keeps 600 s.
    """
    exported = launch_env(tmp_path, name, None)
    timeout, sigterm_timeout = armed_timeouts(monkeypatch, exported.get(LEAD_ENV))
    assert 0 < sigterm_timeout < kill_after(name), f"{sigterm_timeout:g} s timer under {name}"
    assert timeout == 600.0


@pytest.mark.skipif(sys.platform == "win32", reason="needs bash")
@pytest.mark.parametrize("name", SIGNALED)
def test_a_lead_set_at_submit_time_reaches_only_the_srun_ranks(tmp_path, monkeypatch, name):
    """``sbatch --signal=SIGTERM@300`` comes with ``KEMPNERFORGE_SHUTDOWN_LEAD_SEC=300`` set,
    which an srun script keeps, so a SIGTERM's timer gets 225 s. torchrun kills singlenode.sh's
    workers 30 s after the signal whatever the ``--signal`` lead, so that script keeps its 30,
    and a value left for the srun scripts in the shell it is submitted from changes nothing."""
    exported = launch_env(tmp_path, name, "300")
    lead, sigterm_timeout = ("300", 225.0) if name in SRUN_SCRIPTS else ("30", 22.5)
    assert exported.get(LEAD_ENV) == lead
    assert armed_timeouts(monkeypatch, exported[LEAD_ENV]) == (600.0, sigterm_timeout)


LAUNCHERS = {
    "singlenode.sh": (["configs/train/debug.toml"], "uv"),
    "multinode.sh": (["configs/train/debug.toml"], "srun"),
    "7b_requeue.sh": ([], "srun"),
    "interactive.sh": (["123", "configs/train/debug.toml"], "srun"),
}


@pytest.mark.skipif(sys.platform == "win32", reason="needs bash")
@pytest.mark.parametrize("overrides", [[], ["--train.max_steps=7", "--checkpoint.dir=/some dir"]])
@pytest.mark.parametrize("name", sorted(LAUNCHERS))
def test_each_override_reaches_train_py_as_one_argument(tmp_path, name, overrides):
    """A quoted override with a space arrives whole, not split into a value and a stray
    argument, and a launch without overrides passes none."""
    head, launcher = LAUNCHERS[name]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        launcher: f'#!/bin/sh\nprintf "%s\\0" "$@" > "{tmp_path}/argv"\n',
        "ip": "#!/bin/sh\nexit 0\n",
        "ss": "#!/bin/sh\nexit 0\n",
        "scontrol": "#!/bin/sh\necho node1\n",
        "squeue": '#!/bin/sh\ncase "$*" in *%D*) echo 1 ;; *) echo node1 ;; esac\n',
    }
    for tool, body in stubs.items():
        (bin_dir / tool).write_text(body)
        (bin_dir / tool).chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        SLURM_JOB_ID="1",
        SLURM_NNODES="1",
        SLURM_JOB_NODELIST="node1",
    )
    result = subprocess.run(
        ["bash", str(SLURM / name), *head, *overrides],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    argv = (tmp_path / "argv").read_text().split("\0")[:-1]
    assert argv[argv.index("scripts/train.py") + 2 :] == overrides


@pytest.mark.skipif(sys.platform == "win32", reason="needs bash and POSIX signals")
@pytest.mark.parametrize("code", [7, 0])
@pytest.mark.parametrize(
    "signals",
    [["SIGTERM"], ["SIGUSR1"], ["SIGTERM", "SIGTERM"]],
    ids=["TERM", "USR1", "TERM-TERM"],
)
def test_singlenode_forwards_the_batch_signal_once_and_waits(tmp_path, signals, code):
    """The shell survives, sends the launcher one SIGTERM and exits with its status."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (tmp_path / "child.py").write_text(CHILD)
    (bin_dir / "uv").write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{tmp_path}/child.py" "{tmp_path}" {code}\n'
    )
    (bin_dir / "ip").write_text("#!/bin/sh\nexit 0\n")
    for tool in ("uv", "ip"):
        (bin_dir / tool).chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", SLURM_JOB_ID="1")
    proc = subprocess.Popen(
        ["bash", str(SLURM / "singlenode.sh"), "configs/train/debug.toml"],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 30
        while not (tmp_path / "ready").exists():
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        for name in signals:
            proc.send_signal(getattr(signal, name))
            time.sleep(0.1)
        assert proc.wait(timeout=30) == code
        assert (tmp_path / "got").read_text() == "SIGTERM"
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
