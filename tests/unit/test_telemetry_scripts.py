"""GPU telemetry scripts: the weak-scaling benchmark's KempnerPulse capture and the DCGM monitor."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks" / "weak_scaling_160gpu"
CAPTURE = BENCH / "pulse_capture.sh"
RUN_ONE = BENCH / "run_one.sbatch"
DCGM_MONITOR = ROOT / "scripts" / "slurm" / "_dcgm_monitor.sh"
SYSTEM_PATH = "/usr/bin:/bin"
KP_ARGS = "--once --export --show-all --backend dcgm"
SNAPSHOT = (
    "timestamp,gpu_id,model,gpu_util_pct,mem_used_mib,real_util_pct,"
    "sm_active_pct,tensor_active_pct,dram_active_pct\n"
    + "".join(
        f"1782850688.53,{gpu},H200,100.00,50538.0,50.00,60.00,40.00,20.00\n" for gpu in range(4)
    )
)
SUMMARY = "sm=60% tensor=40% dram=20% (n=12)"

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs bash")


def _parse_results():
    """The benchmark's ``parse_results.py`` as a module."""
    spec = importlib.util.spec_from_file_location(
        "weak_scaling_parse_results", BENCH / "parse_results.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stub(directory: Path, name: str, body: str) -> Path:
    """Write an executable ``/bin/sh`` stub named ``name`` into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(f"#!/bin/sh\n{body}")
    path.chmod(0o755)
    return path


def _kempnerpulse(directory: Path, calls: Path) -> Path:
    """A ``kempnerpulse`` stub that logs its arguments and prints one 4-GPU snapshot."""
    return _stub(
        directory,
        "kempnerpulse",
        f"printf '%s\\n' \"$*\" >> \"{calls}\"\ncat <<'EOF'\n{SNAPSHOT}EOF\n",
    )


def _env(tmp_path: Path, path: str, **extra: str) -> dict[str, str]:
    """The test environment: ``HOME`` under ``tmp_path``, and no ``KEMPNERPULSE`` or
    ``SLURMD_NODENAME`` the caller does not set."""
    drop = {"KEMPNERPULSE", "SLURMD_NODENAME"}
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env["PATH"] = path
    env["HOME"] = str(tmp_path / "home")
    env.update(extra)
    return env


def _snapshots(pulse_dir: Path) -> list[str]:
    """The snapshot file names in ``pulse_dir``, sorted."""
    return sorted(p.name for p in pulse_dir.glob("*.csv"))


@pytest.mark.parametrize("lookup", ["path", "env", "home"])
def test_capture_writes_snapshots_the_report_folds_into_one_row(tmp_path, lookup):
    """Three snapshots named ``<config>_<host>_s<k>.csv``, with ``kempnerpulse`` found
    through ``KEMPNERPULSE``, on ``PATH`` or in ``~/.local/bin``, which ``pulse_summary``
    averages into the config's row."""
    bin_dir = tmp_path / "bin"
    _stub(bin_dir, "hostname", "echo node7\n")
    calls = tmp_path / "calls"
    path = f"{bin_dir}:{SYSTEM_PATH}"
    if lookup == "path":
        _kempnerpulse(bin_dir, calls)
        env = _env(tmp_path, path)
    elif lookup == "env":
        kp = _kempnerpulse(tmp_path / "elsewhere", calls)
        env = _env(tmp_path, path, KEMPNERPULSE=str(kp))
    else:
        _kempnerpulse(tmp_path / "home" / ".local" / "bin", calls)
        env = _env(tmp_path, path)
    pulse_dir = tmp_path / "results" / "pulse"
    result = subprocess.run(
        ["bash", str(CAPTURE), "13b_032gpu_tp4_fsdp8", str(pulse_dir), "3", "0"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert _snapshots(pulse_dir) == [f"13b_032gpu_tp4_fsdp8_node7_s{k}.csv" for k in (1, 2, 3)]
    assert calls.read_text().splitlines() == [KP_ARGS] * 3
    assert "3 of 3 snapshot(s)" in result.stderr
    summary = _parse_results().pulse_summary(tmp_path / "results")
    assert summary == {"13b_032gpu_tp4_fsdp8": SUMMARY}


@pytest.mark.parametrize("kempnerpulse", [None, "missing/kempnerpulse"])
def test_capture_without_kempnerpulse_says_why_and_exits_zero(tmp_path, kempnerpulse):
    """A missing tool costs the telemetry, never the job: one line on stderr, exit 0."""
    bin_dir = tmp_path / "bin"
    _stub(bin_dir, "hostname", "echo node7\n")
    path = f"{bin_dir}:{SYSTEM_PATH}"
    assert shutil.which("kempnerpulse", path=path) is None
    extra = {} if kempnerpulse is None else {"KEMPNERPULSE": str(tmp_path / kempnerpulse)}
    looked_at = tmp_path / (
        "home/.local/bin/kempnerpulse" if kempnerpulse is None else kempnerpulse
    )
    pulse_dir = tmp_path / "results" / "pulse"
    result = subprocess.run(
        ["bash", str(CAPTURE), "70b_032gpu_tp4_fsdp8", str(pulse_dir), "3", "0"],
        cwd=tmp_path,
        env=_env(tmp_path, path, **extra),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0
    lines = result.stderr.splitlines()
    assert len(lines) == 1, result.stderr
    assert f"kempnerpulse not found at {looked_at} " in lines[0]
    assert "no telemetry for 70b_032gpu_tp4_fsdp8" in lines[0]
    assert not pulse_dir.exists() or _snapshots(pulse_dir) == []


@pytest.mark.parametrize(
    "body", ["echo timestamp,gpu_id,gpu_util_pct\nexit 1\n", "exit 0\n"], ids=["fails", "empty"]
)
def test_capture_drops_a_failed_or_empty_snapshot_and_exits_zero(tmp_path, body):
    """A snapshot whose ``kempnerpulse`` call fails, or prints nothing, leaves no CSV behind
    and is not counted."""
    bin_dir = tmp_path / "bin"
    _stub(bin_dir, "hostname", "echo node7\n")
    _stub(bin_dir, "kempnerpulse", body)
    pulse_dir = tmp_path / "results" / "pulse"
    result = subprocess.run(
        ["bash", str(CAPTURE), "13b_064gpu_tp4_fsdp16", str(pulse_dir), "2", "0"],
        cwd=tmp_path,
        env=_env(tmp_path, f"{bin_dir}:{SYSTEM_PATH}"),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0
    assert _snapshots(pulse_dir) == []
    assert "snapshot 1 of 13b_064gpu_tp4_fsdp16 on node7 failed or was empty" in result.stderr
    assert "0 of 2 snapshot(s)" in result.stderr


@pytest.mark.parametrize(
    ("slurmd_nodename", "hostname", "host"),
    [
        (None, "gpu_node_7", "gpu-node-7"),
        ("gpu_node_8", "other", "gpu-node-8"),
        (None, "", "unknown"),
    ],
    ids=["hostname", "slurmd_nodename", "unknown"],
)
def test_capture_names_snapshots_by_a_node_name_without_underscores(
    tmp_path, slurmd_nodename, hostname, host
):
    """The host part of a snapshot's name is ``SLURMD_NODENAME``, else ``hostname -s``, with
    ``_`` turned into ``-`` and ``unknown`` when both are empty, so ``pulse_summary`` still
    splits the config name off."""
    bin_dir = tmp_path / "bin"
    _stub(bin_dir, "hostname", f"echo '{hostname}'\n")
    _kempnerpulse(bin_dir, tmp_path / "calls")
    extra = {} if slurmd_nodename is None else {"SLURMD_NODENAME": slurmd_nodename}
    pulse_dir = tmp_path / "results" / "pulse"
    result = subprocess.run(
        ["bash", str(CAPTURE), "70b_064gpu_tp4_fsdp16", str(pulse_dir), "1", "0"],
        cwd=tmp_path,
        env=_env(tmp_path, f"{bin_dir}:{SYSTEM_PATH}", **extra),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert _snapshots(pulse_dir) == [f"70b_064gpu_tp4_fsdp16_{host}_s1.csv"]
    summary = _parse_results().pulse_summary(tmp_path / "results")
    assert summary == {"70b_064gpu_tp4_fsdp16": "sm=60% tensor=40% dram=20% (n=4)"}


def _run_one(tmp_path: Path, bin_dir: Path, campaign: Path) -> subprocess.CompletedProcess[str]:
    """Run ``run_one.sbatch`` for one config with ``srun`` and ``ip`` stubbed out."""
    _stub(bin_dir, "srun", "exit 0\n")
    _stub(bin_dir, "ip", "exit 0\n")
    repo = tmp_path / "repo"
    repo.mkdir()
    env = _env(
        tmp_path,
        f"{bin_dir}:{SYSTEM_PATH}",
        DATA=str(tmp_path / "data"),
        REPO=str(repo),
        CAMPAIGN_DIR=str(campaign),
        RESULTS_DIR=str(tmp_path / "results"),
        SLURM_JOB_ID="1",
        SLURM_NNODES="1",
    )
    return subprocess.run(
        ["bash", str(RUN_ONE), "13b_128gpu_tp4_fsdp32", "--model.dim=64", "3"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_run_one_says_when_there_is_no_capture_script(tmp_path):
    """Without an executable ``pulse_capture.sh`` the job says it captured no telemetry."""
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    result = _run_one(tmp_path, tmp_path / "bin", campaign)
    assert result.returncode == 0, result.stderr
    assert f"no executable {campaign}/pulse_capture.sh" in result.stderr
    assert "no telemetry for 13b_128gpu_tp4_fsdp32" in result.stderr


def test_run_one_hands_the_capture_script_its_name_and_pulse_dir(tmp_path):
    """The benchmark's own capture script, called as ``run_one.sbatch`` calls it, writes the
    snapshots that ``parse_results.py`` reads from the results directory."""
    bin_dir = tmp_path / "bin"
    _stub(bin_dir, "sleep", "exit 0\n")
    _stub(bin_dir, "hostname", "echo node7\n")
    calls = tmp_path / "calls"
    _kempnerpulse(bin_dir, calls)
    result = _run_one(tmp_path, bin_dir, BENCH)
    assert result.returncode == 0, result.stderr
    assert "no telemetry" not in result.stderr
    pulse_dir = tmp_path / "results" / "pulse"
    assert _snapshots(pulse_dir) == [f"13b_128gpu_tp4_fsdp32_node7_s{k}.csv" for k in (1, 2, 3)]
    assert calls.read_text().splitlines() == [KP_ARGS] * 3
    summary = _parse_results().pulse_summary(tmp_path / "results")
    assert summary == {"13b_128gpu_tp4_fsdp32": SUMMARY}


@pytest.mark.parametrize("where", ["log_dir", "submit_dir", "cwd"])
def test_dcgm_monitor_logs_the_fields_and_stops_on_sigterm(tmp_path, where):
    """``_dcgm_monitor.sh`` writes ``dcgm_job<id>_<host>.log`` where the docs say, and
    ``exec``s ``dcgmi``, so a SIGTERM to its pid reaches ``dcgmi`` itself."""
    bin_dir = tmp_path / "bin"
    _stub(bin_dir, "hostname", "echo node7\n")
    _stub(
        bin_dir,
        "dcgmi",
        "trap 'echo got TERM; exit 0' TERM\necho \"$*\"\n"
        "while :; do echo sample; sleep 0.05; done\n",
    )
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    env = _env(tmp_path, f"{bin_dir}:{SYSTEM_PATH}", SLURM_JOB_ID="42", PWD=str(cwd))
    env.pop("KEMPNERFORGE_LOG_DIR", None)
    env.pop("SLURM_SUBMIT_DIR", None)
    if where == "log_dir":
        env["KEMPNERFORGE_LOG_DIR"] = str(tmp_path / "logs")
        log = tmp_path / "logs" / "dcgm_job42_node7.log"
    elif where == "submit_dir":
        env["SLURM_SUBMIT_DIR"] = str(tmp_path / "submit")
        log = tmp_path / "submit" / "logs" / "distributed" / "dcgm_job42_node7.log"
    else:
        log = cwd / "logs" / "distributed" / "dcgm_job42_node7.log"
    proc = subprocess.Popen(
        ["bash", str(DCGM_MONITOR)],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 30
        while not (log.exists() and "sample" in log.read_text()):
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        proc.send_signal(signal.SIGTERM)
        output, _ = proc.communicate(timeout=30)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    assert proc.returncode == 0
    assert output.strip() == f"[node7] dcgmi dmon -> {log}"
    lines = log.read_text().splitlines()
    assert lines[0] == "dmon -e 203,1002,1003,1004,1005,252,155,150 -d 1000"
    assert lines[-1] == "got TERM"
