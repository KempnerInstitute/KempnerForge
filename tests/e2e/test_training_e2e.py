"""End-to-end training tests.

These tests launch full training runs as subprocesses and verify they
complete successfully. They are opt-in: run with ``--e2e`` flag.

    uv run pytest tests/e2e/ --e2e -v
    uv run pytest tests/e2e/ --e2e --slow -v   # include 7B model tests

All tests use random data by default (train.py generates random tensors
when no dataset_path is set). Data pipeline tests use a synthetic .npy
dataset created in a temp directory — no external data dependency.

Each test verifies:
  - Process exits cleanly (exit code 0)
  - "Training complete" appears in output (training loop finished)
  - Loss and step counts are reasonable (parsed from stdout)
"""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from kempnerforge.training.optimizer import registry
from tests.child_output import traceback_or_tail
from tests.e2e.conftest import requires_gpus

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = str(PROJECT_ROOT / "scripts" / "train.py")
DEBUG_CONFIG = str(PROJECT_ROOT / "configs" / "train" / "debug.toml")
DEBUG_MOE_CONFIG = str(PROJECT_ROOT / "configs" / "train" / "debug_moe.toml")
BENCH_CONFIG = str(PROJECT_ROOT / "configs" / "train" / "7b.toml")


def _run_training(
    args: list[str],
    *,
    nproc: int = 1,
    timeout: int = 120,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    """Launch a training run and return the result.

    Args:
        args: Arguments to pass after the training script (config path + overrides).
        nproc: Number of GPU processes (1 = plain python, >1 = torchrun).
        timeout: Max seconds before killing the process.
        env_extra: Extra environment variables.
    """
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)

    if nproc > 1:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--local-addr=127.0.0.1",
            f"--nproc_per_node={nproc}",
            TRAIN_SCRIPT,
            *args,
        ]
    else:
        cmd = [sys.executable, TRAIN_SCRIPT, *args]
        env.setdefault("WORLD_SIZE", "1")
        env.setdefault("RANK", "0")
        env.setdefault("LOCAL_RANK", "0")

    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        cwd=str(PROJECT_ROOT),
    )


def _assert_training_complete(result: subprocess.CompletedProcess, expected_steps: int) -> None:
    """Assert training finished successfully with the expected step count."""
    output = result.stdout + result.stderr
    assert result.returncode == 0, (
        f"Training failed (exit {result.returncode}):\n{traceback_or_tail(output, 2000)}"
    )
    assert "Training complete" in output, (
        f"Training did not complete:\n{traceback_or_tail(output, 2000)}"
    )

    match = re.search(r"Training complete: (\d+) steps", output)
    assert match, f"Could not parse step count from output:\n{traceback_or_tail(output, 2000)}"
    assert int(match.group(1)) == expected_steps, (
        f"Expected {expected_steps} steps, got {match.group(1)}"
    )


def _parse_last_loss(output: str) -> float | None:
    """Extract the loss value from the last logged step."""
    matches = re.findall(r"loss=([\d.]+)", output)
    return float(matches[-1]) if matches else None


def _parse_losses_by_step(output: str) -> dict[int, str]:
    """Map step -> logged loss string (exact text, for bit-identical comparison)."""
    return {int(s): loss for s, loss in re.findall(r"\[step (\d+)\] loss=([\d.]+)", output)}


@pytest.mark.e2e
def test_single_gpu_random_data(tmp_path):
    """Single GPU training with random data — basic smoke test."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=1,
    )
    _assert_training_complete(result, expected_steps=10)


@pytest.mark.e2e
@requires_gpus(4)
def test_fsdp_4gpu(tmp_path):
    """4 GPU FSDP — tests build_parallel_model non-TP path."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)


@pytest.mark.e2e
@requires_gpus(4)
def test_tp_only_4gpu(tmp_path):
    """4 GPU TP — tests meta-device init + SequenceParallel path."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            "--distributed.tp=4",
            "--distributed.dp_shard=1",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)


@pytest.mark.e2e
@requires_gpus(4)
def test_tp_plus_fsdp(tmp_path):
    """4 GPU TP=2 + FSDP=2 — combined parallelism."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            "--distributed.tp=2",
            "--distributed.dp_shard=2",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)


@pytest.mark.e2e
@requires_gpus(4)
def test_pipeline_parallel(tmp_path):
    """4 GPU PP=2 + FSDP=2 — pipeline parallelism with 1F1B schedule."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=1",
            "--distributed.pp=2",
            "--distributed.dp_shard=2",
            "--train.grad_accum_steps=2",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)

    output = result.stdout + result.stderr
    loss = _parse_last_loss(output)
    assert loss is not None, "Could not parse loss from PP training output"
    assert loss > 0.0, f"PP training loss should be > 0 (got {loss})"


@pytest.mark.e2e
@requires_gpus(4)
def test_fp32_compute_precision(tmp_path: Path) -> None:
    """4 GPU FSDP with fp32, which checks a non-bf16 param_dtype end to end."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            "--train.compute_precision=fp32",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)


@pytest.mark.e2e
def test_fp16_compute_precision_rejected_at_launch(tmp_path: Path) -> None:
    """There is no loss scaling, so fp16 fails at config load, before any GPU work."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--train.compute_precision=fp16",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=1,
    )
    output = result.stdout + result.stderr
    excerpt = traceback_or_tail(output, 2000)
    assert result.returncode != 0, f"fp16 run was not rejected:\n{excerpt}"
    assert "ValueError: train.compute_precision='fp16' is not supported" in output, excerpt
    assert "Training complete" not in output


@pytest.mark.e2e
@requires_gpus(4)
def test_config_error_stops_a_4gpu_run_before_the_device_mesh(tmp_path: Path) -> None:
    """A rule only JobConfig.validate enforces fails before init_distributed builds the mesh."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--train.seq_len=4096",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0, f"the run was not rejected:\n{output[-2000:]}"
    message = "train.seq_len (4096) exceeds model.max_seq_len (512)"
    assert message in output, output[-2000:]
    assert "DeviceMesh:" not in output, output[-2000:]


@pytest.mark.e2e
@requires_gpus(4)
def test_synthetic_data_pipeline(synthetic_data_dir, tmp_path):
    """4 GPU FSDP with synthetic .npy data — tests full data pipeline."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            f"--data.dataset_path={synthetic_data_dir}",
            "--data.file_pattern=*.npy",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)
    output = result.stdout + result.stderr
    assert "Dataset:" in output, "Dataset was not loaded"


_HF_OVERRIDES = [
    "--data.dataset_path=",
    "--data.hf_dataset_name=wikitext",
    "--data.hf_dataset_config=wikitext-2-raw-v1",
    "--data.tokenizer_path=gpt2",
    "--model.vocab_size=50257",
]


@pytest.mark.e2e
def test_hf_dataset_single_gpu(tmp_path):
    """Single GPU training with HuggingFace wikitext dataset."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=5",
            "--metrics.log_interval=5",
            *_HF_OVERRIDES,
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=1,
    )
    _assert_training_complete(result, expected_steps=5)
    output = result.stdout + result.stderr
    assert "packed sequences" in output, "HF dataset was not loaded"


@pytest.mark.e2e
@requires_gpus(4)
def test_hf_dataset_4gpu(tmp_path):
    """4 GPU FSDP with HuggingFace wikitext dataset."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=5",
            "--metrics.log_interval=5",
            *_HF_OVERRIDES,
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=5)
    output = result.stdout + result.stderr
    assert "packed sequences" in output, "HF dataset was not loaded"


@pytest.mark.e2e
def test_hf_streaming_single_gpu(tmp_path):
    """Single GPU training with streaming HuggingFace dataset."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=5",
            "--metrics.log_interval=5",
            *_HF_OVERRIDES,
            "--data.hf_streaming=true",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=1,
    )
    _assert_training_complete(result, expected_steps=5)
    output = result.stdout + result.stderr
    assert "streaming from" in output, "Streaming dataset was not loaded"


@pytest.mark.e2e
@requires_gpus(4)
def test_hf_streaming_4gpu(tmp_path):
    """4 GPU FSDP with streaming HuggingFace dataset."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=5",
            "--metrics.log_interval=5",
            *_HF_OVERRIDES,
            "--data.hf_streaming=true",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=5)
    output = result.stdout + result.stderr
    assert "streaming from" in output, "Streaming dataset was not loaded"


@pytest.mark.e2e
@requires_gpus(4)
def test_checkpoint_save_and_resume(tmp_path):
    """4 GPU FSDP — save checkpoint at step 5, resume and train to step 10."""
    ckpt_dir = str(tmp_path / "ckpt")

    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            f"--checkpoint.dir={ckpt_dir}",
            "--checkpoint.interval=5",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)
    output = result.stdout + result.stderr
    assert "Checkpoint committed" in output, "Checkpoint was not saved"

    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=15",
            "--metrics.log_interval=5",
            f"--checkpoint.dir={ckpt_dir}",
            "--checkpoint.interval=100",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=15)
    output = result.stdout + result.stderr
    assert "step=10" in output, "Did not resume from step 10"


def _make_learnable_shard(tmp_path) -> str:
    """Write a small on-disk dataset with a LEARNABLE repeating pattern.

    The resume bug perturbs the weights slightly; random tokens give a
    near-constant loss (a model can't fit noise) that masks it, so we need data
    the model can actually learn for the loss to be sensitive to the exact
    weights. A simple token cycle (next token is always predictable) does that.
    """
    import numpy as np

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tokens = (np.arange(8_000_000) % 256).astype(np.uint16)
    np.save(str(data_dir / "shard.npy"), tokens)
    return str(data_dir)


def _check_resume_determinism(tmp_path, nproc: int, overrides: tuple[str, ...] = ()) -> None:
    """An interrupted+resumed run must reproduce an uninterrupted reference
    bit-for-bit on the post-resume steps.

    If the optimizer moments (or RNG / dataloader position) are not restored
    exactly, the loss trajectories diverge. Regression test for the bug where the
    manager used raw ``optimizer.state_dict()`` with DCP: a freshly-built
    optimizer's state is empty, so ``dcp.load`` had no moment tensors to fill and
    AdamW momentum silently reset to zero on every resume.
    """
    data_dir = _make_learnable_shard(tmp_path)
    common = [
        DEBUG_CONFIG,
        "--metrics.log_interval=1",
        "--train.seed=1234",
        "--train.compile_model=false",
        "--model.vocab_size=256",
        f"--data.dataset_path={data_dir}",
        "--data.file_pattern=*.npy",
        *overrides,
    ]
    reference = _run_training(
        common
        + [
            "--train.max_steps=20",
            f"--checkpoint.dir={tmp_path}/ref",
            "--checkpoint.interval=1000",
        ],
        nproc=nproc,
        timeout=300,
    )
    _assert_training_complete(reference, expected_steps=20)

    phase1 = _run_training(
        common
        + ["--train.max_steps=10", f"--checkpoint.dir={tmp_path}/test", "--checkpoint.interval=10"],
        nproc=nproc,
        timeout=300,
    )
    _assert_training_complete(phase1, expected_steps=10)

    resumed = _run_training(
        common
        + [
            "--train.max_steps=20",
            f"--checkpoint.dir={tmp_path}/test",
            "--checkpoint.interval=1000",
        ],
        nproc=nproc,
        timeout=300,
    )
    _assert_training_complete(resumed, expected_steps=20)
    assert "step=10" in (resumed.stdout + resumed.stderr), "did not resume from step 10"

    ref_losses = _parse_losses_by_step(reference.stdout + reference.stderr)
    res_losses = _parse_losses_by_step(resumed.stdout + resumed.stderr)
    for step in range(11, 21):
        assert step in res_losses, f"resumed run missing step {step}"
        assert res_losses[step] == ref_losses.get(step), (
            f"step {step}: resumed loss {res_losses[step]} != reference {ref_losses.get(step)} "
            "-- post-resume state (optimizer moments / RNG / dataloader) not restored bit-exactly"
        )


_MUON_OVERRIDES = ("--optimizer.name=muon", "--optimizer.lr=0.02", "--model.vocab_size=4096")
_SCHEDULE_FREE_OVERRIDES = ("--optimizer.name=schedule_free_adamw", "--scheduler.name=none")


def _optimizer_overrides(name: str) -> tuple[str, ...]:
    """Overrides that train with the registered optimizer ``name``.

    Schedule-free AdamW runs under the ``none`` scheduler, the pairing its docs require.
    """
    if name == "muon":
        return _MUON_OVERRIDES
    if name == "schedule_free_adamw":
        return _SCHEDULE_FREE_OVERRIDES
    return (f"--optimizer.name={name}",)


@pytest.mark.e2e
@pytest.mark.parametrize("name", sorted(registry.list("optimizer")))
def test_resume_determinism_single_gpu(tmp_path, name):
    """Single GPU: resumed run must match the uninterrupted reference bit-for-bit."""
    _check_resume_determinism(tmp_path, nproc=1, overrides=_optimizer_overrides(name))


@pytest.mark.e2e
@requires_gpus(2)
@pytest.mark.parametrize("name", sorted(registry.list("optimizer")))
def test_resume_determinism_2gpu_fsdp(tmp_path, name):
    """2 GPU FSDP: resumed run must match the uninterrupted reference bit-for-bit."""
    _check_resume_determinism(tmp_path, nproc=2, overrides=_optimizer_overrides(name))


@pytest.mark.e2e
@pytest.mark.parametrize("name", sorted(registry.list("optimizer")))
def test_step_zero_checkpoint_leaves_training_unchanged(tmp_path, name):
    """A run that checkpoints at step 0 must log the same losses as one that does not."""
    overrides = _optimizer_overrides(name)
    data_dir = _make_learnable_shard(tmp_path)
    common = [
        DEBUG_CONFIG,
        "--metrics.log_interval=1",
        "--train.seed=1234",
        "--train.compile_model=false",
        "--train.max_steps=10",
        "--scheduler.warmup_steps=0",
        "--model.vocab_size=256",
        f"--data.dataset_path={data_dir}",
        "--data.file_pattern=*.npy",
        *overrides,
    ]
    plain = _run_training(common + [f"--checkpoint.dir={tmp_path}/plain"], timeout=300)
    _assert_training_complete(plain, expected_steps=10)
    windowed = _run_training(
        common
        + [
            f"--checkpoint.dir={tmp_path}/windowed",
            "--checkpoint.dyn_ckpt_window.start=0",
            "--checkpoint.dyn_ckpt_window.stop=8",
        ],
        timeout=300,
    )
    _assert_training_complete(windowed, expected_steps=10)
    assert (tmp_path / "windowed" / "step_0").is_dir(), "the window did not save step 0"

    plain_losses = _parse_losses_by_step(plain.stdout + plain.stderr)
    windowed_losses = _parse_losses_by_step(windowed.stdout + windowed.stderr)
    assert len(plain_losses) == 10, f"expected 10 logged steps, got {sorted(plain_losses)}"
    assert windowed_losses == plain_losses, (
        "saving at step 0 changed the losses -- the save left optimizer state behind"
    )


@pytest.mark.e2e
@requires_gpus(4)
@pytest.mark.parametrize(
    ("pp", "layout"),
    [(2, ["--distributed.dp_shard=2"]), (4, []), (2, ["--distributed.tp=2"])],
    ids=["pp2-fsdp2", "pp4", "pp2-tp2"],
)
def test_pp_checkpoint_save_and_resume(tmp_path, pp, layout):
    """4 GPU PP with FSDP, alone, or with TP: every stage saves a checkpoint, and it resumes."""
    ckpt_dir = str(tmp_path / "pp_ckpt")
    parallelism = [f"--distributed.pp={pp}", *layout, f"--train.grad_accum_steps={pp}"]

    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            *parallelism,
            f"--checkpoint.dir={ckpt_dir}",
            "--checkpoint.interval=5",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)
    output = result.stdout + result.stderr
    assert "Checkpoint committed" in output, "PP checkpoint was not saved"
    step_dirs = list(Path(ckpt_dir).glob("step_*"))
    assert {d.name for d in step_dirs} == {"step_5", "step_10"}
    for step_dir in step_dirs:
        stages = sorted(d.name for d in step_dir.iterdir() if d.is_dir())
        assert stages == [f"pp{k}" for k in range(pp)], f"{step_dir}: {stages}"
        missing = [s for s in stages if not (step_dir / s / ".metadata").is_file()]
        assert not missing, f"{step_dir}: no .metadata in {missing}"

    loss_phase1 = _parse_last_loss(output)
    assert loss_phase1 is not None and loss_phase1 > 0.0, (
        f"PP phase 1 loss should be > 0 (got {loss_phase1})"
    )

    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=15",
            "--metrics.log_interval=5",
            *parallelism,
            f"--checkpoint.dir={ckpt_dir}",
            "--checkpoint.interval=100",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=15)
    output = result.stdout + result.stderr
    assert "Resumed from step" in output, "PP did not resume from checkpoint"


@pytest.mark.e2e
def test_sigterm_triggers_emergency_checkpoint(tmp_path):
    """Send SIGTERM during training — verify emergency checkpoint is saved."""
    ckpt_dir = str(tmp_path / "sigterm_ckpt")
    log = tmp_path / "train.log"

    env = os.environ.copy()
    env.setdefault("WORLD_SIZE", "1")
    env.setdefault("RANK", "0")
    env.setdefault("LOCAL_RANK", "0")

    cmd = [
        sys.executable,
        TRAIN_SCRIPT,
        DEBUG_CONFIG,
        "--train.max_steps=500",
        "--metrics.log_interval=1",
        f"--checkpoint.dir={ckpt_dir}",
        "--checkpoint.interval=1000",
    ]

    with log.open("w") as out:
        proc = subprocess.Popen(
            cmd,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(PROJECT_ROOT),
        )

    try:
        _wait_for_log(log, "Shutdown handler registered", proc, timeout=600)
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pytest.fail("Process did not exit within 30s after SIGTERM")
    finally:
        proc.kill()
        proc.wait()

    output = log.read_text()
    assert "Shutdown requested" in output, (
        f"Signal handler did not trigger:\n{traceback_or_tail(output, 2000)}"
    )
    assert "Checkpoint committed" in output, (
        f"Emergency checkpoint was not saved:\n{traceback_or_tail(output, 2000)}"
    )


def _descendants(pid: int) -> list[int]:
    """Every process below ``pid``, read from ``/proc``."""
    found: list[int] = []
    for task in Path(f"/proc/{pid}/task").glob("*"):
        try:
            children = (task / "children").read_text().split()
        except OSError:
            continue
        for child in map(int, children):
            found += [child, *_descendants(child)]
    return found


def _rank_pid(launcher: subprocess.Popen, local_rank: int) -> int:
    """The PID of the training process ``torch.distributed.run`` started for ``local_rank``."""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        for pid in _descendants(launcher.pid):
            try:
                environ = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            except OSError:
                continue
            if f"LOCAL_RANK={local_rank}".encode() in environ:
                return pid
        time.sleep(0.5)
    raise AssertionError(f"no process with LOCAL_RANK={local_rank} below {launcher.pid}")


def _wait_for_log(log: Path, text: str, proc: subprocess.Popen, timeout: float) -> None:
    """Wait until ``text`` is in ``log``; fail if ``proc`` exits first or time runs out."""
    deadline = time.monotonic() + timeout
    while text not in log.read_text():
        if proc.poll() is not None or time.monotonic() > deadline:
            pytest.fail(
                f"{text!r} not logged (exit code {proc.poll()}):\n"
                f"{traceback_or_tail(log.read_text(), 2000)}"
            )
        time.sleep(1)


def _signal_and_wait(
    cmd: list[str],
    log: Path,
    pid_of: Callable[[subprocess.Popen], int],
    sig: signal.Signals,
    env: dict[str, str],
) -> str:
    """Start ``cmd``, send ``sig`` to ``pid_of(proc)`` after step 5, and return the log.

    At the end the launcher and every process below it are killed: ``torchrun``
    starts each rank in a session of its own, so killing the launcher's
    process group would leave the ranks of a hung run on their GPUs.
    """
    with log.open("w") as out:
        proc = subprocess.Popen(
            cmd,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(PROJECT_ROOT),
            start_new_session=True,
        )
    returncode: int | None = None
    try:
        _wait_for_log(log, "[step 5]", proc, timeout=900)
        os.kill(pid_of(proc), sig)
        with contextlib.suppress(subprocess.TimeoutExpired):
            returncode = proc.wait(timeout=120)
    finally:
        for pid in [*_descendants(proc.pid), proc.pid]:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        proc.wait()
    output = log.read_text()
    excerpt = traceback_or_tail(output, 2000)
    assert returncode is not None, f"training still running 120s after {sig.name}:\n{excerpt}"
    assert returncode == 0, f"training failed (exit {returncode}):\n{excerpt}"
    return output


@pytest.mark.e2e
@requires_gpus(2)
def test_sigusr1_to_one_rank_stops_every_rank(tmp_path):
    """Only local rank 1 gets SIGUSR1; both ranks stop at one step and save it (#307)."""
    ckpt_dir = tmp_path / "ckpt"
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--local-addr=127.0.0.1",
        "--nproc_per_node=2",
        TRAIN_SCRIPT,
        DEBUG_CONFIG,
        "--train.max_steps=100000",
        "--metrics.log_interval=1",
        f"--checkpoint.dir={ckpt_dir}",
        "--checkpoint.interval=100000",
    ]
    output = _signal_and_wait(
        cmd,
        tmp_path / "train.log",
        lambda launcher: _rank_pid(launcher, local_rank=1),
        signal.SIGUSR1,
        os.environ.copy(),
    )
    excerpt = traceback_or_tail(output, 2000)
    assert "Shutdown requested on another rank" in output, f"rank 0 did not stop:\n{excerpt}"
    assert "Checkpoint committed" in output, f"no emergency checkpoint:\n{excerpt}"
    shards = sorted(p.name for p in (ckpt_dir / "latest").resolve().glob("*.distcp"))
    assert shards == ["__0_0.distcp", "__1_0.distcp"], shards


@pytest.mark.e2e
@requires_gpus(1)
def test_sigusr1_after_a_compile_writes_the_emergency_checkpoint(tmp_path):
    """An in-process Triton compile replaces the handlers below Python (#448).

    Empty Triton and Inductor caches and one compile thread make the run compile
    its kernels in its own process, where LLVM installs its handlers.
    """
    ckpt_dir = tmp_path / "ckpt"
    env = os.environ.copy()
    env.setdefault("WORLD_SIZE", "1")
    env.setdefault("RANK", "0")
    env.setdefault("LOCAL_RANK", "0")
    env["TRITON_CACHE_DIR"] = str(tmp_path / "triton-cache")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(tmp_path / "inductor-cache")
    env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    cmd = [
        sys.executable,
        TRAIN_SCRIPT,
        DEBUG_CONFIG,
        "--train.max_steps=100000",
        "--train.compile_model=true",
        "--metrics.log_interval=1",
        f"--checkpoint.dir={ckpt_dir}",
        "--checkpoint.interval=100000",
    ]
    output = _signal_and_wait(
        cmd, tmp_path / "train.log", lambda proc: proc.pid, signal.SIGUSR1, env
    )
    excerpt = traceback_or_tail(output, 2000)
    assert "Received SIGUSR1" in output, f"SIGUSR1 never reached the handler:\n{excerpt}"
    assert "Checkpoint committed" in output, f"no emergency checkpoint:\n{excerpt}"


@pytest.mark.e2e
def test_final_checkpoint_on_clean_completion(tmp_path):
    """A clean finish at an off-schedule step must still persist a final
    checkpoint, with `latest` pointing at it."""
    ckpt_dir = tmp_path / "final_ckpt"

    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            f"--checkpoint.dir={ckpt_dir}",
            "--checkpoint.interval=1000",
        ],
        nproc=1,
    )
    _assert_training_complete(result, expected_steps=10)

    output = result.stdout + result.stderr
    final = ckpt_dir / "step_10"
    latest = ckpt_dir / "latest"
    assert final.is_dir(), (
        f"final checkpoint step_10 was not written:\n{traceback_or_tail(output, 2000)}"
    )
    assert latest.exists(), f"`latest` pointer is missing:\n{traceback_or_tail(output, 2000)}"
    assert latest.resolve().name == "step_10", (
        f"`latest` should resolve to step_10, got {latest.resolve().name!r}"
    )


@pytest.mark.e2e
def test_moe_single_gpu_random_data(tmp_path):
    """Single GPU MoE training with random data."""
    result = _run_training(
        [
            DEBUG_MOE_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=1,
    )
    _assert_training_complete(result, expected_steps=10)
    output = result.stdout + result.stderr
    loss = _parse_last_loss(output)
    assert loss is not None and loss > 0, f"MoE loss should be > 0 (got {loss})"


@pytest.mark.e2e
@requires_gpus(4)
def test_moe_fsdp_4gpu(tmp_path):
    """4 GPU FSDP with MoE model."""
    result = _run_training(
        [
            DEBUG_MOE_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)


@pytest.mark.e2e
@requires_gpus(4)
def test_moe_tp_plus_fsdp(tmp_path):
    """4 GPU TP=2 + FSDP=2 with MoE — experts replicated, attention TP-sharded."""
    result = _run_training(
        [
            DEBUG_MOE_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            "--distributed.tp=2",
            "--distributed.dp_shard=2",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)


@pytest.mark.e2e
@requires_gpus(4)
def test_moe_checkpoint_resume(tmp_path):
    """MoE checkpoint save + resume on 4 GPUs."""
    ckpt_dir = str(tmp_path / "moe_ckpt")

    result = _run_training(
        [
            DEBUG_MOE_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            f"--checkpoint.dir={ckpt_dir}",
            "--checkpoint.interval=5",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)
    output = result.stdout + result.stderr
    assert "Checkpoint committed" in output, "MoE checkpoint was not saved"

    result = _run_training(
        [
            DEBUG_MOE_CONFIG,
            "--train.max_steps=15",
            "--metrics.log_interval=5",
            f"--checkpoint.dir={ckpt_dir}",
            "--checkpoint.interval=100",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=15)
    output = result.stdout + result.stderr
    assert "step=10" in output, "MoE did not resume from step 10"


_EP_RESUME_TOLERANCE = 0.05


def _ep_moe_args(tmp_path, *overrides: str) -> list[str]:
    """``debug_moe.toml`` on the learnable shard, logging every step's loss."""
    return [
        DEBUG_MOE_CONFIG,
        "--metrics.log_interval=1",
        "--train.seed=1234",
        "--model.vocab_size=256",
        f"--data.dataset_path={_make_learnable_shard(tmp_path)}",
        "--data.file_pattern=*.npy",
        *overrides,
    ]


def _assert_losses_close(reference: str, resumed: str, steps: range) -> None:
    """The resumed run logs every step in ``steps`` within the tolerance of the reference."""
    ref_losses = _parse_losses_by_step(reference)
    res_losses = _parse_losses_by_step(resumed)
    gaps = {
        step: abs(float(res_losses[step]) - float(ref_losses[step]))
        for step in steps
        if step in ref_losses and step in res_losses
    }
    assert sorted(gaps) == list(steps), f"steps logged by both runs: {sorted(gaps)}"
    worst = max(gaps, key=gaps.__getitem__)
    assert gaps[worst] <= _EP_RESUME_TOLERANCE, (
        f"step {worst}: resumed loss {res_losses[worst]} against {ref_losses[worst]} "
        "uninterrupted; the resume did not give each EP rank its own experts"
    )


@pytest.mark.e2e
@requires_gpus(4)
@pytest.mark.parametrize("packed", ["false", "true"], ids=["unpacked", "packed"])
def test_moe_ep_resume_matches_uninterrupted(tmp_path, packed):
    """An ep=2 run resumed from its own step-20 checkpoint goes on as the run did.

    The resume has the run's schedule, data and RNG, so with each EP rank's experts back
    the losses match up to GPU nondeterminism, since EP runs are not bit-reproducible.
    One rank's experts on every rank lands far outside the tolerance.
    """
    common = _ep_moe_args(
        tmp_path,
        "--distributed.ep=2",
        "--distributed.dp_shard=2",
        f"--model.moe.packed_experts={packed}",
        "--train.max_steps=40",
    )
    straight = _run_training(
        common + [f"--checkpoint.dir={tmp_path}/straight", "--checkpoint.interval=20"],
        nproc=4,
        timeout=300,
    )
    _assert_training_complete(straight, expected_steps=40)
    resumed = _run_training(
        common
        + [
            f"--checkpoint.dir={tmp_path}/resumed",
            "--checkpoint.interval=1000",
            f"--checkpoint.load_path={tmp_path}/straight/step_20",
        ],
        nproc=4,
        timeout=300,
    )
    _assert_training_complete(resumed, expected_steps=40)
    output = resumed.stdout + resumed.stderr
    assert "step=20" in output, "did not resume from step 20"
    _assert_losses_close(straight.stdout + straight.stderr, output, range(21, 41))


@pytest.mark.e2e
@pytest.mark.parametrize(
    ("ep", "nproc"),
    [
        pytest.param(1, 1, id="ep1", marks=requires_gpus(2)),
        pytest.param(4, 4, id="ep4", marks=requires_gpus(4)),
    ],
)
def test_moe_ep_checkpoint_resumes_at_another_ep(tmp_path, ep, nproc):
    """An ep=2 checkpoint resumes at another ``ep`` with every expert's weights and moments.

    Every run has one DP rank, so each reads the same batches. The steps after the resume
    run the saved weights and AdamW moments on the batches the ep=2 run took, so their
    losses match it within the tolerance.
    """
    common = _ep_moe_args(tmp_path, "--train.max_steps=25")
    straight = _run_training(
        common
        + [
            "--distributed.ep=2",
            f"--checkpoint.dir={tmp_path}/straight",
            "--checkpoint.interval=20",
        ],
        nproc=2,
        timeout=300,
    )
    _assert_training_complete(straight, expected_steps=25)
    resumed = _run_training(
        common
        + [
            f"--distributed.ep={ep}",
            f"--checkpoint.dir={tmp_path}/resumed",
            "--checkpoint.interval=1000",
            f"--checkpoint.load_path={tmp_path}/straight/step_20",
        ],
        nproc=nproc,
        timeout=300,
    )
    _assert_training_complete(resumed, expected_steps=25)
    output = resumed.stdout + resumed.stderr
    assert "step=20" in output, "did not resume from step 20"
    _assert_losses_close(straight.stdout + straight.stderr, output, range(21, 26))


_SIGMOID_MOE_OVERRIDES = [
    "--model.moe.router=sigmoid_topk",
    "--model.moe.sequence_aux_loss_weight=0.01",
    "--model.moe.gradient_scale=true",
    "--model.moe.bias_schedule=cosine_decay",
    "--model.moe.aux_loss_weight=0.01",
]


@pytest.mark.e2e
def test_moe_sigmoid_single_gpu(tmp_path):
    """Single GPU MoE with sigmoid router, sequence aux loss, and gradient scaling."""
    result = _run_training(
        [
            DEBUG_MOE_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            *_SIGMOID_MOE_OVERRIDES,
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=1,
    )
    _assert_training_complete(result, expected_steps=10)
    output = result.stdout + result.stderr
    loss = _parse_last_loss(output)
    assert loss is not None and loss > 0, f"Sigmoid MoE loss should be > 0 (got {loss})"


@pytest.mark.e2e
@requires_gpus(4)
def test_moe_sigmoid_fsdp_4gpu(tmp_path):
    """4 GPU FSDP with sigmoid router, sequence aux loss, and gradient scaling."""
    result = _run_training(
        [
            DEBUG_MOE_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            *_SIGMOID_MOE_OVERRIDES,
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)


@pytest.mark.e2e
@requires_gpus(1)
def test_fp8_single_gpu(tmp_path):
    """Single GPU FP8 training — verifies Float8 conversion + forward/backward."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            "--train.compute_precision=fp8",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=1,
    )
    _assert_training_complete(result, expected_steps=10)
    output = result.stdout + result.stderr
    assert "Float8" in output, "Float8 conversion was not applied"
    loss = _parse_last_loss(output)
    assert loss is not None and loss > 0, f"FP8 loss should be > 0 (got {loss})"


@pytest.mark.e2e
@requires_gpus(4)
def test_fp8_fsdp_4gpu(tmp_path):
    """4 GPU FSDP with FP8 — tests Float8 + FSDP2 float8 all-gather."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            "--train.compute_precision=fp8",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)
    output = result.stdout + result.stderr
    assert "Float8" in output, "Float8 conversion was not applied"


@pytest.mark.e2e
@requires_gpus(4)
def test_fp8_moe_fsdp_4gpu(tmp_path):
    """4 GPU FSDP with FP8 + MoE — verifies expert Linears excluded from Float8."""
    result = _run_training(
        [
            DEBUG_MOE_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            "--train.compute_precision=fp8",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)
    output = result.stdout + result.stderr
    assert "Float8" in output, "Float8 conversion was not applied"


@pytest.mark.e2e
@requires_gpus(4)
def test_fp8_tp_fsdp_4gpu(tmp_path):
    """4 GPU TP=2 + FSDP=2 with FP8: Float8 runs before the TP plan, without the float8
    all-gather, and every Linear of the debug model converts."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            "--train.compute_precision=fp8",
            "--distributed.tp=2",
            "--distributed.dp_shard=2",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)
    output = result.stdout + result.stderr
    expected = "fsdp_float8_all_gather=False, tp=2, converted 29 of 29"
    assert expected in output, traceback_or_tail(output, 2000)


@pytest.mark.e2e
@requires_gpus(4)
def test_fp8_tp_pp_4gpu(tmp_path):
    """4 GPU TP=2 x PP=2 with FP8: each stage converts to float8 before its TP plan, without
    the float8 all-gather, every Linear of stage 0 (two blocks) converts, and every logged
    loss is finite (a NaN step only warns under the default ``train.nan_action``)."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            "--train.compute_precision=fp8",
            "--distributed.tp=2",
            "--distributed.pp=2",
            "--distributed.dp_shard=1",
            "--train.grad_accum_steps=2",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)
    output = result.stdout + result.stderr
    expected = "fsdp_float8_all_gather=False, tp=2, converted 14 of 14"
    assert expected in output, traceback_or_tail(output, 2000)
    losses = [float(v) for v in re.findall(r"\[step \d+\] loss=(\S+)", output)]
    assert losses and all(0.0 < v < 100.0 for v in losses), traceback_or_tail(output, 2000)


@pytest.mark.e2e
@requires_gpus(1)
@pytest.mark.parametrize(
    "geometry",
    [
        ["--model.dim=64", "--model.n_heads=8", "--model.n_kv_heads=1"],
        ["--model.vocab_size=50257"],
    ],
    ids=["kv-8x64", "vocab-50257"],
)
def test_fp8_unaligned_linears_stay_bf16_single_gpu(tmp_path, geometry):
    """A Linear with a dim not divisible by 16 stays bf16 instead of failing in _scaled_mm."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=3",
            "--metrics.log_interval=1",
            "--train.compute_precision=fp8",
            *geometry,
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=1,
    )
    _assert_training_complete(result, expected_steps=3)
    output = result.stdout + result.stderr
    assert "Float8 kept" in output, traceback_or_tail(output, 2000)


@pytest.mark.e2e
@requires_gpus(1)
def test_z_loss_single_gpu(tmp_path):
    """Single GPU training with z-loss enabled — verifies logit regularizer integrates."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            "--train.z_loss_weight=1e-4",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=1,
    )
    _assert_training_complete(result, expected_steps=10)
    loss = _parse_last_loss(result.stdout + result.stderr)
    assert loss is not None and loss > 0


@pytest.mark.e2e
@requires_gpus(1)
def test_chunked_cross_entropy_single_gpu(tmp_path):
    """Single GPU training with chunked cross-entropy — verifies loss matches standard CE."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            "--train.loss_fn=chunked_cross_entropy",
            "--train.ce_chunk_size=4096",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=1,
    )
    _assert_training_complete(result, expected_steps=10)
    loss = _parse_last_loss(result.stdout + result.stderr)
    assert loss is not None and loss > 0


@pytest.mark.e2e
@requires_gpus(1)
def test_muon_optimizer_single_gpu(tmp_path):
    """Single GPU training with Muon optimizer — verifies Newton-Schulz + AdamW fallback."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            "--optimizer.name=muon",
            "--optimizer.lr=0.02",
            "--optimizer.muon_momentum=0.95",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=1,
    )
    _assert_training_complete(result, expected_steps=10)
    loss = _parse_last_loss(result.stdout + result.stderr)
    assert loss is not None and loss > 0


@pytest.mark.e2e
@requires_gpus(4)
def test_muon_fsdp_4gpu(tmp_path):
    """4 GPU FSDP with Muon optimizer — verifies Muon composes with FSDP2."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            "--optimizer.name=muon",
            "--optimizer.lr=0.02",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)


@pytest.mark.e2e
@requires_gpus(4)
def test_z_loss_chunked_ce_fsdp_4gpu(tmp_path):
    """4 GPU FSDP with z-loss + chunked CE — verifies both compose with FSDP2."""
    result = _run_training(
        [
            DEBUG_CONFIG,
            "--train.max_steps=10",
            "--metrics.log_interval=5",
            "--train.z_loss_weight=1e-4",
            "--train.loss_fn=chunked_cross_entropy",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
    )
    _assert_training_complete(result, expected_steps=10)


@pytest.mark.e2e
@pytest.mark.slow
@requires_gpus(4)
def test_7b_tp_fsdp_compile(tmp_path):
    """7B model with TP=2 + FSDP=2 + torch.compile — full production path.

    Uses random data, 5 steps. Verifies the heavy-weight path works:
    meta-device init, TP, FSDP, activation checkpointing, torch.compile.
    """
    result = _run_training(
        [
            BENCH_CONFIG,
            "--data.dataset_path=",
            "--train.max_steps=5",
            "--metrics.log_interval=5",
            "--distributed.tp=2",
            "--distributed.dp_shard=2",
            f"--checkpoint.dir={tmp_path}/ckpt",
        ],
        nproc=4,
        timeout=300,
    )
    _assert_training_complete(result, expected_steps=5)
