"""The example's SLURM scripts, run with stub ``srun``, ``sbatch`` and ``squeue``."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1]
REPO = EXAMPLE.parents[1]
TRAIN_STAGE = EXAMPLE / "scripts" / "train_stage.sh"
SUBMIT_EVAL = EXAMPLE / "scripts" / "submit_eval.sh"
EVAL_SBATCH = EXAMPLE / "configs" / "evaluate_checkpoint.sbatch"

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs bash")


def sbatch_directives(path: Path) -> list[str]:
    """Return the ``#SBATCH`` lines sbatch reads: those before the first command."""
    directives = []
    for line in path.read_text().splitlines()[1:]:
        if line.startswith("#SBATCH"):
            directives.append(line.strip())
        elif line.strip() and not line.startswith("#"):
            break
    return directives


def stub_bin(tmp_path: Path, **bodies: str) -> Path:
    """A directory of executable stubs, one per keyword, each recording its arguments."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    defaults = {
        "srun": (
            f'#!/bin/sh\nprintf "%s\\0" "$@" > "{tmp_path}/srun.argv"\n'
            f'env > "{tmp_path}/srun.env"\n'
        ),
        "sbatch": f'#!/bin/sh\nprintf "%s\\0" "$@" > "{tmp_path}/sbatch.argv"\necho 42\n',
        "squeue": "#!/bin/sh\nexit 0\n",
        "scancel": f'#!/bin/sh\nprintf "%s\\0" "$@" > "{tmp_path}/scancel.argv"\n',
        "scontrol": "#!/bin/sh\necho node1\n",
        "ip": "#!/bin/sh\nexit 0\n",
        "ss": "#!/bin/sh\nexit 0\n",
    }
    for tool, body in {**defaults, **bodies}.items():
        (bin_dir / tool).write_text(body)
        (bin_dir / tool).chmod(0o755)
    return bin_dir


def run(
    script: Path, args: list[str], tmp_path: Path, **env: str
) -> subprocess.CompletedProcess[str]:
    """Run ``script`` from the repository root with the stubs first on ``PATH``."""
    bin_dir = tmp_path / "bin"
    if not bin_dir.exists():
        stub_bin(tmp_path)
    environ = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("EVAL_") and key not in ("OMP_NUM_THREADS", "CONFIG", "MIXTURE")
    }
    environ.update(
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        SLURM_JOB_ID="10",
        SLURM_NNODES="1",
        SLURM_JOB_NODELIST="node1",
        SLURM_JOB_NAME="iu-stage2",
        USER="someone",
        **env,
    )
    return subprocess.run(
        ["bash", str(script), *args],
        cwd=REPO,
        env=environ,
        capture_output=True,
        text=True,
        timeout=60,
    )


def argv(path: Path) -> list[str]:
    """The arguments a stub recorded."""
    return path.read_text().split("\0")[:-1]


def save(directory: Path, step: int) -> Path:
    """A step directory with DCP metadata and a ``metadata.json``, pointed at by ``latest``."""
    step_dir = directory / f"step_{step}"
    step_dir.mkdir(parents=True)
    (step_dir / ".metadata").write_bytes(b"")
    (step_dir / "metadata.json").write_text(json.dumps({"step": step, "tokens_seen": 0}))
    latest = directory / "latest"
    if latest.is_symlink():
        latest.unlink()
    latest.symlink_to(step_dir.name)
    return step_dir


@pytest.mark.parametrize("path", [TRAIN_STAGE, SUBMIT_EVAL], ids=lambda p: p.name)
def test_the_scripts_parse(path: Path) -> None:
    """``bash -n`` accepts each script."""
    subprocess.run(["bash", "-n", str(path)], check=True)


def test_train_stage_signals_the_ranks_and_exports_their_lead() -> None:
    """A SIGTERM 300 s before the limit reaches the srun ranks, which get that lead."""
    directives = sbatch_directives(TRAIN_STAGE)
    assert "#SBATCH --signal=SIGTERM@300" in directives
    assert not any("--signal=B:" in line for line in directives)
    lines = TRAIN_STAGE.read_text().splitlines()
    assert 'export KEMPNERFORGE_SHUTDOWN_LEAD_SEC="${KEMPNERFORGE_SHUTDOWN_LEAD_SEC:-300}"' in lines


@pytest.mark.parametrize("path", [TRAIN_STAGE, EVAL_SBATCH], ids=lambda p: p.name)
def test_the_job_scripts_default_openmp_to_one_thread(path: Path) -> None:
    """Each rank's OpenMP pool is one thread unless the submitter set another size."""
    assert 'export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"' in path.read_text().splitlines()


def test_train_stage_keeps_slurm_cpu_binding_and_the_malloc_thresholds() -> None:
    """No ``--cpu-bind`` override, and glibc returns the loader workers' large frees."""
    text = TRAIN_STAGE.read_text()
    assert "--cpu-bind" not in text
    assert "srun --kill-on-bad-exit=1" in text
    lines = text.splitlines()
    assert "export MALLOC_MMAP_THRESHOLD_=1048576" in lines
    assert "export MALLOC_TRIM_THRESHOLD_=4194304" in lines


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_train_stage_launches_the_stage_preset_with_its_overrides(
    tmp_path: Path, stage: str
) -> None:
    """The preset, mixture, directories and each override reach ``train.py`` whole."""
    load = tmp_path / "load"
    load.mkdir()
    (load / ".metadata").write_bytes(b"")
    run_dir = tmp_path / "run dir"
    overrides = ["--train.max_steps=7", "--metrics.tensorboard_dir=/some dir"]
    result = run(TRAIN_STAGE, [stage, str(run_dir), str(load), *overrides], tmp_path)
    assert result.returncode == 0, result.stderr
    args = argv(tmp_path / "srun.argv")
    preset = "stage1" if stage == "stage1" else "tile3x3_stage2"
    mixture = "stage1_datacomp" if stage == "stage1" else "stage2_testbed_finevision_pixmo_text"
    assert args[:5] == [
        "--kill-on-bad-exit=1",
        "uv",
        "run",
        "python",
        "examples/image_understanding/train.py",
    ]
    assert args[5] == (
        f"examples/image_understanding/configs/qwen3_0.6b_siglip2_p16_512_{preset}.toml"
    )
    assert args[6] == f"--mixture=examples/image_understanding/mixtures/{mixture}.toml"
    assert args[7:9] == [f"--checkpoint.dir={run_dir}", f"--checkpoint.load_path={load}"]
    assert args[9:] == overrides
    lines = (tmp_path / "srun.env").read_text().splitlines()
    env = dict(line.split("=", 1) for line in lines if "=" in line)
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["MALLOC_MMAP_THRESHOLD_"] == "1048576"


def test_train_stage_passes_the_eval_hook_when_asked(tmp_path: Path) -> None:
    """``EVAL_TASKS`` and ``EVAL_OUTPUT`` add the three ``--eval-*`` flags with submit_eval.sh."""
    load = tmp_path / "load"
    load.mkdir()
    (load / ".metadata").write_bytes(b"")
    result = run(
        TRAIN_STAGE,
        ["stage2", str(tmp_path / "run"), str(load)],
        tmp_path,
        EVAL_TASKS="/tasks.toml",
        EVAL_OUTPUT="/evals",
    )
    assert result.returncode == 0, result.stderr
    args = argv(tmp_path / "srun.argv")
    assert args[9:15] == [
        "--eval-tasks",
        "/tasks.toml",
        "--eval-output",
        "/evals",
        "--eval-command",
        "bash examples/image_understanding/scripts/submit_eval.sh "
        "{step} {config} {checkpoint} {tasks} {output} {overrides}",
    ]


@pytest.mark.parametrize(
    ("saved", "overrides", "trains"),
    [
        (50000, [], False),
        (49000, [], True),
        (49000, ["--train.max_steps=49000"], False),
        (49000, ["--train.max_steps=49_000"], False),
    ],
    ids=["at-max", "below-max", "at-overridden-max", "at-underscored-override"],
)
def test_train_stage_exits_without_training_at_max_steps(
    tmp_path: Path, saved: int, overrides: list[str], trains: bool
) -> None:
    """A chained job that finds the stage at ``max_steps`` exits 0 before srun."""
    run_dir = tmp_path / "run"
    save(run_dir, saved)
    result = run(
        TRAIN_STAGE, ["stage1", str(run_dir), str(tmp_path / "missing"), *overrides], tmp_path
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "srun.argv").exists() is trains


@pytest.mark.parametrize(("saved", "trains"), [(90000, False), (89000, True)])
def test_train_stage_reads_an_underscored_max_steps(
    tmp_path: Path, saved: int, trains: bool
) -> None:
    """``max_steps = 90_000``, a TOML integer the loader reads as 90000, is 90000 here too."""
    config = tmp_path / "stage.toml"
    config.write_text("[train]\nmax_steps = 90_000\n")
    run_dir = tmp_path / "run"
    save(run_dir, saved)
    result = run(
        TRAIN_STAGE,
        ["stage2", str(run_dir), str(tmp_path / "missing")],
        tmp_path,
        CONFIG=str(config),
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "srun.argv").exists() is trains


def test_train_stage_resumes_without_a_load_path(tmp_path: Path) -> None:
    """A checkpoint to resume is enough when the load path is gone."""
    run_dir = tmp_path / "run"
    save(run_dir, 1000)
    result = run(TRAIN_STAGE, ["stage2", str(run_dir), str(tmp_path / "missing")], tmp_path)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "srun.argv").exists()


QUEUE = [
    "13 afterany:12(unfulfilled)",
    "11 afterany:10(unfulfilled)",
    "12 afterok:11(unfulfilled)",
    "21 afterany:20(unfulfilled)",
    "22 afterany:21(unfulfilled)",
    "30 (null)",
    "14 afterany:9(unfulfilled),afterany:13(unfulfilled)",
    "40_[1-2] afterany:12(unfulfilled)",
    "41 afterany:40_*(unfulfilled)",
    "50_[1-3] afterany:20(unfulfilled)",
]


@pytest.mark.parametrize("load", ["missing", "not-dcp"])
def test_train_stage_refuses_and_cancels_its_chain_with_nothing_to_start_from(
    tmp_path: Path, load: str
) -> None:
    """No checkpoint to resume or DCP checkpoint to load: no srun, and only the
    user's pending jobs chained after this one are cancelled."""
    lines = "".join(f"echo '{line}'\n" for line in QUEUE)
    squeue = f'#!/bin/sh\nprintf "%s\\0" "$@" > "{tmp_path}/squeue.argv"\n{lines}'
    stub_bin(tmp_path, squeue=squeue)
    load_path = tmp_path / load
    if load == "not-dcp":
        load_path.mkdir()
        (load_path / "metadata.json").write_text("{}")
    result = run(TRAIN_STAGE, ["stage2", str(tmp_path / "run"), str(load_path)], tmp_path)
    assert result.returncode == 1
    assert not (tmp_path / "srun.argv").exists()
    query = argv(tmp_path / "squeue.argv")
    assert query[query.index("-u") + 1] == "someone"
    assert query[query.index("-t") + 1] == "PENDING"
    assert query[query.index("-o") + 1] == "%i %E"
    assert "-n" not in query
    assert sorted(argv(tmp_path / "scancel.argv")) == ["11", "12", "13", "14", "40", "41"]


def test_train_stage_refuses_without_cancelling_when_nothing_is_chained(tmp_path: Path) -> None:
    """Pending jobs of other chains, or none at all, leave scancel uncalled."""
    squeue = "#!/bin/sh\necho '21 afterany:20(unfulfilled)'\necho '30 (null)'\n"
    stub_bin(tmp_path, squeue=squeue)
    result = run(
        TRAIN_STAGE, ["stage2", str(tmp_path / "run"), str(tmp_path / "missing")], tmp_path
    )
    assert result.returncode == 1
    assert not (tmp_path / "scancel.argv").exists()


def test_train_stage_refuses_an_unknown_stage(tmp_path: Path) -> None:
    """Only stage1 and stage2 have presets."""
    result = run(TRAIN_STAGE, ["stage3", str(tmp_path), str(tmp_path)], tmp_path)
    assert result.returncode == 2
    assert not (tmp_path / "srun.argv").exists()


def test_submit_eval_passes_over_steps_off_the_cadence(tmp_path: Path) -> None:
    """A step that is not a multiple of ``EVAL_EVERY`` exits 0 without a job or a snapshot."""
    step_dir = save(tmp_path / "run", 1000)
    result = run(
        SUBMIT_EVAL,
        ["1000", "/c.toml", str(step_dir), "/t.toml", "/out/step_1000"],
        tmp_path,
        EVAL_EVERY="5000",
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "sbatch.argv").exists()
    assert not (tmp_path / "run-eval-snapshots").exists()


def test_submit_eval_submits_on_a_hard_linked_snapshot(tmp_path: Path) -> None:
    """The job reads a snapshot that shares the step's files, and gets every override."""
    step_dir = save(tmp_path / "run", 5000)
    overrides = ["--mixture=/m.toml", "--train.seq_len=8"]
    args = ["5000", "/c.toml", str(step_dir), "/t.toml", "/out/step_5000", *overrides]
    result = run(SUBMIT_EVAL, args, tmp_path)
    assert result.returncode == 0, result.stderr
    snapshot = tmp_path / "run-eval-snapshots" / "step_5000"
    assert (snapshot / "metadata.json").samefile(step_dir / "metadata.json")
    assert (snapshot / ".metadata").samefile(step_dir / ".metadata")
    assert argv(tmp_path / "sbatch.argv") == [
        "--parsable",
        "--job-name=eval-step_5000",
        "examples/image_understanding/configs/evaluate_checkpoint.sbatch",
        "/c.toml",
        str(snapshot),
        "/t.toml",
        "/out/step_5000",
        *overrides,
    ]


def test_submit_eval_replaces_the_snapshot_of_a_step_saved_again(tmp_path: Path) -> None:
    """A snapshot of an earlier save of the step is replaced; one of this save is kept."""
    step_dir = save(tmp_path / "run", 5000)
    snapshots = tmp_path / "snaps"
    stale = snapshots / "step_5000"
    stale.mkdir(parents=True)
    (stale / "metadata.json").write_text("{}")
    (stale / "old").write_text("")
    args = ["5000", "/c.toml", str(step_dir), "/t.toml", "/out"]
    result = run(SUBMIT_EVAL, args, tmp_path, EVAL_SNAPSHOT_DIR=str(snapshots))
    assert result.returncode == 0, result.stderr
    assert (stale / "metadata.json").samefile(step_dir / "metadata.json")
    assert not (stale / "old").exists()
    (stale / "kept").write_text("")
    result = run(SUBMIT_EVAL, args, tmp_path, EVAL_SNAPSHOT_DIR=str(snapshots))
    assert result.returncode == 0, result.stderr
    assert (stale / "kept").exists()


def test_submit_eval_fails_when_the_snapshot_cannot_be_made(tmp_path: Path) -> None:
    """A missing step directory is a failed launch, which the hook retries, and no job."""
    args = ["5000", "/c.toml", str(tmp_path / "run" / "step_5000"), "/t.toml", "/out"]
    result = run(SUBMIT_EVAL, args, tmp_path)
    assert result.returncode != 0
    assert not (tmp_path / "sbatch.argv").exists()
