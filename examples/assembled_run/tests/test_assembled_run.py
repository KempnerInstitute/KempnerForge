"""The assembled run, end to end on one CPU process.

Each run trains ``configs/tiny_cpu.toml`` for a few steps on random tokens and records the
input ids of every batch the model reads and the loss of every step. A run is stopped with
``SIGUSR1``, the manual stop (``scancel --signal=USR1``): it saves an emergency checkpoint
and returns, and the next run in the same ``checkpoint.dir`` resumes from that checkpoint.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import os
import signal
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import kempnerforge.training.entry as entry
from kempnerforge.checkpoint.manager import CheckpointManager
from kempnerforge.config.loader import load_config
from kempnerforge.training.hooks import HookRunner, StepContext, TrainingHook
from kempnerforge.training.loop import StepFn, StepResult, TrainingSession, text_step

EXAMPLE_ROOT = Path(__file__).resolve().parents[1]
CONFIG = EXAMPLE_ROOT / "configs" / "tiny_cpu.toml"
VOCAB_SIZE = 256
MAX_STEPS = 6
STOP_AT = 3
SHUTDOWN_SIGNALS = (signal.SIGTERM, signal.SIGUSR1)


@dataclass
class Run:
    """The ``(step, tokens_seen)`` a run ended at, its step losses and its batches' input ids."""

    end: tuple[int, int]
    losses: list[float]
    batches: list[torch.Tensor]


class StepRecorder(TrainingHook):
    """Records the loss of each step, sends this process ``SIGUSR1`` after step ``stop_at``,
    and raises after step ``fail_at``."""

    def __init__(self, stop_at: int | None, fail_at: int | None = None) -> None:
        self.stop_at = stop_at
        self.fail_at = fail_at
        self.losses: list[float] = []

    def on_step_end(self, ctx: StepContext) -> None:
        self.losses.append(ctx.loss)
        if ctx.step == self.fail_at:
            raise RuntimeError(f"the hook failed after step {ctx.step}")
        if ctx.step == self.stop_at:
            os.kill(os.getpid(), signal.SIGUSR1)


def _handlers() -> dict[signal.Signals, Any]:
    """The handler of each signal the shutdown handler takes."""
    return {sig: signal.getsignal(sig) for sig in SHUTDOWN_SIGNALS}


def _write_tokens(directory: Path, seed: int = 0) -> Path:
    """One shard of random tokens below the tiny model's vocabulary size, in ``directory``."""
    directory.mkdir(parents=True)
    ids = np.random.default_rng(seed).integers(0, VOCAB_SIZE, size=8192, dtype=np.uint16)
    np.save(directory / "shard_0.npy", ids)
    return directory


@pytest.fixture
def example() -> Any:
    """The example's ``train.py``, under a module name no other example's tests use."""
    spec = importlib.util.spec_from_file_location(
        "_assembled_run_example_train", EXAMPLE_ROOT / "train.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tokens(tmp_path: Path) -> Path:
    """A directory with one shard of random tokens."""
    return _write_tokens(tmp_path / "tokens")


@pytest.fixture(autouse=True)
def _restore_signal_handlers() -> Iterator[None]:
    """Put back the handlers that a run which raised before its teardown leaves installed."""
    saved = _handlers()
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)


def _train(
    example: Any,
    monkeypatch: pytest.MonkeyPatch,
    tokens: Path | None,
    run_dir: Path,
    stop_at: int | None = None,
    *,
    config: Path = CONFIG,
    args: Sequence[str] = (),
    step_fn: StepFn | None = None,
    fail_at: int | None = None,
) -> Run:
    """Train ``config`` with checkpoints in ``run_dir``, signaled after step ``stop_at``.

    ``tokens`` is the token directory to train on, or None for a config that names its own
    data. ``args`` are further overrides, ``step_fn`` replaces the step body
    ``select_step_fn`` picks, and the run's hook raises after step ``fail_at``. The forced
    exit is off (``train.shutdown_timeout_sec = 0``), so a run that fails after its signal
    cannot end the test process.
    """
    batches: list[torch.Tensor] = []

    def build_model(*args: Any, **kwargs: Any) -> Any:
        model, pipeline = entry.build_model(*args, **kwargs)
        model.register_forward_pre_hook(lambda _module, inputs: batches.append(inputs[0].clone()))
        return model, pipeline

    monkeypatch.setattr(example, "build_model", build_model)
    if step_fn is not None:
        monkeypatch.setattr(example, "select_step_fn", lambda _config: step_fn)
    overrides = [
        f"--checkpoint.dir={run_dir}",
        f"--train.max_steps={MAX_STEPS}",
        "--train.shutdown_timeout_sec=0",
        *args,
    ]
    if tokens is not None:
        overrides.append(f"--data.dataset_path={tokens}")
    recorder = StepRecorder(stop_at, fail_at)
    end = example.train(load_config(config, cli_args=overrides), hooks=HookRunner([recorder]))
    return Run(end=end, losses=recorder.losses, batches=batches)


def _same(batches: list[torch.Tensor], expected: list[torch.Tensor]) -> bool:
    """Whether the two runs read the same batches, in the same order."""
    if len(batches) != len(expected):
        return False
    return all(torch.equal(a, b) for a, b in zip(batches, expected, strict=True))


def test_a_resumed_run_continues_the_data_and_the_losses_of_an_uninterrupted_run(
    example: Any, monkeypatch: pytest.MonkeyPatch, tokens: Path, tmp_path: Path
) -> None:
    full = _train(example, monkeypatch, tokens, tmp_path / "full")
    stopped = _train(example, monkeypatch, tokens, tmp_path / "split", stop_at=STOP_AT)
    resumed = _train(example, monkeypatch, tokens, tmp_path / "split")

    assert full.end[0] == MAX_STEPS and len(full.batches) == MAX_STEPS
    assert stopped.end[0] == STOP_AT
    assert _same(stopped.batches, full.batches[:STOP_AT])
    assert _same(resumed.batches, full.batches[STOP_AT:]), (
        f"the resumed run did not read the batches the uninterrupted run read after step {STOP_AT}"
    )
    assert stopped.losses + resumed.losses == full.losses
    assert resumed.end == full.end


def test_without_the_loader_state_a_resume_silently_trains_on_the_first_batches_again(
    example: Any, monkeypatch: pytest.MonkeyPatch, tokens: Path, tmp_path: Path
) -> None:
    """The failure of leaving ``apply_dataloader_state`` out: the run still resumes at the
    saved step and finishes, but its loader starts over at the first batch."""
    full = _train(example, monkeypatch, tokens, tmp_path / "full")
    _train(example, monkeypatch, tokens, tmp_path / "split", stop_at=STOP_AT)
    monkeypatch.setattr(CheckpointManager, "apply_dataloader_state", lambda self, loader: None)
    resumed = _train(example, monkeypatch, tokens, tmp_path / "split")

    assert resumed.end[0] == MAX_STEPS
    assert len(resumed.batches) == MAX_STEPS - STOP_AT
    assert _same(resumed.batches, full.batches[: MAX_STEPS - STOP_AT])
    assert resumed.losses != full.losses[STOP_AT:]


def _mixture_config(tmp_path: Path) -> Path:
    """The tiny config on a mixture of two token shards that a phase reweights at step 2.

    Only a reweighting shows a resume that starts in the wrong phase: after a phase that
    changes only ``lr_scale``, the restored optimizer already holds the scaled rate, and the
    loop applies the missed phase at the next step boundary.
    """
    text = CONFIG.read_text()
    placeholder = 'dataset_path = "/path/to/tokens"\n'
    assert text.count(placeholder) == 1
    sources = [
        f'[[data.datasets]]\npath = "{_write_tokens(tmp_path / name, seed)}"\nname = "{name}"\n'
        for name, seed in (("a", 1), ("b", 2))
    ]
    phase = (
        "[[data.phases]]\nstart_step = 2\ndataset_weights = { a = 0.9, b = 0.1 }\nlr_scale = 0.5\n"
    )
    path = tmp_path / "mixture.toml"
    path.write_text(text.replace(placeholder, "") + "\n" + "\n".join([*sources, phase]))
    return path


def test_a_resumed_run_on_a_mixture_continues_in_the_phase_it_stopped_in(
    example: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``build_phase_state`` takes the restored step, so a run stopped after the phase at
    step 2 resumes with its weights; given step 0, the resumed run would draw other batches."""
    config = _mixture_config(tmp_path)
    full = _train(example, monkeypatch, None, tmp_path / "full", config=config)
    stopped = _train(example, monkeypatch, None, tmp_path / "split", STOP_AT, config=config)
    resumed = _train(example, monkeypatch, None, tmp_path / "split", config=config)

    assert stopped.end[0] == STOP_AT
    assert _same(stopped.batches + resumed.batches, full.batches)
    assert stopped.losses + resumed.losses == full.losses


def _nan_from(first: int, signal_at: int | None = None) -> StepFn:
    """``text_step`` reporting a NaN loss from step ``first`` on, which skips the update, and
    sending ``SIGUSR1`` in step ``signal_at``. A skipped step reaches no training hook."""

    def step_fn(session: TrainingSession, step: int) -> StepResult:
        result = text_step(session, step)
        if step == signal_at:
            os.kill(os.getpid(), signal.SIGUSR1)
        return dataclasses.replace(result, loss=math.nan) if step >= first else result

    return step_fn


def test_a_resumed_run_stops_on_a_nan_streak_where_an_uninterrupted_run_stops(
    example: Any, monkeypatch: pytest.MonkeyPatch, tokens: Path, tmp_path: Path
) -> None:
    """Every step after the first reports NaN, and three in a row stop the run at step 3. A
    run signaled two NaN steps into the streak saves that count, so its resume stops after
    one more step, at step 3 too, rather than counting three more."""
    args = ["--train.nan_max_consecutive=3"]
    full = _train(example, monkeypatch, tokens, tmp_path / "full", args=args, step_fn=_nan_from(1))
    split = tmp_path / "split"
    stopped = _train(example, monkeypatch, tokens, split, args=args, step_fn=_nan_from(1, 2))
    resumed = _train(example, monkeypatch, tokens, split, args=args, step_fn=_nan_from(0))

    assert full.end[0] == stopped.end[0] == 3
    assert len(resumed.batches) == 1
    assert resumed.end == full.end


def _reporting_documents(per_step: int) -> StepFn:
    """``text_step`` reporting ``per_step`` documents, as a step body of your own may."""

    def step_fn(session: TrainingSession, step: int) -> StepResult:
        return dataclasses.replace(text_step(session, step), documents=per_step)

    return step_fn


def test_a_resumed_run_continues_the_documents_count_its_step_body_reports(
    example: Any, monkeypatch: pytest.MonkeyPatch, tokens: Path, tmp_path: Path
) -> None:
    """The session takes the count the checkpoint saved, as ``run_training`` hands it; without
    it the resumed run would count from zero."""
    run_dir = tmp_path / "run"
    step_fn = _reporting_documents(4)
    _train(example, monkeypatch, tokens, run_dir, stop_at=STOP_AT, step_fn=step_fn)
    _train(example, monkeypatch, tokens, run_dir, step_fn=step_fn)

    state = torch.load(run_dir / "latest" / "train_state.pt", weights_only=False)
    assert (state["step"], state["documents_seen"]) == (MAX_STEPS, 4 * MAX_STEPS)


def test_a_signal_stops_the_run_at_an_emergency_checkpoint_and_tears_it_down(
    example: Any, monkeypatch: pytest.MonkeyPatch, tokens: Path, tmp_path: Path
) -> None:
    handlers = _handlers()
    run_dir = tmp_path / "run"
    stopped = _train(example, monkeypatch, tokens, run_dir, stop_at=STOP_AT)

    assert stopped.end[0] == STOP_AT
    assert (run_dir / "latest").resolve() == (run_dir / f"step_{STOP_AT}").resolve()
    assert json.loads((run_dir / ".owner").read_text())["released"] is True
    assert _handlers() == handlers, "the shutdown handler was not retired"


def test_a_run_that_raises_keeps_its_claim_and_its_shutdown_handler(
    example: Any, monkeypatch: pytest.MonkeyPatch, tokens: Path, tmp_path: Path
) -> None:
    """The teardown after the loop runs on the success path only: a run that raised leaves
    ``checkpoint.dir`` claimed and the shutdown handler installed."""
    handlers = _handlers()
    run_dir = tmp_path / "run"
    with pytest.raises(RuntimeError, match="the hook failed after step 2"):
        _train(example, monkeypatch, tokens, run_dir, fail_at=2)

    assert json.loads((run_dir / ".owner").read_text()).get("released") is not True
    assert all(signal.getsignal(sig) != handler for sig, handler in handlers.items())


def test_a_vlm_config_is_refused_before_anything_is_built(
    example: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "vlm.toml"
    config_path.write_text(
        '[train]\nseq_len = 64\n\n[vision_encoder]\ntype = "random"\n\n'
        '[vlm]\narch = "joint_decoder"\n'
    )
    monkeypatch.setattr(example, "start_runtime", lambda _config: pytest.fail("the run started"))
    with pytest.raises(ValueError, match="assembles a text-model run"):
        example.train(load_config(config_path, cli_args=[]))


def test_the_entry_point_loads_the_config_with_its_overrides(
    example: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(example, "train", seen.append)
    monkeypatch.setattr(sys, "argv", ["train.py", str(CONFIG), "--train.max_steps=3"])
    example.main()
    (config,) = seen
    assert config.train.max_steps == 3
    assert config.model.vocab_size == VOCAB_SIZE
