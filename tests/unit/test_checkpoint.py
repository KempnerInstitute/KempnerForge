"""Unit tests for KempnerForge checkpointing (non-distributed)."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import random
import re
import stat
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed.checkpoint as dcp

from kempnerforge.checkpoint.async_save import AsyncCheckpointer
from kempnerforge.checkpoint.state import (
    build_train_state,
    get_rng_state,
    restore_train_state,
    set_rng_state,
)
from kempnerforge.config.registry import registry
from kempnerforge.config.schema import (
    AsyncCheckpointMode,
    CheckpointConfig,
    DynamicCheckpointWindow,
    ModelConfig,
    MoEConfig,
    OptimizerConfig,
)
from kempnerforge.model.transformer import Transformer
from kempnerforge.training.optimizer import Muon, _should_decay, build_optimizer
from tests.gloo_ranks import gloo_group, spawn


class TestRNGState:
    def test_round_trip(self):
        """RNG state save/restore should produce identical sequences."""
        torch.manual_seed(42)
        random.seed(42)
        np.random.seed(42)

        state = get_rng_state()

        a_torch = torch.randn(5)
        a_python = random.random()
        a_numpy = np.random.randn(5)

        set_rng_state(state)

        b_torch = torch.randn(5)
        b_python = random.random()
        b_numpy = np.random.randn(5)

        assert torch.equal(a_torch, b_torch)
        assert a_python == b_python
        np.testing.assert_array_equal(a_numpy, b_numpy)

    def test_contains_expected_keys(self):
        state = get_rng_state()
        assert "python" in state
        assert "numpy" in state
        assert "torch_cpu" in state


class TestBuildTrainState:
    def test_basic_fields(self):
        state = build_train_state(step=100, tokens_seen=50000)
        assert state["step"] == 100
        assert state["tokens_seen"] == 50000
        assert "rng" in state

    def test_with_scheduler(self):
        opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10)
        for _ in range(5):
            opt.step()
            sched.step()

        state = build_train_state(step=5, tokens_seen=0, scheduler=sched)
        assert "scheduler" in state
        assert state["scheduler"]["_step_count"] == 6

    def test_with_extra(self):
        state = build_train_state(step=0, tokens_seen=0, extra={"best_loss": 2.5})
        assert state["best_loss"] == 2.5

    def test_without_optional_fields(self):
        state = build_train_state(step=0, tokens_seen=0)
        assert "scheduler" not in state
        assert "dataloader" not in state


class TestRestoreTrainState:
    def test_restores_step_and_tokens(self):
        state = {"step": 42, "tokens_seen": 99999}
        step, tokens, extra = restore_train_state(state)
        assert step == 42
        assert tokens == 99999
        assert extra == {}

    def test_restores_scheduler(self):
        opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
        for _ in range(15):
            opt.step()
            sched.step()
        saved_state = sched.state_dict()

        state = {"step": 15, "tokens_seen": 0, "scheduler": saved_state}

        opt2 = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
        sched2 = torch.optim.lr_scheduler.StepLR(opt2, step_size=10, gamma=0.5)
        restore_train_state(state, scheduler=sched2)

        assert sched2.state_dict()["last_epoch"] == saved_state["last_epoch"]
        assert sched2.state_dict()["_last_lr"] == saved_state["_last_lr"]

    def test_restores_rng(self):
        torch.manual_seed(0)
        state = build_train_state(step=0, tokens_seen=0)

        _ = torch.randn(100)

        restore_train_state(state)
        a = torch.randn(5)

        restore_train_state(state)
        b = torch.randn(5)

        assert torch.equal(a, b)

    def test_defaults_for_missing_keys(self):
        step, tokens, extra = restore_train_state({})
        assert step == 0
        assert tokens == 0
        assert extra == {}

    def test_extra_keys_roundtrip(self):
        state = build_train_state(step=5, tokens_seen=100, extra={"wandb_run_id": "abc123"})
        assert state["wandb_run_id"] == "abc123"
        step, tokens, extra = restore_train_state(state)
        assert step == 5
        assert tokens == 100
        assert extra["wandb_run_id"] == "abc123"


class TestCheckpointRetention:
    def test_cleanup_old_checkpoints(self, tmp_path):
        """Retention policy should keep only the last N checkpoints."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        config = CheckpointConfig(dir=str(tmp_path), keep_last_n=2)
        model = torch.nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        mgr = CheckpointManager(config, model, opt)

        for i in [10, 20, 30, 40]:
            (tmp_path / f"step_{i}").mkdir()

        mgr._cleanup()

        remaining = sorted(d.name for d in tmp_path.iterdir() if d.is_dir())
        assert remaining == ["step_30", "step_40"]

    def test_cleanup_preserves_when_under_limit(self, tmp_path):
        from kempnerforge.checkpoint.manager import CheckpointManager

        config = CheckpointConfig(dir=str(tmp_path), keep_last_n=5)
        model = torch.nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        mgr = CheckpointManager(config, model, opt)

        for i in [10, 20]:
            (tmp_path / f"step_{i}").mkdir()

        mgr._cleanup()

        remaining = sorted(d.name for d in tmp_path.iterdir() if d.is_dir())
        assert remaining == ["step_10", "step_20"]

    def test_cleanup_protects_dynamic_milestones(self, tmp_path):
        """With a dyn_ckpt_window configured, the strategy's milestone steps
        survive keep_last_n; retention applies only to the later interval
        checkpoints."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        config = CheckpointConfig(
            dir=str(tmp_path),
            interval=1000,
            keep_last_n=2,
            dyn_ckpt_window=DynamicCheckpointWindow(start=0, stop=512),
        )
        model = torch.nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        mgr = CheckpointManager(config, model, opt)

        milestones = [0, 1, 2, 4, 256, 512]
        intervals = [1000, 2000, 3000]
        for i in milestones + intervals:
            (tmp_path / f"step_{i}").mkdir()

        mgr._cleanup()

        remaining = sorted(int(d.name.split("_")[1]) for d in tmp_path.iterdir() if d.is_dir())
        assert remaining == [0, 1, 2, 4, 256, 512, 2000, 3000]

    def test_cleanup_retries_a_checkpoint_it_could_not_remove(self, tmp_path, monkeypatch):
        """A removal that keeps failing is logged, and the next cleanup retries it.

        It is tried five times with 0.75 s of waits, each try under the sidecar lock and no
        wait under it.
        """
        import errno

        from kempnerforge.checkpoint import manager as mgr_mod
        from kempnerforge.checkpoint.manager import CheckpointManager

        model = torch.nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        mgr = CheckpointManager(CheckpointConfig(dir=str(tmp_path), keep_last_n=2), model, opt)
        lock = _HeldLock()
        mgr._sidecar_lock = lock
        for i in [10, 20, 30]:
            (tmp_path / f"step_{i}").mkdir()
        attempts: list[tuple[str, bool]] = []

        def busy(path, *args, **kwargs):
            attempts.append((Path(path).name, lock.held))
            raise OSError(errno.ENOTEMPTY, "Directory not empty", str(path))

        slept: list[tuple[float, bool]] = []
        warnings: list[str] = []
        monkeypatch.setattr(mgr_mod.shutil, "rmtree", busy)
        monkeypatch.setattr(mgr_mod.time, "sleep", lambda s: slept.append((s, lock.held)))
        monkeypatch.setattr(mgr_mod.logger, "warning", warnings.append)
        mgr._cleanup()
        assert (tmp_path / "step_10").is_dir()
        assert attempts == [("step_10", True)] * 5
        assert slept == [(0.05, False), (0.1, False), (0.2, False), (0.4, False)]
        assert len(warnings) == 1 and "step_10" in warnings[0], warnings

        monkeypatch.undo()
        mgr._cleanup()
        assert sorted(d.name for d in tmp_path.iterdir() if d.is_dir()) == ["step_20", "step_30"]

    @pytest.mark.parametrize(
        ("failures", "attempts", "left"),
        [
            pytest.param(
                {"step_10": 9, "step_20": 9, "step_30": 9},
                ["step_10"] * 5 + ["step_20", "step_30"],
                ["step_10", "step_20", "step_30"],
                id="the_first_outlasts_the_waits",
            ),
            pytest.param(
                {"step_10": 1, "step_20": 9, "step_30": 9},
                ["step_10"] * 2 + ["step_20"] * 4 + ["step_30"],
                ["step_20", "step_30"],
                id="the_first_needs_one_retry",
            ),
        ],
    )
    def test_a_cleanup_waits_at_most_0_75_s_in_all(
        self, tmp_path, monkeypatch, failures, attempts, left
    ):
        """The removals of one cleanup share the 0.05, 0.1, 0.2 and 0.4 s waits.

        One that fails once they are spent is logged and left for the next cleanup.
        """
        import errno

        from kempnerforge.checkpoint import manager as mgr_mod
        from kempnerforge.checkpoint.manager import CheckpointManager

        model = torch.nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        mgr = CheckpointManager(CheckpointConfig(dir=str(tmp_path), keep_last_n=1), model, opt)
        for i in [10, 20, 30, 40]:
            (tmp_path / f"step_{i}").mkdir()
        rmtree = mgr_mod.shutil.rmtree
        remaining = dict(failures)
        tried: list[str] = []

        def flaky(path, *args, **kwargs):
            name = Path(path).name
            tried.append(name)
            if remaining.get(name, 0):
                remaining[name] -= 1
                raise OSError(errno.ENOTEMPTY, "Directory not empty", str(path))
            return rmtree(path, *args, **kwargs)

        slept: list[float] = []
        warnings: list[str] = []
        monkeypatch.setattr(mgr_mod.shutil, "rmtree", flaky)
        monkeypatch.setattr(mgr_mod.time, "sleep", slept.append)
        monkeypatch.setattr(mgr_mod.logger, "warning", warnings.append)
        mgr._cleanup()
        assert tried == attempts
        assert slept == [0.05, 0.1, 0.2, 0.4]
        assert len(warnings) == len(left)
        remaining_dirs = sorted(d.name for d in tmp_path.iterdir() if d.is_dir())
        assert remaining_dirs == [*left, "step_40"]

    def test_cleanup_retries_a_directory_nfs_briefly_keeps_non_empty(self, tmp_path, monkeypatch):
        """The errors NFS gives while it still holds a just-deleted file pass on a retry.

        Each attempt holds the sidecar lock and the waits do not.
        """
        import errno

        from kempnerforge.checkpoint import manager as mgr_mod
        from kempnerforge.checkpoint.manager import CheckpointManager

        model = torch.nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        mgr = CheckpointManager(CheckpointConfig(dir=str(tmp_path), keep_last_n=1), model, opt)
        lock = _HeldLock()
        mgr._sidecar_lock = lock
        for i in [10, 20]:
            (tmp_path / f"step_{i}").mkdir()
        rmtree = mgr_mod.shutil.rmtree
        transient = [errno.ENOTEMPTY, errno.EBUSY, errno.ENOENT]
        attempts: list[bool] = []

        def held(path, *args, **kwargs):
            attempts.append(lock.held)
            if transient:
                code = transient.pop(0)
                raise OSError(code, os.strerror(code), str(path))
            return rmtree(path, *args, **kwargs)

        slept: list[tuple[float, bool]] = []
        warnings: list[str] = []
        monkeypatch.setattr(mgr_mod.shutil, "rmtree", held)
        monkeypatch.setattr(mgr_mod.time, "sleep", lambda s: slept.append((s, lock.held)))
        monkeypatch.setattr(mgr_mod.logger, "warning", warnings.append)
        mgr._cleanup()

        assert sorted(d.name for d in tmp_path.iterdir() if d.is_dir()) == ["step_20"]
        assert attempts == [True] * 4
        assert slept == [(0.05, False), (0.1, False), (0.2, False)]
        assert warnings == []

    @pytest.mark.parametrize("case", ["permission", "already_gone"])
    def test_cleanup_tries_other_errors_once(self, tmp_path, monkeypatch, case):
        """A permission error, or a directory that is already gone, is logged after one try."""
        import errno

        from kempnerforge.checkpoint import manager as mgr_mod
        from kempnerforge.checkpoint.manager import CheckpointManager

        model = torch.nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        mgr = CheckpointManager(CheckpointConfig(dir=str(tmp_path), keep_last_n=1), model, opt)
        for i in [10, 20]:
            (tmp_path / f"step_{i}").mkdir()
        rmtree = mgr_mod.shutil.rmtree
        attempts: list[str] = []

        def failing(path, *args, **kwargs):
            attempts.append(Path(path).name)
            if case == "permission":
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            rmtree(path, *args, **kwargs)
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(path))

        slept: list[float] = []
        warnings: list[str] = []
        monkeypatch.setattr(mgr_mod.shutil, "rmtree", failing)
        monkeypatch.setattr(mgr_mod.time, "sleep", slept.append)
        monkeypatch.setattr(mgr_mod.logger, "warning", warnings.append)
        mgr._cleanup()

        assert attempts == ["step_10"]
        assert slept == []
        assert len(warnings) == 1 and "step_10" in warnings[0], warnings

    @pytest.mark.parametrize("stray", ["step_best_directory", "step_best_link", "step_3_old"])
    def test_an_entry_not_named_step_n_is_neither_counted_nor_removed(
        self, tmp_path, monkeypatch, pruned_dirs, stray
    ):
        """Five saves with ``keep_last_n=3`` prune step_1 and step_2, as with no stray entry.

        Nothing warns, and the entry is left as it was: ``step_best`` is not read as a step,
        and ``step_3_old``, a copy holding a file, does not take step_3's place (#426). Each
        pruned directory counts once: one that NFS kept is tried again at the next save.
        """
        from kempnerforge.checkpoint import manager as mgr_mod

        if stray == "step_best_directory":
            (tmp_path / "step_best").mkdir()
        elif stray == "step_best_link":
            (tmp_path / "step_2").mkdir()
            (tmp_path / "step_best").symlink_to("step_2")
        else:
            (tmp_path / "step_3_old").mkdir()
            (tmp_path / "step_3_old" / "keep.txt").write_text("backup")
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.config.keep_last_n = 3
        warnings: list[str] = []
        monkeypatch.setattr(mgr_mod.logger, "warning", lambda msg, *args: warnings.append(msg))
        for step in range(1, 6):
            mgr.save(step=step)

        assert warnings == []
        assert list(dict.fromkeys(pruned_dirs)) == [tmp_path / "step_1", tmp_path / "step_2"]
        assert pruned_dirs.still_present() == []
        assert os.readlink(tmp_path / "latest") == "step_5"
        if stray == "step_best_directory":
            assert (tmp_path / "step_best").is_dir()
        elif stray == "step_best_link":
            assert os.readlink(tmp_path / "step_best") == "step_2"
        else:
            assert (tmp_path / "step_3_old" / "keep.txt").read_text() == "backup"


_PINNED_WITHOUT_GPU_CHILD = """
import sys

import torch
import torch.distributed.checkpoint as dcp

from kempnerforge.checkpoint.async_save import AsyncCheckpointer
from kempnerforge.config.schema import AsyncCheckpointMode

state = {"weight": torch.arange(12.0).reshape(3, 4), "bias": torch.full((5,), 0.25)}
ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_pinned)
ckpt.save(state, checkpoint_id=sys.argv[1])
ckpt.wait()
loaded = {"weight": torch.zeros(3, 4), "bias": torch.zeros(5)}
dcp.load(loaded, checkpoint_id=sys.argv[1])
equal = all(torch.equal(loaded[name], state[name]) for name in state)
print(f"cuda={torch.cuda.is_available()} equal={equal}")
"""


def _interrupt_first_result(monkeypatch, future: Future) -> None:
    """Make the first ``future.result()`` raise ``KeyboardInterrupt``, as an interrupt that
    lands in a wait does; every later call returns or raises how the write ended."""
    result = future.result
    interrupts = [KeyboardInterrupt()]

    def interrupted(timeout: float | None = None) -> object:
        if interrupts:
            raise interrupts.pop()
        return result(timeout)

    monkeypatch.setattr(future, "result", interrupted)


class TestAsyncCheckpointer:
    def test_default_mode_is_disabled(self):
        ckpt = AsyncCheckpointer()
        assert ckpt.mode == AsyncCheckpointMode.disabled

    def test_is_pending_initially_false(self):
        ckpt = AsyncCheckpointer()
        assert not ckpt.is_pending

    def test_wait_with_no_pending_is_noop(self):
        ckpt = AsyncCheckpointer()
        ckpt.wait()

    def test_disabled_mode_calls_dcp_save(self, monkeypatch, tmp_path):
        from unittest.mock import MagicMock

        mock_save = MagicMock()
        monkeypatch.setattr("kempnerforge.checkpoint.async_save.dcp.save", mock_save)
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.disabled)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        mock_save.assert_called_once()
        assert not ckpt.is_pending

    def test_async_mode_calls_async_save(self, monkeypatch, tmp_path):
        from unittest.mock import MagicMock

        mock_future = MagicMock()
        mock_async = MagicMock(return_value=mock_future)
        monkeypatch.setattr("kempnerforge.checkpoint.async_save.dcp.async_save", mock_async)
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        mock_async.assert_called_once()
        assert ckpt.is_pending

    def test_wait_resolves_pending_future(self, monkeypatch, tmp_path):
        from unittest.mock import MagicMock

        mock_future = MagicMock()
        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.dcp.async_save", MagicMock(return_value=mock_future)
        )
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        assert ckpt.is_pending
        ckpt.wait()
        mock_future.result.assert_called_once()
        assert not ckpt.is_pending

    @pytest.mark.parametrize("found_by", ["wait", "save"])
    def test_a_failed_write_raises_once_and_the_next_save_dispatches(
        self, monkeypatch, tmp_path, found_by
    ):
        """The first ``wait()`` or ``save()`` after a failed write raises its error, and only
        that one: the checkpointer holds no save afterwards, and the next save is written."""
        from unittest.mock import MagicMock

        failed: Future[None] = Future()
        failed.set_exception(OSError(28, "No space left on device"))
        mock_async = MagicMock(side_effect=[failed, MagicMock()])
        monkeypatch.setattr("kempnerforge.checkpoint.async_save.dcp.async_save", mock_async)
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        with pytest.raises(OSError, match="No space left"):
            if found_by == "wait":
                ckpt.wait()
            else:
                ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_2"))
        assert not ckpt.is_pending
        ckpt.wait()
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_3"))
        assert ckpt.is_pending
        assert [call.kwargs["checkpoint_id"] for call in mock_async.call_args_list] == [
            str(tmp_path / "step_1"),
            str(tmp_path / "step_3"),
        ]

    def test_an_interrupted_wait_keeps_the_write_pending(self):
        """A wait interrupted before the write ends, as by ``KeyboardInterrupt``, keeps the
        save pending, so a write that is still running is not dropped."""
        from unittest.mock import MagicMock

        running = MagicMock()
        running.result.side_effect = KeyboardInterrupt
        running.done.return_value = False
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_)
        ckpt._pending_future = running
        with pytest.raises(KeyboardInterrupt):
            ckpt.wait()
        assert ckpt.is_pending

    def test_a_wait_interrupted_after_the_write_failed_keeps_its_error(self, monkeypatch):
        """An interrupt that lands in ``result()`` once the write has failed keeps the save
        pending, so the next ``wait()`` raises the write's error, once."""
        failed: Future[None] = Future()
        failed.set_exception(OSError(28, "No space left on device"))
        _interrupt_first_result(monkeypatch, failed)
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_)
        ckpt._pending_future = failed
        with pytest.raises(KeyboardInterrupt):
            ckpt.wait()
        assert ckpt.is_pending and not ckpt.is_flushing
        with pytest.raises(OSError, match="No space left"):
            ckpt.wait()
        assert not ckpt.is_pending
        ckpt.wait()

    def test_a_wait_interrupted_on_a_cancelled_write_keeps_the_save(self, monkeypatch):
        """An interrupt that lands in ``result()`` on a cancelled write keeps the save pending,
        so the next ``wait()`` raises the ``CancelledError``, once."""
        from concurrent.futures import CancelledError

        cancelled: Future[None] = Future()
        assert cancelled.cancel()
        _interrupt_first_result(monkeypatch, cancelled)
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_)
        ckpt._pending_future = cancelled
        with pytest.raises(KeyboardInterrupt):
            ckpt.wait()
        assert ckpt.is_pending and not ckpt.is_flushing
        with pytest.raises(CancelledError):
            ckpt.wait()
        assert not ckpt.is_pending
        ckpt.wait()

    def test_save_waits_for_previous(self, monkeypatch, tmp_path):
        from unittest.mock import MagicMock

        mock_future1 = MagicMock()
        mock_future2 = MagicMock()
        mock_async = MagicMock(side_effect=[mock_future1, mock_future2])
        monkeypatch.setattr("kempnerforge.checkpoint.async_save.dcp.async_save", mock_async)
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_2"))
        mock_future1.result.assert_called_once()

    def test_is_flushing_until_the_write_ends(self, monkeypatch, tmp_path):
        """The write's end clears ``is_flushing`` at once; the save stays pending until
        ``wait()`` drains it."""
        from concurrent.futures import Future
        from unittest.mock import MagicMock

        future: Future = Future()
        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.dcp.async_save", MagicMock(return_value=future)
        )
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_)
        assert not ckpt.is_flushing
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        assert ckpt.is_flushing and ckpt.is_pending
        future.set_result(None)
        assert not ckpt.is_flushing and ckpt.is_pending
        ckpt.wait()
        assert not ckpt.is_flushing and not ckpt.is_pending

    @staticmethod
    def _recording_stager(monkeypatch) -> list:
        """Replace DefaultStager in async_save with a fake that records its options."""
        made: list = []

        class _FakeStager:
            def __init__(self, options):
                self.options = options
                self.closed = 0
                made.append(self)

            def close(self):
                self.closed += 1

        monkeypatch.setattr("kempnerforge.checkpoint.async_save.DefaultStager", _FakeStager)
        return made

    def test_pinned_mode_reuses_one_pinned_stager_where_cuda_is_available(
        self, monkeypatch, tmp_path
    ):
        """With a CUDA device, the pinned mode hands DCP one stager, built to copy into
        pinned memory synchronously, and reuses it for every save."""
        from unittest.mock import MagicMock

        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.torch.cuda.is_available", lambda: True
        )
        monkeypatch.setattr("kempnerforge.checkpoint.async_save._reuses_stager", lambda: True)
        made = self._recording_stager(monkeypatch)
        mock_async = MagicMock(return_value=MagicMock())
        monkeypatch.setattr("kempnerforge.checkpoint.async_save.dcp.async_save", mock_async)
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_pinned)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_2"))
        assert len(made) == 1
        assert [call.kwargs["async_stager"] for call in mock_async.call_args_list] == made * 2
        options = made[0].options
        assert options.use_pinned_memory is True
        assert options.use_shared_memory is False
        assert options.use_async_staging is False
        assert options.use_non_blocking_copy is True

    def test_pinned_mode_builds_a_stager_per_save_before_torch_2_13(self, monkeypatch, tmp_path):
        """Torch 2.12's stager fails when used again, so each save gets a new one, and
        close() closes the last."""
        from unittest.mock import MagicMock

        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.torch.cuda.is_available", lambda: True
        )
        monkeypatch.setattr("kempnerforge.checkpoint.async_save._reuses_stager", lambda: False)
        made = self._recording_stager(monkeypatch)
        mock_async = MagicMock(return_value=MagicMock())
        monkeypatch.setattr("kempnerforge.checkpoint.async_save.dcp.async_save", mock_async)
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_pinned)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_2"))
        assert len(made) == 2
        assert [call.kwargs["async_stager"] for call in mock_async.call_args_list] == made
        ckpt.close()
        assert made[1].closed == 1

    def test_close_waits_then_releases_the_stager(self, monkeypatch, tmp_path):
        """close() waits for the pending save and closes the stager once; a later save
        builds a new one."""
        import gc
        from unittest.mock import MagicMock

        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.torch.cuda.is_available", lambda: True
        )
        monkeypatch.setattr("kempnerforge.checkpoint.async_save._reuses_stager", lambda: True)
        made = self._recording_stager(monkeypatch)
        future = MagicMock()
        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.dcp.async_save", MagicMock(return_value=future)
        )
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_pinned)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        ckpt.close()
        future.result.assert_called_once()
        assert [stager.closed for stager in made] == [1]
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_2"))
        assert len(made) == 2
        ckpt.close()
        del ckpt
        gc.collect()
        assert [stager.closed for stager in made] == [1, 1]

    def test_close_after_a_failed_save_still_releases_the_stager(self, monkeypatch, tmp_path):
        """A failed save's error reaches close(), which still releases the stager and
        drops the save, so the next save starts clean."""
        from unittest.mock import MagicMock

        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.torch.cuda.is_available", lambda: True
        )
        monkeypatch.setattr("kempnerforge.checkpoint.async_save._reuses_stager", lambda: True)
        made = self._recording_stager(monkeypatch)
        failed: Future[None] = Future()
        failed.set_exception(OSError("disk full"))
        mock_async = MagicMock(side_effect=[failed, MagicMock()])
        monkeypatch.setattr("kempnerforge.checkpoint.async_save.dcp.async_save", mock_async)
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_pinned)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        with pytest.raises(OSError, match="disk full"):
            ckpt.close()
        assert [stager.closed for stager in made] == [1]
        assert not ckpt.is_pending
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_2"))
        assert len(made) == 2

    @pytest.mark.parametrize(
        ("version", "reuses"),
        [("2.12.1", False), ("2.13.0a0", False), ("2.13.0", True), ("2.14.1+cu130", True)],
    )
    def test_the_stager_is_reused_from_torch_2_13(self, monkeypatch, version, reuses):
        """Torch 2.13 is the first release whose stager serves more than one save; a 2.13
        pre-release still gets a stager per save."""
        from torch.torch_version import TorchVersion

        from kempnerforge.checkpoint import async_save

        monkeypatch.setattr(async_save.torch, "__version__", TorchVersion(version))
        assert async_save._reuses_stager() is reuses

    @pytest.mark.parametrize("mode", [AsyncCheckpointMode.disabled, AsyncCheckpointMode.async_])
    def test_close_without_a_stager_only_waits(self, monkeypatch, tmp_path, mode):
        """A checkpointer that never staged into pinned memory has nothing to release."""
        from unittest.mock import MagicMock

        future = MagicMock()
        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.dcp.async_save", MagicMock(return_value=future)
        )
        monkeypatch.setattr("kempnerforge.checkpoint.async_save.dcp.save", MagicMock())
        ckpt = AsyncCheckpointer(mode=mode)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        ckpt.close()
        assert future.result.call_count == (mode == AsyncCheckpointMode.async_)
        assert not ckpt.is_pending

    def test_a_collected_checkpointer_closes_its_reused_stager(self, monkeypatch, tmp_path):
        """Dropping the checkpointer releases the pinned copies without an explicit close."""
        import gc
        from unittest.mock import MagicMock

        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.torch.cuda.is_available", lambda: True
        )
        monkeypatch.setattr("kempnerforge.checkpoint.async_save._reuses_stager", lambda: True)
        made = self._recording_stager(monkeypatch)
        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.dcp.async_save", MagicMock(return_value=None)
        )
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_pinned)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        assert made[0].closed == 0
        del ckpt
        gc.collect()
        assert made[0].closed == 1

    def test_pinned_mode_saves_as_async_without_cuda_and_warns_once(self, monkeypatch, tmp_path):
        """Without a CUDA device, pinning would raise, so the pinned mode saves as async
        and says so once."""
        import logging
        from unittest.mock import MagicMock

        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.torch.cuda.is_available", lambda: False
        )
        mock_async = MagicMock(return_value=MagicMock())
        monkeypatch.setattr("kempnerforge.checkpoint.async_save.dcp.async_save", mock_async)
        records: list[logging.LogRecord] = []

        class _CaptureHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        target = logging.getLogger("kempnerforge.checkpoint.async_save")
        capture = _CaptureHandler(level=logging.WARNING)
        target.addHandler(capture)
        try:
            ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_pinned)
            ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
            ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_2"))
        finally:
            target.removeHandler(capture)
        assert mock_async.call_count == 2
        assert all("async_stager" not in call.kwargs for call in mock_async.call_args_list)
        assert [r.getMessage() for r in records] == [
            "async_with_pinned_mem needs a CUDA device to pin memory; saving as async"
        ]

    def test_async_mode_passes_no_stager(self, monkeypatch, tmp_path):
        """Plain async keeps DCP's default staging even where a CUDA device is available."""
        from unittest.mock import MagicMock

        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.torch.cuda.is_available", lambda: True
        )
        mock_async = MagicMock(return_value=MagicMock())
        monkeypatch.setattr("kempnerforge.checkpoint.async_save.dcp.async_save", mock_async)
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        assert "async_stager" not in mock_async.call_args.kwargs

    def test_pinned_mode_without_a_gpu_writes_a_checkpoint_that_loads(self, tmp_path):
        """A real save in the pinned mode, in a process that sees no GPU, stages nonempty
        tensors and writes a checkpoint that loads back exactly; pinning them would raise
        there. The save runs in a child that sees no GPU, so this holds on GPU hosts too,
        within the CI per-test timeout."""
        import subprocess
        import sys

        child = tmp_path / "pinned_child.py"
        child.write_text(_PINNED_WITHOUT_GPU_CHILD)
        result = subprocess.run(
            [sys.executable, str(child), str(tmp_path / "step_1")],
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""},
            timeout=50,
        )
        assert result.returncode == 0, result.stderr[-2000:]
        assert result.stdout.split() == ["cuda=False", "equal=True"]


def _mock_dcp_load(monkeypatch):
    """Mock out ``dcp.load`` and the metadata read before it, for a checkpoint with an optimizer
    of the ``torch.nn.Linear`` the mocked managers hold, whose weights it lists."""
    from unittest.mock import MagicMock

    reader = MagicMock()
    reader.read_metadata.return_value.state_dict_metadata = {
        "optimizer": None,
        "model.weight": None,
        "model.bias": None,
    }
    monkeypatch.setattr(
        "kempnerforge.checkpoint.manager.dcp.FileSystemReader", MagicMock(return_value=reader)
    )
    monkeypatch.setattr("kempnerforge.checkpoint.manager.dcp.load", MagicMock())


def _listing(directory: Path) -> list[str]:
    """The names in ``directory``, without the ``.nfs*`` entries an NFS client keeps for a
    replaced or removed file that is still open, until its last reference closes."""
    return sorted(p.name for p in directory.iterdir() if not p.name.startswith(".nfs"))


def _make_mock_mgr(
    tmp_path, monkeypatch, *, ignore_freeze_mismatch=False, ignore_plugins_mismatch=False
):
    """Build a CheckpointManager with DCP calls mocked out (no distributed)."""
    from unittest.mock import MagicMock

    from kempnerforge.checkpoint.manager import CheckpointManager

    model = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    config = CheckpointConfig(
        dir=str(tmp_path),
        keep_last_n=5,
        ignore_freeze_mismatch=ignore_freeze_mismatch,
        ignore_plugins_mismatch=ignore_plugins_mismatch,
    )
    mgr = CheckpointManager(config, model, opt)
    monkeypatch.setattr(mgr._async_ckpt, "save", MagicMock())
    _mock_dcp_load(monkeypatch)
    return mgr


def _fake_world_of_two(mgr, monkeypatch):
    """Let ``mgr`` save as either rank of a two-rank job.

    ``save()`` gathers every rank's dataloader/RNG payload and then agrees on the
    save's status, so a manager driven as a non-zero rank needs a world size, a
    gather and an all-reduce that cover the whole world; the gather hands back one
    payload per rank, as the real collective would, and the agreement reports no
    failure on any rank.
    """
    from kempnerforge.checkpoint import manager as mgr_mod

    mgr._world_size = 2
    monkeypatch.setattr(mgr_mod.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(mgr_mod.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(mgr_mod.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(mgr_mod.dist, "all_reduce", lambda flags, group=None: None)

    def fake_all_gather(obj_list, obj, group=None):
        _, dp_info, payload = obj
        for r in range(len(obj_list)):
            obj_list[r] = (r, dp_info, payload)

    monkeypatch.setattr(mgr_mod.dist, "all_gather_object", fake_all_gather)


def _fake_gather_of_one(monkeypatch):
    """Answer ``save()``'s per-rank gather with this rank's own payload: a world of one."""
    monkeypatch.setattr(
        "kempnerforge.checkpoint.manager.dist.all_gather_object",
        lambda out, obj, group=None: out.__setitem__(0, obj),
    )


class TestDataloaderStatePersistence:
    """Round-trip coverage for dataloader state across save -> load -> apply.

    Training loops call load() before constructing the dataloader (the loader
    depends on phase/annealing state that load() restores). Load stashes the
    dataloader state; apply_dataloader_state() restores it into the freshly
    built loader.
    """

    def test_apply_no_op_when_nothing_pending(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        loader = MagicMock(spec=["load_state_dict"])
        mgr.apply_dataloader_state(loader)
        loader.load_state_dict.assert_not_called()

    def test_apply_restores_state_to_stateful_loader(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        stashed = {"epoch": 3, "batches_yielded": 100, "sampler": {"epoch": 3, "skip_samples": 0}}
        mgr._pending_dataloader_state = stashed

        loader = MagicMock(spec=["load_state_dict"])
        mgr.apply_dataloader_state(loader)

        loader.load_state_dict.assert_called_once_with(stashed)
        assert mgr._pending_dataloader_state is None

    def test_apply_clears_state_for_non_stateful_loader(self, tmp_path, monkeypatch):
        """Prevent the stashed state from leaking into a later (stateful) loader."""
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr._pending_dataloader_state = {"epoch": 1}

        class PlainLoader:
            pass

        mgr.apply_dataloader_state(PlainLoader())
        assert mgr._pending_dataloader_state is None

    def test_apply_clears_state_for_none_loader(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr._pending_dataloader_state = {"epoch": 1}
        mgr.apply_dataloader_state(None)
        assert mgr._pending_dataloader_state is None

    def test_save_persists_dataloader_state(self, tmp_path, monkeypatch):
        """save() must include dataloader state when a stateful loader is passed."""
        mgr = _make_mock_mgr(tmp_path, monkeypatch)

        class Loader:
            def state_dict(self):
                return {"epoch": 4, "batches_yielded": 200}

        mgr.save(step=1, tokens_seen=64, dataloader=Loader())
        saved = torch.load(tmp_path / "step_1" / "train_state.pt", weights_only=False)
        assert saved["dataloader"] == {"epoch": 4, "batches_yielded": 200}

    def test_load_stashes_dataloader_state_when_no_loader_provided(self, tmp_path, monkeypatch):
        """load(dataloader=None) must stash the dataloader state for later apply."""
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        ckpt_dir = tmp_path / "step_1"
        ckpt_dir.mkdir()
        saved_state = {"epoch": 2, "batches_yielded": 50}
        torch.save(
            {
                "step": 1,
                "tokens_seen": 64,
                "rng": get_rng_state(),
                "dataloader": saved_state,
            },
            ckpt_dir / "train_state.pt",
        )

        step, tokens, _ = mgr.load(path=str(ckpt_dir))

        assert step == 1
        assert tokens == 64
        assert mgr._pending_dataloader_state == saved_state

    def test_load_restores_directly_when_loader_provided(self, tmp_path, monkeypatch):
        """load(dataloader=X) must restore directly and leave pending state empty."""
        from unittest.mock import MagicMock

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        ckpt_dir = tmp_path / "step_1"
        ckpt_dir.mkdir()
        saved_state = {"epoch": 2, "batches_yielded": 50}
        torch.save(
            {
                "step": 1,
                "tokens_seen": 64,
                "rng": get_rng_state(),
                "dataloader": saved_state,
            },
            ckpt_dir / "train_state.pt",
        )

        loader = MagicMock(spec=["load_state_dict"])
        mgr.load(path=str(ckpt_dir), dataloader=loader)

        loader.load_state_dict.assert_called_once_with(saved_state)
        assert mgr._pending_dataloader_state is None

    def test_load_no_stash_when_no_dataloader_key(self, tmp_path, monkeypatch):
        """Missing dataloader key in train_state leaves pending state empty."""
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        ckpt_dir = tmp_path / "step_1"
        ckpt_dir.mkdir()
        torch.save(
            {"step": 1, "tokens_seen": 64, "rng": get_rng_state()},
            ckpt_dir / "train_state.pt",
        )

        mgr.load(path=str(ckpt_dir))
        assert mgr._pending_dataloader_state is None

    def test_round_trip_save_load_apply(self, tmp_path, monkeypatch):
        """Save with loader, load without loader, apply to new loader — state flows through."""
        mgr = _make_mock_mgr(tmp_path, monkeypatch)

        captured: dict[str, dict] = {}

        class RecorderLoader:
            def __init__(self, initial: dict) -> None:
                self._state = initial

            def state_dict(self) -> dict:
                return self._state

            def load_state_dict(self, state: dict) -> None:
                captured["restored"] = state

        saver = RecorderLoader({"epoch": 7, "batches_yielded": 333})
        mgr.save(step=5, tokens_seen=128, dataloader=saver)

        mgr2 = _make_mock_mgr(tmp_path, monkeypatch)
        step, tokens, _ = mgr2.load(path=str(tmp_path / "step_5"))
        assert step == 5
        assert tokens == 128
        assert mgr2._pending_dataloader_state == {"epoch": 7, "batches_yielded": 333}

        restorer = RecorderLoader({"epoch": 0, "batches_yielded": 0})
        mgr2.apply_dataloader_state(restorer)
        assert captured["restored"] == {"epoch": 7, "batches_yielded": 333}
        assert mgr2._pending_dataloader_state is None


def _freeze_meta(*pairs):
    from kempnerforge.config.vlm import FreezeSpec
    from kempnerforge.training.freeze import canonical_freeze_meta

    return canonical_freeze_meta([FreezeSpec(m, f) for (m, f) in pairs])


class TestIntersectFreezeMetaByModule:
    def test_disjoint_keys_filter_to_empty(self):
        from kempnerforge.checkpoint.manager import _intersect_freeze_meta_by_module

        saved = [{"module": "a", "frozen": True}]
        expected = [{"module": "b", "frozen": False}]
        s, e = _intersect_freeze_meta_by_module(saved, expected)
        assert s == [] and e == []

    def test_shared_key_passes_through(self):
        from kempnerforge.checkpoint.manager import _intersect_freeze_meta_by_module

        saved = [{"module": "vision_encoder", "frozen": True}]
        expected = [{"module": "vision_encoder", "frozen": True}]
        s, e = _intersect_freeze_meta_by_module(saved, expected)
        assert s == saved and e == expected

    def test_drops_one_sided_keys(self):
        from kempnerforge.checkpoint.manager import _intersect_freeze_meta_by_module

        saved = [
            {"module": "vision_encoder", "frozen": True},
            {"module": "future_arch", "frozen": False},
        ]
        expected = [
            {"module": "vision_encoder", "frozen": True},
            {"module": "another_arch", "frozen": True},
        ]
        s, e = _intersect_freeze_meta_by_module(saved, expected)
        assert s == [{"module": "vision_encoder", "frozen": True}]
        assert e == [{"module": "vision_encoder", "frozen": True}]

    def test_preserves_canonical_order(self):
        from kempnerforge.checkpoint.manager import _intersect_freeze_meta_by_module

        saved = [
            {"module": "a", "frozen": True},
            {"module": "c", "frozen": False},
        ]
        expected = [
            {"module": "a", "frozen": True},
            {"module": "c", "frozen": False},
        ]
        s, e = _intersect_freeze_meta_by_module(saved, expected)
        assert [m["module"] for m in s] == ["a", "c"]
        assert [m["module"] for m in e] == ["a", "c"]


class TestPeekSavedStep:
    def test_returns_none_when_no_checkpoint(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        assert mgr.peek_saved_step() is None

    def test_returns_step_from_metadata(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=42, tokens_seen=128)
        assert mgr.peek_saved_step(path=str(tmp_path / "step_42")) == 42

    def test_returns_none_when_metadata_missing(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        ckpt_dir = tmp_path / "step_3"
        ckpt_dir.mkdir()
        assert mgr.peek_saved_step(path=str(ckpt_dir)) is None

    def test_returns_none_when_metadata_unreadable(self, tmp_path, monkeypatch):
        import json

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        ckpt_dir = tmp_path / "step_3"
        ckpt_dir.mkdir()
        (ckpt_dir / "metadata.json").write_text("{ not valid json")
        assert mgr.peek_saved_step(path=str(ckpt_dir)) is None

        (ckpt_dir / "metadata.json").write_text(json.dumps({"step": 7}))
        assert mgr.peek_saved_step(path=str(ckpt_dir)) == 7

    def test_returns_none_when_step_field_absent(self, tmp_path, monkeypatch):
        import json

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        ckpt_dir = tmp_path / "step_3"
        ckpt_dir.mkdir()
        (ckpt_dir / "metadata.json").write_text(json.dumps({"tokens_seen": 1024}))
        assert mgr.peek_saved_step(path=str(ckpt_dir)) is None

    @pytest.mark.parametrize(
        "content",
        [b"null", b"[]", b'"step"', b"\xff\xfe", b'{"step": "7"}', b'{"step": true}'],
        ids=["null", "list", "string", "bad-encoding", "step-as-text", "step-as-bool"],
    )
    def test_returns_none_for_a_record_that_is_not_an_object_with_an_integer_step(
        self, tmp_path, monkeypatch, content
    ):
        """Valid JSON that is not an object, or bytes that are not UTF-8, used to escape as
        AttributeError or UnicodeDecodeError instead of the documented None."""
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        ckpt_dir = tmp_path / "step_2"
        ckpt_dir.mkdir()
        (ckpt_dir / "metadata.json").write_bytes(content)
        assert mgr.peek_saved_step(path=str(ckpt_dir)) is None


class TestFlushPendingSave:
    def test_delegates_to_async_wait(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        wait_mock = MagicMock()
        monkeypatch.setattr(mgr._async_ckpt, "wait", wait_mock)
        mgr.flush_pending_save()
        wait_mock.assert_called_once()


class TestHasPendingSave:
    """``has_pending_save`` tells the training loop whether a drain (its final ``wait()``, a
    shutdown's ``wait()`` or a freeze stage's ``flush_pending_save()``) has anything to
    drain, so it times only a drain that happens."""

    @staticmethod
    def _mgr(tmp_path, mode):
        from kempnerforge.checkpoint.manager import CheckpointManager

        model = torch.nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        return CheckpointManager(CheckpointConfig(dir=str(tmp_path), async_mode=mode), model, opt)

    def test_an_async_save_is_pending_until_wait(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.dcp.async_save", MagicMock(return_value=MagicMock())
        )
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_)
        assert not mgr.has_pending_save
        mgr.save(step=1)
        assert mgr.has_pending_save
        mgr.wait()
        assert not mgr.has_pending_save
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_1").resolve()

    def test_a_synchronous_save_leaves_nothing_pending(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        monkeypatch.setattr("kempnerforge.checkpoint.async_save.dcp.save", MagicMock())
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.disabled)
        mgr.save(step=1)
        assert not mgr.has_pending_save
        assert not mgr.flushing

    @pytest.mark.parametrize("fails", [False, True], ids=["succeeds", "fails"])
    def test_flushing_lasts_as_long_as_this_ranks_write(self, tmp_path, monkeypatch, fails):
        """``flushing`` turns False when the write ends, however it ends, while the save is
        still pending; the drain then commits a write that succeeded and raises for one that
        failed, leaving ``latest`` unset."""
        from concurrent.futures import Future
        from unittest.mock import MagicMock

        future: Future = Future()
        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.dcp.async_save", MagicMock(return_value=future)
        )
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_)
        assert not mgr.flushing
        mgr.save(step=1)
        assert mgr.flushing and mgr.has_pending_save
        if fails:
            future.set_exception(OSError(28, "No space left on device"))
        else:
            future.set_result(None)
        assert not mgr.flushing and mgr.has_pending_save
        if fails:
            with pytest.raises(OSError, match="No space left on device"):
                mgr.wait()
            assert not (tmp_path / "latest").exists()
        else:
            mgr.wait()
            assert (tmp_path / "latest").resolve() == (tmp_path / "step_1").resolve()
            assert not mgr.has_pending_save

    def test_a_drain_interrupted_after_a_good_write_keeps_the_save(self, tmp_path, monkeypatch):
        """An interrupt that lands in ``wait()`` after this rank's write ended well keeps the
        save pending and ``latest`` where it was; a later ``wait()`` commits it."""
        from concurrent.futures import Future
        from unittest.mock import MagicMock

        written: Future = Future()
        written.set_result(None)
        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.dcp.async_save", MagicMock(return_value=written)
        )
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_)
        mgr.save(step=1)
        _interrupt_first_result(monkeypatch, written)
        with pytest.raises(KeyboardInterrupt):
            mgr.wait()
        assert mgr.has_pending_save and mgr._async_ckpt.is_pending and not mgr.flushing
        assert not (tmp_path / "latest").exists()
        mgr.wait()
        assert not mgr.has_pending_save
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_1").resolve()


class TestSaveVLMFreezeMetadata:
    def test_save_writes_vlm_freeze_to_metadata(self, tmp_path, monkeypatch):
        import json

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        freeze = _freeze_meta(("vision_encoder", True), ("adapter", False))
        mgr.save(step=1, extra={"vlm_freeze": freeze})
        meta = json.loads((tmp_path / "step_1" / "metadata.json").read_text())
        assert meta["vlm_freeze"] == freeze
        assert meta["step"] == 1

    def test_save_omits_vlm_freeze_when_extra_absent(self, tmp_path, monkeypatch):
        import json

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=1)
        meta = json.loads((tmp_path / "step_1" / "metadata.json").read_text())
        assert "vlm_freeze" not in meta

    def test_save_omits_vlm_freeze_when_extra_lacks_key(self, tmp_path, monkeypatch):
        import json

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=1, extra={"other": "thing"})
        meta = json.loads((tmp_path / "step_1" / "metadata.json").read_text())
        assert "vlm_freeze" not in meta


class TestSaveTrackingSidecar:
    """``metadata.json`` lists the logging runs live at save time under a ``tracking`` key."""

    MLFLOW = {
        "backend": "mlflow",
        "run_id": "run-1",
        "experiment": "exp",
        "tracking_uri": "http://localhost:5000",
    }
    WANDB = {
        "backend": "wandb",
        "run_id": "w-1",
        "experiment": "proj",
        "entity": "team",
        "url": "https://tracking.example/team/proj/runs/w-1",
    }
    TENSORBOARD = {"backend": "tensorboard", "log_dir": "tb_logs"}

    @staticmethod
    def _sidecar(tmp_path, step):
        with open(tmp_path / f"step_{step}" / "metadata.json") as f:
            return json.load(f)

    def test_block_carries_the_four_mlflow_fields(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.set_tracking_source(lambda: [self.MLFLOW])
        mgr.save(step=1, tokens_seen=64)
        meta = self._sidecar(tmp_path, 1)
        assert meta == {"step": 1, "tokens_seen": 64, "tracking": [self.MLFLOW]}
        assert set(meta["tracking"][0]) == {"backend", "run_id", "experiment", "tracking_uri"}

    def test_every_live_backend_is_listed_in_order(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.set_tracking_source(lambda: [self.WANDB, self.TENSORBOARD, self.MLFLOW])
        mgr.save(step=1)
        assert self._sidecar(tmp_path, 1)["tracking"] == [self.WANDB, self.TENSORBOARD, self.MLFLOW]

    def test_key_is_omitted_when_nothing_is_live(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=1)
        mgr.set_tracking_source(list)
        mgr.save(step=2)
        for step in (1, 2):
            text = (tmp_path / f"step_{step}" / "metadata.json").read_text()
            assert text == json.dumps({"step": step, "tokens_seen": 0}, indent=2)

    def test_detached_source_stops_recording(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.set_tracking_source(lambda: [self.MLFLOW])
        mgr.save(step=1)
        mgr.set_tracking_source(None)
        mgr.save(step=2)
        assert "tracking" in self._sidecar(tmp_path, 1)
        assert "tracking" not in self._sidecar(tmp_path, 2)

    def test_block_sits_beside_the_vlm_freeze_metadata(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.set_tracking_source(lambda: [self.MLFLOW])
        freeze = _freeze_meta(("vision_encoder", True))
        mgr.save(step=1, extra={"vlm_freeze": freeze})
        meta = self._sidecar(tmp_path, 1)
        assert meta["vlm_freeze"] == freeze
        assert meta["tracking"] == [self.MLFLOW]

    def test_each_save_records_the_runs_live_at_that_moment(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        live: list[dict[str, str]] = []
        mgr.set_tracking_source(lambda: list(live))
        mgr.save(step=1)
        live.append(self.MLFLOW)
        mgr.save(step=2)
        live.append(self.TENSORBOARD)
        mgr.save(step=3)
        assert "tracking" not in self._sidecar(tmp_path, 1)
        assert self._sidecar(tmp_path, 2)["tracking"] == [self.MLFLOW]
        assert self._sidecar(tmp_path, 3)["tracking"] == [self.MLFLOW, self.TENSORBOARD]

    def test_only_rank_zero_asks_the_source(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        _fake_world_of_two(mgr, monkeypatch)
        asked: list[int] = []

        def source():
            asked.append(1)
            return [self.MLFLOW]

        mgr.set_tracking_source(source)
        mgr._rank = 1
        mgr.save(step=1)
        assert asked == []
        assert not (tmp_path / "step_1" / "metadata.json").exists()
        mgr._rank = 0
        mgr.save(step=2)
        assert asked == [1]

    @staticmethod
    def _bad_sources():
        """Sources that break in the ways a save on rank 0 alone must survive."""

        class BadBool(list):
            def __bool__(self):
                raise RuntimeError("no truth value")

        class BadItems(dict):
            def items(self):
                raise RuntimeError("no items")

        def circular():
            loop: list = []
            loop.append(loop)
            return [{"backend": "custom", "deep": loop}]

        def raises():
            raise RuntimeError("no run object")

        return {
            "raises": (raises, "no run object"),
            "unwritable": (
                lambda: [{"backend": "custom", "run_id": object()}],
                "JSON serializable",
            ),
            "truth-value": (lambda: BadBool([{"backend": "custom"}]), "no truth value"),
            "items": (lambda: [BadItems(backend="custom")], "no items"),
            "circular": (circular, "Circular reference"),
        }

    @pytest.mark.parametrize(
        "failure", ["raises", "unwritable", "truth-value", "items", "circular"]
    )
    def test_failing_source_costs_the_key_not_the_save(self, tmp_path, monkeypatch, failure):
        from kempnerforge.checkpoint import manager as mgr_mod

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        source, reason = self._bad_sources()[failure]
        warnings: list[str] = []
        monkeypatch.setattr(
            mgr_mod.logger, "warning", lambda msg, *args: warnings.append(msg % args)
        )
        mgr.set_tracking_source(source)
        mgr.save(step=1, tokens_seen=8)
        assert self._sidecar(tmp_path, 1) == {"step": 1, "tokens_seen": 8}
        assert (tmp_path / "step_1" / "train_state.pt").exists()
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_1").resolve()
        assert len(warnings) == 1 and reason in warnings[0]

    @pytest.mark.parametrize(
        "tracking",
        [
            "oops",
            {"backend": "mlflow"},
            ["mlflow"],
            [{"backend": None}],
            [{"run_id": "r"}],
            [{"backend": " "}],
        ],
        ids=["string", "mapping", "string-entry", "no-name", "missing-name", "blank-name"],
    )
    def test_source_of_the_wrong_shape_costs_the_key_not_the_save(
        self, tmp_path, monkeypatch, tracking
    ):
        from kempnerforge.checkpoint import manager as mgr_mod

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        warnings: list[str] = []
        monkeypatch.setattr(
            mgr_mod.logger, "warning", lambda msg, *args: warnings.append(msg % args)
        )
        mgr.set_tracking_source(lambda: tracking)
        mgr.save(step=1, tokens_seen=8)
        assert self._sidecar(tmp_path, 1) == {"step": 1, "tokens_seen": 8}
        assert len(warnings) == 1 and "list of mappings" in warnings[0]

    def test_exception_that_cannot_be_formatted_costs_only_the_key(self, tmp_path, monkeypatch):
        import io
        import logging

        class Unprintable(Exception):
            def __str__(self):
                raise RuntimeError("no message")

        def source():
            raise Unprintable()

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.set_tracking_source(source)
        monkeypatch.setattr(logging, "raiseExceptions", False)
        target = logging.getLogger("kempnerforge.checkpoint.manager")
        handler = logging.StreamHandler(io.StringIO())
        target.addHandler(handler)
        try:
            mgr.save(step=1, tokens_seen=8)
        finally:
            target.removeHandler(handler)
        assert self._sidecar(tmp_path, 1) == {"step": 1, "tokens_seen": 8}
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_1").resolve()

    def test_source_must_be_callable_or_none(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        with pytest.raises(TypeError, match="callable or None, got list"):
            mgr.set_tracking_source([self.MLFLOW])  # type: ignore[arg-type]
        mgr.save(step=1)
        assert "tracking" not in self._sidecar(tmp_path, 1)

    def test_train_state_is_untouched(self, tmp_path, monkeypatch):
        extra = {"mlflow_run_id": "run-1", "wandb_run_id": "w-1", "phase_idx": 2}
        plain = _make_mock_mgr(tmp_path / "plain", monkeypatch)
        plain.save(step=1, extra=dict(extra))
        tracked = _make_mock_mgr(tmp_path / "tracked", monkeypatch)
        tracked.set_tracking_source(lambda: [self.MLFLOW, self.WANDB])
        tracked.save(step=1, extra=dict(extra))
        states = [
            torch.load(root / "step_1" / "train_state.pt", weights_only=False)
            for root in (tmp_path / "plain", tmp_path / "tracked")
        ]
        assert set(states[0]) == set(states[1])
        assert "tracking" not in states[1]
        assert {k: states[1][k] for k in extra} == extra

    def test_trackers_live_runs_reach_the_sidecar(self, tmp_path, monkeypatch):
        from kempnerforge.config.schema import JobConfig, MetricsConfig
        from kempnerforge.metrics.tracker import MetricsTracker, _LoggingBackend

        class Live(_LoggingBackend):
            closed = False

            def log(self, metrics, step):
                pass

            def tracking_entry(self):
                return None if self.closed else dict(TestSaveTrackingSidecar.MLFLOW)

            def close(self):
                self.closed = True

        model = ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=256)
        tracker = MetricsTracker(JobConfig(model=model, metrics=MetricsConfig()), num_gpus=1)
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.set_tracking_source(tracker.tracking_entries)
        mgr.save(step=1)
        tracker._backends = [Live()]
        mgr.save(step=2)
        tracker.close()
        mgr.save(step=3)
        assert "tracking" not in self._sidecar(tmp_path, 1)
        assert self._sidecar(tmp_path, 2)["tracking"] == [self.MLFLOW]
        assert "tracking" not in self._sidecar(tmp_path, 3)

    @pytest.mark.parametrize("recorded", [True, False], ids=["with-block", "without-block"])
    def test_checkpoint_loads_and_resumes_with_or_without_the_block(self, tmp_path, recorded):
        """A checkpoint written before the key existed resumes exactly as one that has it."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        def build():
            model = torch.nn.Linear(4, 4)
            return model, torch.optim.AdamW(model.parameters(), lr=1e-2)

        torch.manual_seed(0)
        model, opt = build()
        model(torch.ones(2, 4)).sum().backward()
        opt.step()
        extra = {"mlflow_run_id": "run-1", "wandb_run_id": "w-1", "phase_idx": 2}
        config = CheckpointConfig(dir=str(tmp_path / "ckpt"))
        saver = CheckpointManager(config, model, opt)
        saver.set_tracking_source(lambda: [self.MLFLOW, self.WANDB])
        saver.save(step=3, tokens_seen=96, extra=extra)

        sidecar = tmp_path / "ckpt" / "step_3" / "metadata.json"
        meta = json.loads(sidecar.read_text())
        assert "tracking" in meta
        if not recorded:
            del meta["tracking"]
            sidecar.write_text(json.dumps(meta, indent=2))

        model2, opt2 = build()
        loader = CheckpointManager(config, model2, opt2)
        loader.set_tracking_source(lambda: [self.MLFLOW])
        assert loader.peek_saved_step() == 3
        step, tokens_seen, restored = loader.load()
        assert (step, tokens_seen) == (3, 96)
        assert restored == extra
        for saved, loaded in zip(model.parameters(), model2.parameters(), strict=True):
            assert torch.equal(saved, loaded)
            assert torch.equal(opt.state[saved]["exp_avg"], opt2.state[loaded]["exp_avg"])


class _Registrar:
    """Answers fixed checkpoint fields and keeps each registration, with where ``latest`` was."""

    def __init__(self, fields=None, error=None):
        self._fields = {} if fields is None else fields
        self._error = error
        self.asked: list[int] = []
        self.registered: list[tuple[int, Path, Path | None]] = []
        self.records: list = []

    def checkpoint_fields(self, step):
        self.asked.append(step)
        return self._fields(step) if callable(self._fields) else self._fields

    def register_checkpoint(self, step, directory, record):
        latest = directory.parent / "latest"
        self.registered.append((step, directory, latest.resolve() if latest.exists() else None))
        self.records.append(record)
        if self._error is not None:
            raise self._error


def _fields_that_raise(step):
    raise RuntimeError("no fields")


class _HeldLock:
    """A lock that says whether it is held, to check what runs under it."""

    def __init__(self):
        self._lock = threading.Lock()
        self.held = False

    def __enter__(self):
        self._lock.acquire()
        self.held = True

    def __exit__(self, *exc):
        self.held = False
        self._lock.release()


class _PrunedDirs(list):
    """Directories passed to ``shutil.rmtree``, in order; ``refused`` holds those NFS kept."""

    def __init__(self) -> None:
        super().__init__()
        self.refused: list[Path] = []

    def still_present(self) -> list[Path]:
        """The directories that exist although their removal went through."""
        return [d for d in self if d not in self.refused and d.exists()]


@pytest.fixture
def pruned_dirs(tmp_path, monkeypatch) -> _PrunedDirs:
    """The directories under ``tmp_path`` passed to ``shutil.rmtree``, in order.

    ``tmp_path`` is the manager's base directory in the tests that use this; other paths
    go to ``shutil.rmtree`` unchanged. On NFS, removing a directory a moment after writing
    into it can fail with ``ENOTEMPTY`` or ``EBUSY`` (an ``.nfsXXXX`` entry keeps it
    non-empty), so such a failure is noted in ``refused`` instead of raised, and a test
    asserts on this list rather than on what the filesystem still holds. Any other error
    is raised as usual.
    """
    import errno

    from kempnerforge.checkpoint import manager as mgr_mod

    rmtree = mgr_mod.shutil.rmtree
    pruned = _PrunedDirs()

    def record(path, *args, **kwargs):
        if not Path(path).is_relative_to(tmp_path):
            return rmtree(path, *args, **kwargs)
        pruned.append(Path(path))
        try:
            rmtree(path, *args, **kwargs)
        except OSError as e:
            if e.errno not in (errno.ENOTEMPTY, errno.EBUSY):
                raise
            pruned.refused.append(Path(path))

    monkeypatch.setattr(mgr_mod.shutil, "rmtree", record)
    return pruned


class TestSaveCheckpointRegistration:
    """A registrar adds fields to a save's ``tracking`` records, and registers it on commit."""

    MLFLOW = TestSaveTrackingSidecar.MLFLOW
    WANDB = TestSaveTrackingSidecar.WANDB

    @staticmethod
    def _sidecar(tmp_path, step):
        return TestSaveTrackingSidecar._sidecar(tmp_path, step)

    @staticmethod
    def _log(monkeypatch, level):
        from kempnerforge.checkpoint import manager as mgr_mod

        seen: list[str] = []
        monkeypatch.setattr(mgr_mod.logger, level, lambda msg, *args: seen.append(msg % args))
        return seen

    def _registered(self, tmp_path, monkeypatch, fields=None, tracking=None):
        """A manager with a registrar and the given live runs, after a save of step 1."""
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        registrar = _Registrar(fields)
        mgr.set_tracking_source(lambda: list(tracking or [self.WANDB, self.MLFLOW]))
        mgr.set_checkpoint_registrar(registrar)
        mgr.save(step=1, tokens_seen=8)
        return mgr, registrar

    def test_fields_land_in_the_matching_record_of_the_save_they_were_made_for(
        self, tmp_path, monkeypatch
    ):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.set_tracking_source(lambda: [self.WANDB, self.MLFLOW])
        mgr.set_checkpoint_registrar(
            _Registrar(lambda step: {"mlflow": {"model_name": f"m{step}"}})
        )
        mgr.save(step=1, tokens_seen=8)
        mgr.save(step=2, tokens_seen=16)
        for step in (1, 2):
            assert self._sidecar(tmp_path, step)["tracking"] == [
                self.WANDB,
                {**self.MLFLOW, "model_name": f"m{step}"},
            ]
        assert list(self._sidecar(tmp_path, 1)["tracking"][1])[-1] == "model_name"

    def test_fields_for_a_backend_without_a_record_are_dropped(self, tmp_path, monkeypatch):
        self._registered(tmp_path, monkeypatch, {"wandb": {"x": "1"}}, tracking=[self.MLFLOW])
        assert self._sidecar(tmp_path, 1)["tracking"] == [self.MLFLOW]

    @pytest.mark.parametrize(
        "added", [None, {}, {"mlflow": {}}], ids=["no-registrar", "empty", "no-fields"]
    )
    def test_sidecar_is_byte_identical_when_there_is_nothing_to_add(
        self, tmp_path, monkeypatch, added
    ):
        plain = _make_mock_mgr(tmp_path / "plain", monkeypatch)
        plain.set_tracking_source(lambda: [self.MLFLOW])
        plain.save(step=1, tokens_seen=8)
        registered = _make_mock_mgr(tmp_path / "registered", monkeypatch)
        registered.set_tracking_source(lambda: [self.MLFLOW])
        registered.set_checkpoint_registrar(None if added is None else _Registrar(added))
        registered.save(step=1, tokens_seen=8)
        names = ("plain", "registered")
        texts = [(tmp_path / n / "step_1" / "metadata.json").read_text() for n in names]
        assert texts[0] == texts[1]

    @pytest.mark.parametrize("source", [list, None], ids=["no-live-run", "no-source"])
    def test_fields_are_asked_only_while_a_run_is_live(self, tmp_path, monkeypatch, source):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        registrar = _Registrar({"mlflow": {"model_name": "m"}})
        mgr.set_tracking_source(source)
        mgr.set_checkpoint_registrar(registrar)
        mgr.save(step=1, tokens_seen=8)
        assert registrar.asked == []
        assert self._sidecar(tmp_path, 1) == {"step": 1, "tokens_seen": 8}

    def test_only_rank_zero_asks_for_fields_or_registers(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        _fake_world_of_two(mgr, monkeypatch)
        registrar = _Registrar()
        mgr.set_tracking_source(lambda: [self.MLFLOW])
        mgr.set_checkpoint_registrar(registrar)
        mgr._rank = 1
        mgr.save(step=1)
        assert registrar.asked == [] and registrar.registered == []
        mgr._rank = 0
        mgr.save(step=2)
        assert registrar.asked == [2] and [r[0] for r in registrar.registered] == [2]

    @pytest.mark.parametrize(
        ("fields", "reason"),
        [
            pytest.param(_fields_that_raise, "no fields", id="raises"),
            pytest.param(["mlflow"], "expected a dict", id="not-a-dict"),
            pytest.param({"mlflow": "m-1"}, "not a mapping", id="no-fields"),
            pytest.param({"mlflow": {"model_name": 7}}, "strings", id="value"),
            pytest.param({"mlflow": {7: "m-1"}}, "strings", id="key"),
        ],
    )
    def test_failing_fields_cost_only_the_fields_not_the_records_or_the_save(
        self, tmp_path, monkeypatch, fields, reason
    ):
        warnings = self._log(monkeypatch, "warning")
        _, registrar = self._registered(tmp_path, monkeypatch, fields, tracking=[self.MLFLOW])
        assert self._sidecar(tmp_path, 1) == {
            "step": 1,
            "tokens_seen": 8,
            "tracking": [self.MLFLOW],
        }
        assert (tmp_path / "step_1" / "train_state.pt").exists()
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_1").resolve()
        assert [r[0] for r in registrar.registered] == [1]
        assert len(warnings) == 1 and "step 1" in warnings[0] and reason in warnings[0]

    def test_registrar_needs_both_methods_or_none_and_can_be_detached(self, tmp_path, monkeypatch):
        class FieldsOnly:
            def checkpoint_fields(self, step):
                return {}

        class NotCallable:
            checkpoint_fields = register_checkpoint = "no"

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.set_tracking_source(lambda: [self.MLFLOW])
        for bad, name in (({}, "dict"), (FieldsOnly(), "FieldsOnly"), (NotCallable(), "Not")):
            with pytest.raises(TypeError, match=f"register_checkpoint, or be None; got {name}"):
                mgr.set_checkpoint_registrar(bad)  # type: ignore[arg-type]
        registrar = _Registrar({"mlflow": {"model_name": "m"}})
        mgr.set_checkpoint_registrar(registrar)
        mgr.save(step=1)
        mgr.set_checkpoint_registrar(None)
        mgr.save(step=2)
        assert self._sidecar(tmp_path, 1)["tracking"] == [{**self.MLFLOW, "model_name": "m"}]
        assert self._sidecar(tmp_path, 2)["tracking"] == [self.MLFLOW]
        assert [r[0] for r in registrar.registered] == [1]

    def test_train_state_is_untouched(self, tmp_path, monkeypatch):
        extra = {"mlflow_run_id": "run-1", "phase_idx": 2}
        plain = _make_mock_mgr(tmp_path / "plain", monkeypatch)
        plain.set_tracking_source(lambda: [self.MLFLOW])
        plain.save(step=1, extra=dict(extra))
        registered = _make_mock_mgr(tmp_path / "registered", monkeypatch)
        registered.set_tracking_source(lambda: [self.MLFLOW])
        registered.set_checkpoint_registrar(_Registrar({"mlflow": {"model_name": "m"}}))
        registered.save(step=1, extra=dict(extra))
        states = [
            torch.load(root / "step_1" / "train_state.pt", weights_only=False)
            for root in (tmp_path / "plain", tmp_path / "registered")
        ]
        assert set(states[0]) == set(states[1])
        assert "model_name" not in states[1]
        assert {k: states[1][k] for k in extra} == extra

    def test_a_checkpoint_is_registered_once_latest_points_at_it(self, tmp_path, monkeypatch):
        mgr, registrar = self._registered(tmp_path, monkeypatch)
        mgr.save(step=2)
        assert registrar.registered == [
            (step, tmp_path / f"step_{step}", (tmp_path / f"step_{step}").resolve())
            for step in (1, 2)
        ]

    def test_an_async_checkpoint_is_registered_only_once_its_flush_is_committed(
        self, tmp_path, monkeypatch
    ):
        mgr = TestAsyncLatestSymlinkSafety._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        TestAsyncLatestSymlinkSafety._install_async_mock(mgr, monkeypatch)
        registrar = _Registrar()
        mgr.set_tracking_source(lambda: [self.MLFLOW])
        mgr.set_checkpoint_registrar(registrar)
        mgr.save(step=10)
        assert registrar.registered == []
        mgr.save(step=20)
        mgr.wait()
        assert registrar.registered == [
            (step, tmp_path / f"step_{step}", (tmp_path / f"step_{step}").resolve())
            for step in (10, 20)
        ]

    def test_an_async_step_saved_again_is_committed_and_registered_once_after_its_last_flush(
        self, tmp_path, monkeypatch
    ):
        mgr = TestAsyncLatestSymlinkSafety._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        TestAsyncLatestSymlinkSafety._install_async_mock(mgr, monkeypatch)
        registrar = _Registrar()
        mgr.set_tracking_source(lambda: [self.MLFLOW])
        mgr.set_checkpoint_registrar(registrar)
        mgr.save(step=10)
        mgr.save(step=10)
        assert registrar.registered == []
        assert not (tmp_path / "latest").exists()
        mgr.wait()
        step_dir = tmp_path / "step_10"
        assert (tmp_path / "latest").resolve() == step_dir.resolve()
        assert registrar.registered == [(10, step_dir, step_dir.resolve())]

    def test_an_async_save_still_commits_the_pending_checkpoint_of_another_step(
        self, tmp_path, monkeypatch
    ):
        mgr = TestAsyncLatestSymlinkSafety._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        TestAsyncLatestSymlinkSafety._install_async_mock(mgr, monkeypatch)
        registrar = _Registrar()
        mgr.set_tracking_source(lambda: [self.MLFLOW])
        mgr.set_checkpoint_registrar(registrar)
        mgr.save(step=10)
        mgr.save(step=20)
        step_dir = tmp_path / "step_10"
        assert (tmp_path / "latest").resolve() == step_dir.resolve()
        assert registrar.registered == [(10, step_dir, step_dir.resolve())]

    def test_a_checkpoint_whose_flush_fails_is_never_registered(self, tmp_path, monkeypatch):
        mgr = TestAsyncLatestSymlinkSafety._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        TestAsyncLatestSymlinkSafety._install_async_mock(mgr, monkeypatch)
        registrar = _Registrar()
        mgr.set_tracking_source(lambda: [self.MLFLOW])
        mgr.set_checkpoint_registrar(registrar)
        mgr.save(step=10)

        def flush_fails():
            raise RuntimeError("flush failed")

        monkeypatch.setattr(mgr._async_ckpt, "wait", flush_fails)
        with pytest.raises(RuntimeError, match="flush failed"):
            mgr.wait()
        assert registrar.registered == []
        assert not (tmp_path / "latest").exists()

    def test_a_registrar_that_raises_costs_only_the_registration(
        self, tmp_path, monkeypatch, pruned_dirs
    ):
        warnings = self._log(monkeypatch, "warning")
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.config.keep_last_n = 1
        mgr.set_tracking_source(lambda: [self.MLFLOW])
        mgr.set_checkpoint_registrar(_Registrar(error=RuntimeError("no server")))
        mgr.save(step=1, tokens_seen=8)
        mgr.save(step=2, tokens_seen=16)
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_2").resolve()
        assert pruned_dirs == [tmp_path / "step_1"]
        assert pruned_dirs.still_present() == []
        assert self._sidecar(tmp_path, 2)["tracking"] == [self.MLFLOW]
        assert len(warnings) == 2 and "step_2" in warnings[1] and "no server" in warnings[1]

    @pytest.mark.parametrize("failing", ["fields", "register", "record", "source"])
    def test_logged_failures_carry_no_uri_credentials(self, tmp_path, monkeypatch, failing):
        error = RuntimeError("POST https://user:secret@tracking.example/api failed")

        def raises(*args):
            raise error

        warnings = self._log(monkeypatch, "warning")
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        registrar = _Registrar(
            raises if failing == "fields" else None, error if failing == "register" else None
        )
        mgr.set_tracking_source(raises if failing == "source" else lambda: [self.MLFLOW])
        mgr.set_checkpoint_registrar(registrar)
        mgr.save(step=1)
        if failing == "record":
            monkeypatch.setattr(os, "replace", raises)
            registrar.records[0]("mlflow", {"model_id": "m-1"})
        assert len(warnings) == 1 and "POST https://tracking.example/api failed" in warnings[0]
        assert "user:secret@" not in warnings[0]

    def test_an_unprintable_registrar_error_costs_only_the_registration(
        self, tmp_path, monkeypatch
    ):
        class Unprintable(Exception):
            def __str__(self):
                raise RuntimeError("no text")

        warnings = self._log(monkeypatch, "warning")
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.set_tracking_source(lambda: [self.MLFLOW])
        mgr.set_checkpoint_registrar(_Registrar(error=Unprintable()))
        mgr.save(step=1)
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_1").resolve()
        assert len(warnings) == 1 and "<unprintable Unprintable>" in warnings[0]

    @pytest.mark.parametrize("nfs_held", [False, True], ids=["local", "nfs-held"])
    def test_record_amends_one_record_atomically_through_a_temp_file(
        self, tmp_path, monkeypatch, nfs_held
    ):
        """With ``nfs-held`` the replace keeps the old sidecar under a ``.nfs`` name, as an NFS
        client does while that file is still open; the listing leaves that entry out."""
        _, registrar = self._registered(tmp_path, monkeypatch, {"mlflow": {"model_name": "m"}})
        sidecar = tmp_path / "step_1" / "metadata.json"
        sidecar.chmod(0o640)
        replaced: list = []
        replace = os.replace

        def spy(src, dst):
            replaced.append((Path(src), Path(dst), Path(src).read_text()))
            if nfs_held:
                os.link(dst, Path(dst).with_name(".nfs000000000000000200000002"))
            replace(src, dst)

        monkeypatch.setattr(os, "replace", spy)
        registrar.records[0]("mlflow", {"model_id": "m-1"})
        ((src, dst, text),) = replaced
        assert dst == sidecar and src.parent == sidecar.parent and not src.exists()
        expected = {
            "step": 1,
            "tokens_seen": 8,
            "tracking": [self.WANDB, {**self.MLFLOW, "model_name": "m", "model_id": "m-1"}],
        }
        assert sidecar.read_text() == text == json.dumps(expected, indent=2)
        assert stat.S_IMODE(sidecar.stat().st_mode) == 0o640
        assert _listing(sidecar.parent) == [
            "metadata.json",
            "train_state.pt",
        ]

    def test_a_replacement_never_opens_wider_than_the_sidecar_it_replaces(
        self, tmp_path, monkeypatch
    ):
        _, registrar = self._registered(tmp_path, monkeypatch, {"mlflow": {"model_name": "m"}})
        sidecar = tmp_path / "step_1" / "metadata.json"
        sidecar.chmod(0o600)
        created: list = []
        real_open = os.open

        def spy(path, flags, mode=0o777, *args, **kwargs):
            if flags & os.O_CREAT:
                created.append(mode)
            return real_open(path, flags, mode, *args, **kwargs)

        monkeypatch.setattr(os, "open", spy)
        registrar.records[0]("mlflow", {"model_id": "m-1"})
        assert created == [0o600]
        assert stat.S_IMODE(sidecar.stat().st_mode) == 0o600
        assert json.loads(sidecar.read_text())["tracking"][1]["model_id"] == "m-1"

    @pytest.mark.parametrize("failing", ["fsync", "replace"])
    def test_a_failed_amend_leaves_the_sidecar_whole_and_never_raises(
        self, tmp_path, monkeypatch, failing
    ):
        _, registrar = self._registered(tmp_path, monkeypatch)
        sidecar = tmp_path / "step_1" / "metadata.json"
        before = sidecar.read_bytes()

        def refuse(*args):
            raise OSError("disk full")

        monkeypatch.setattr(os, failing, refuse)
        warnings = self._log(monkeypatch, "warning")
        registrar.records[0]("mlflow", {"model_id": "m-1"})
        assert sidecar.read_bytes() == before
        assert _listing(sidecar.parent) == [
            "metadata.json",
            "train_state.pt",
        ]
        assert len(warnings) == 1 and "mlflow" in warnings[0] and "disk full" in warnings[0]

    @pytest.mark.parametrize("failing", ["fsync", "replace"])
    def test_a_failed_rewrite_of_a_saved_step_leaves_its_sidecar_whole(
        self, tmp_path, monkeypatch, failing
    ):
        mgr, _ = self._registered(tmp_path, monkeypatch)
        sidecar = tmp_path / "step_1" / "metadata.json"
        before = sidecar.read_bytes()

        def refuse(*args):
            raise OSError("disk full")

        monkeypatch.setattr(os, failing, refuse)
        with pytest.raises(OSError, match="disk full"):
            mgr.save(step=1, tokens_seen=16)
        assert sidecar.read_bytes() == before
        assert _listing(sidecar.parent) == [
            "metadata.json",
            "train_state.pt",
        ]

    def test_a_new_sidecar_gets_the_mode_of_a_plain_write(self, tmp_path, monkeypatch):
        self._registered(tmp_path, monkeypatch)
        step_dir = tmp_path / "step_1"
        modes = {
            stat.S_IMODE((step_dir / name).stat().st_mode)
            for name in ("metadata.json", "train_state.pt")
        }
        assert len(modes) == 1

    def test_record_skips_quietly_when_the_checkpoint_or_its_record_is_gone(
        self, tmp_path, monkeypatch
    ):
        """step_1 is removed as the manager prunes, with _remove_tree's retries, since NFS
        can keep a directory written a moment ago non-empty for a moment."""
        from kempnerforge.checkpoint.manager import _remove_tree

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        live: list = [self.MLFLOW]
        registrar = _Registrar()
        mgr.set_tracking_source(lambda: list(live))
        mgr.set_checkpoint_registrar(registrar)
        mgr.save(step=1)
        live[:] = [self.WANDB]
        mgr.save(step=2)
        live.clear()
        mgr.save(step=3)
        texts = {step: (tmp_path / f"step_{step}" / "metadata.json").read_text() for step in (2, 3)}
        _remove_tree(tmp_path / "step_1", threading.Lock(), iter([0.05] * 40))
        warnings = self._log(monkeypatch, "warning")
        notes = self._log(monkeypatch, "debug")
        for record in registrar.records:
            record("mlflow", {"model_id": "m-1"})
        assert warnings == [] and len(notes) == 3
        assert "is gone" in notes[0] and all("no mlflow record" in n for n in notes[1:])
        for step, text in texts.items():
            assert (tmp_path / f"step_{step}" / "metadata.json").read_text() == text

    @pytest.mark.parametrize(
        ("backend", "fields", "step_on_file", "reason"),
        [
            ("mlflow", {"model_id": 7}, 1, "fields of strings"),
            (None, {"model_id": "m-1"}, 1, "fields of strings"),
            ("mlflow", {"model_id": "m-1"}, 99, "not the metadata of step 1"),
        ],
        ids=["value", "backend", "other-step"],
    )
    def test_record_refuses_unrecordable_fields_and_another_steps_sidecar(
        self, tmp_path, monkeypatch, backend, fields, step_on_file, reason
    ):
        _, registrar = self._registered(tmp_path, monkeypatch)
        sidecar = tmp_path / "step_1" / "metadata.json"
        sidecar.write_text(sidecar.read_text().replace('"step": 1', f'"step": {step_on_file}'))
        before = sidecar.read_text()
        warnings = self._log(monkeypatch, "warning")
        registrar.records[0](backend, fields)
        assert sidecar.read_text() == before
        assert len(warnings) == 1 and reason in warnings[0]

    def test_sidecar_writes_amends_and_removals_hold_the_sidecar_lock(self, tmp_path, monkeypatch):
        """Every sidecar write, amend and removal attempt holds the sidecar lock.

        A removal that NFS makes the cleanup retry is recorded once per lock state.
        """
        from kempnerforge.checkpoint import manager as mgr_mod

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.config.keep_last_n = 1
        lock = _HeldLock()
        mgr._sidecar_lock = lock  # type: ignore[assignment]
        held: list = []
        replace, rmtree = os.replace, mgr_mod.shutil.rmtree

        def replaced(src, dst):
            if Path(dst).name == "metadata.json":
                held.append((Path(dst).parent.name, lock.held))
            return replace(src, dst)

        def removed(path, *args, **kwargs):
            entry = (f"remove {Path(path).name}", lock.held)
            if entry not in held:
                held.append(entry)
            return rmtree(path, *args, **kwargs)

        monkeypatch.setattr(os, "replace", replaced)
        monkeypatch.setattr(mgr_mod.shutil, "rmtree", removed)
        registrar = _Registrar()
        mgr.set_tracking_source(lambda: [self.MLFLOW])
        mgr.set_checkpoint_registrar(registrar)
        mgr.save(step=1)
        registrar.records[0]("mlflow", {"model_id": "m-1"})
        mgr.save(step=2)
        assert held == [
            ("step_1", True),
            ("step_1", True),
            ("step_2", True),
            ("remove step_1", True),
        ]

    def test_trackers_fields_and_registration_reach_the_sidecar_by_backend_name(
        self, tmp_path, monkeypatch
    ):
        from kempnerforge.config.schema import JobConfig, MetricsConfig
        from kempnerforge.metrics.tracker import MetricsTracker, _LoggingBackend

        class Registering(_LoggingBackend):
            def log(self, metrics, step):
                pass

            def tracking_entry(self):
                return dict(TestSaveCheckpointRegistration.MLFLOW)

            def checkpoint_fields(self, step):
                return {"model_name": f"m-step_{step}"}

            def register_checkpoint(self, step, directory, record):
                record({"model_id": f"{directory.name}-registered"})

        model = ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=256)
        tracker = MetricsTracker(JobConfig(model=model, metrics=MetricsConfig()), num_gpus=1)
        tracker._backends = [_LoggingBackend(), Registering()]
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.set_tracking_source(tracker.tracking_entries)
        mgr.set_checkpoint_registrar(tracker)
        mgr.save(step=3)
        assert self._sidecar(tmp_path, 3)["tracking"] == [
            {**self.MLFLOW, "model_name": "m-step_3", "model_id": "step_3-registered"}
        ]


class TestWeightsOnlyWarmStart:
    def _saved(self, tmp_path, monkeypatch, freeze):
        from types import SimpleNamespace

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        sched = torch.optim.lr_scheduler.StepLR(mgr.checkpointed_optimizers[0], step_size=1)
        sched.step()
        sched.step()
        loader = SimpleNamespace(state_dict=lambda: {"epoch": 3})
        mgr.save(
            step=9,
            tokens_seen=900,
            scheduler=sched,
            dataloader=loader,
            extra={"vlm_freeze": freeze},
        )
        return tmp_path / "step_9"

    def test_train_state_is_skipped(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        ckpt_dir = self._saved(tmp_path, monkeypatch, _freeze_meta(("vision_encoder", True)))
        assert (ckpt_dir / "train_state.pt").exists()
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        sched = torch.optim.lr_scheduler.StepLR(mgr.checkpointed_optimizers[0], step_size=1)
        loader = MagicMock(spec=["load_state_dict"])
        step, tokens, extra = mgr.load(
            path=str(ckpt_dir),
            scheduler=sched,
            dataloader=loader,
            exclude_keys=["optimizer", "train_state"],
        )
        assert (step, tokens, extra) == (0, 0, {})
        assert sched.last_epoch == 0
        loader.load_state_dict.assert_not_called()
        assert mgr._pending_dataloader_state is None
        import kempnerforge.checkpoint.manager as manager_mod

        manager_mod.dcp.load.assert_called_once()
        assert set(manager_mod.dcp.load.call_args.args[0]) == {"model"}

    def test_without_a_dataloader_no_state_is_stashed(self, tmp_path, monkeypatch):
        ckpt_dir = self._saved(tmp_path, monkeypatch, _freeze_meta(("vision_encoder", True)))
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        step, _, _ = mgr.load(path=str(ckpt_dir), exclude_keys=["optimizer", "train_state"])
        assert step == 0
        assert mgr._pending_dataloader_state is None

    def test_freeze_comparison_is_skipped(self, tmp_path, monkeypatch):
        ckpt_dir = self._saved(tmp_path, monkeypatch, _freeze_meta(("vision_encoder", True)))
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        step, _, _ = mgr.load(
            path=str(ckpt_dir),
            exclude_keys=["optimizer", "train_state"],
            vlm_freeze_expected=_freeze_meta(("vision_encoder", False)),
        )
        assert step == 0

    @pytest.mark.parametrize(
        "keys", [["train_state"], ["model", "train_state"], ["model", "optimizer", "train_state"]]
    )
    def test_train_state_outside_the_pair_is_refused(self, tmp_path, monkeypatch, keys):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        with pytest.raises(ValueError, match="must be \\['optimizer', 'train_state'\\]"):
            mgr.load(path=str(tmp_path / "absent"), exclude_keys=keys)

    def test_nested_exclude_is_refused_before_loading(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        with pytest.raises(ValueError, match="accepts only"):
            mgr.load(path=str(tmp_path / "absent"), exclude_keys=[["optimizer", "train_state"]])

    def test_without_the_key_the_train_state_is_restored(self, tmp_path, monkeypatch):
        ckpt_dir = self._saved(tmp_path, monkeypatch, _freeze_meta(("vision_encoder", True)))
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        step, tokens, _ = mgr.load(path=str(ckpt_dir), exclude_keys=["optimizer"])
        assert (step, tokens) == (9, 900)
        assert mgr._pending_dataloader_state == {"epoch": 3}


class TestLoadVLMFreezeCompare:
    def test_match_passes(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        freeze = _freeze_meta(("vision_encoder", True))
        mgr.save(step=1, extra={"vlm_freeze": freeze})

        mgr2 = _make_mock_mgr(tmp_path, monkeypatch)
        step, _, _ = mgr2.load(path=str(tmp_path / "step_1"), vlm_freeze_expected=freeze)
        assert step == 1

    def test_semantic_mismatch_raises(self, tmp_path, monkeypatch):
        import pytest

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=1, extra={"vlm_freeze": _freeze_meta(("vision_encoder", True))})

        mgr2 = _make_mock_mgr(tmp_path, monkeypatch)
        with pytest.raises(ValueError, match="VLM freeze mismatch"):
            mgr2.load(
                path=str(tmp_path / "step_1"),
                vlm_freeze_expected=_freeze_meta(("vision_encoder", False)),
            )

    def test_ignore_flag_demotes_to_warning(self, tmp_path, monkeypatch):
        """``ignore_freeze_mismatch=True`` swaps the raise for a warning log.
        The logger lives under ``kempnerforge.*`` whose root has
        ``propagate=False``, so we attach a capturing handler directly
        instead of relying on caplog's propagation path."""
        import logging

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=1, extra={"vlm_freeze": _freeze_meta(("vision_encoder", True))})

        records: list[logging.LogRecord] = []

        class _CaptureHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        target = logging.getLogger("kempnerforge.checkpoint.manager")
        capture = _CaptureHandler(level=logging.WARNING)
        target.addHandler(capture)
        try:
            mgr2 = _make_mock_mgr(tmp_path, monkeypatch, ignore_freeze_mismatch=True)
            step, _, _ = mgr2.load(
                path=str(tmp_path / "step_1"),
                vlm_freeze_expected=_freeze_meta(("vision_encoder", False)),
            )
        finally:
            target.removeHandler(capture)
        assert step == 1
        assert any("VLM freeze mismatch" in rec.getMessage() for rec in records)

    def test_no_expected_skips_compare(self, tmp_path, monkeypatch):
        """Text-only runs pass ``vlm_freeze_expected=None``; saved metadata
        stays on disk but no compare runs."""
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=1, extra={"vlm_freeze": _freeze_meta(("vision_encoder", True))})
        mgr2 = _make_mock_mgr(tmp_path, monkeypatch)
        step, _, _ = mgr2.load(path=str(tmp_path / "step_1"))
        assert step == 1

    def test_no_saved_skips_compare(self, tmp_path, monkeypatch):
        """Older / non-VLM checkpoints have no ``vlm_freeze`` in metadata; a
        VLM run loads them without raising."""
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=1)
        mgr2 = _make_mock_mgr(tmp_path, monkeypatch)
        step, _, _ = mgr2.load(
            path=str(tmp_path / "step_1"),
            vlm_freeze_expected=_freeze_meta(("vision_encoder", True)),
        )
        assert step == 1

    def test_corrupt_metadata_logs_warning(self, tmp_path, monkeypatch):
        """Bad metadata.json is logged and treated as no-vlm-freeze; the
        load proceeds rather than crashing. Uses a direct handler attach
        because the kempnerforge logger sets ``propagate=False`` once any
        other test imports its log helpers."""
        import logging

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        ckpt_dir = tmp_path / "step_1"
        ckpt_dir.mkdir()
        (ckpt_dir / "metadata.json").write_text("not-json")
        torch.save(
            {"step": 1, "tokens_seen": 0, "rng": get_rng_state()},
            ckpt_dir / "train_state.pt",
        )

        records: list[logging.LogRecord] = []

        class _CaptureHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        target = logging.getLogger("kempnerforge.checkpoint.manager")
        capture = _CaptureHandler(level=logging.WARNING)
        target.addHandler(capture)
        try:
            step, _, _ = mgr.load(
                path=str(ckpt_dir),
                vlm_freeze_expected=_freeze_meta(("vision_encoder", True)),
            )
        finally:
            target.removeHandler(capture)
        assert step == 1
        assert any("VLM freeze is not compared" in rec.getMessage() for rec in records)

    @pytest.mark.parametrize(
        "content", [b"null", b"[]", b"\xff\xfe"], ids=["null", "list", "bad-encoding"]
    )
    def test_a_record_that_is_not_an_object_is_not_compared(self, tmp_path, monkeypatch, content):
        """Such a record used to raise AttributeError or UnicodeDecodeError on the rank that
        read it."""
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=1, extra={"vlm_freeze": _freeze_meta(("vision_encoder", True))})
        (tmp_path / "step_1" / "metadata.json").write_bytes(content)
        mgr2 = _make_mock_mgr(tmp_path, monkeypatch)
        (step, _, _), warnings = _manager_warnings(
            lambda: mgr2.load(
                path=str(tmp_path / "step_1"),
                vlm_freeze_expected=_freeze_meta(("vision_encoder", False)),
            )
        )
        assert step == 1
        assert any("VLM freeze is not compared" in w for w in warnings), warnings

    def test_a_checkpoint_without_a_record_is_not_compared(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=1, extra={"vlm_freeze": _freeze_meta(("vision_encoder", True))})
        (tmp_path / "step_1" / "metadata.json").unlink()
        mgr2 = _make_mock_mgr(tmp_path, monkeypatch)
        (step, _, _), warnings = _manager_warnings(
            lambda: mgr2.load(
                path=str(tmp_path / "step_1"),
                vlm_freeze_expected=_freeze_meta(("vision_encoder", False)),
            )
        )
        assert step == 1
        assert any("not compared" in w and "has no metadata.json" in w for w in warnings)

    def test_an_expectation_of_the_step_takes_the_recorded_one(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=4, extra={"vlm_freeze": _freeze_meta(("vision_encoder", True))})
        steps: list[int] = []

        def expected(step):
            steps.append(step)
            return _freeze_meta(("vision_encoder", step < 5))

        mgr2 = _make_mock_mgr(tmp_path, monkeypatch)
        assert mgr2.load(path=str(tmp_path / "step_4"), vlm_freeze_expected=expected)[0] == 4
        assert steps == [4]

    @pytest.mark.parametrize("recorded", ["4", None, -1, True], ids=["text", "null", "neg", "bool"])
    def test_an_expectation_of_the_step_needs_a_recorded_step(
        self, tmp_path, monkeypatch, recorded
    ):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=4, extra={"vlm_freeze": _freeze_meta(("vision_encoder", True))})
        meta = tmp_path / "step_4" / "metadata.json"
        meta.write_text(json.dumps({**json.loads(meta.read_text()), "step": recorded}))
        steps: list[int] = []
        mgr2 = _make_mock_mgr(tmp_path, monkeypatch)
        (step, _, _), warnings = _manager_warnings(
            lambda: mgr2.load(path=str(tmp_path / "step_4"), vlm_freeze_expected=steps.append)
        )
        assert step == 4
        assert steps == []
        assert any("VLM freeze is not compared" in w and "step=" in w for w in warnings)

    def test_cross_arch_extra_expected_key_drops_out(self, tmp_path, monkeypatch):
        """Saved {vision_encoder=True}; expected adds a future-arch key.
        The intersection rule drops the unmatched expected entry."""
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=1, extra={"vlm_freeze": _freeze_meta(("vision_encoder", True))})

        mgr2 = _make_mock_mgr(tmp_path, monkeypatch)
        expected = _freeze_meta(("future_arch", False), ("vision_encoder", True))
        step, _, _ = mgr2.load(path=str(tmp_path / "step_1"), vlm_freeze_expected=expected)
        assert step == 1

    def test_cross_arch_extra_saved_key_drops_out(self, tmp_path, monkeypatch):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        saved = _freeze_meta(("future_arch", False), ("vision_encoder", True))
        mgr.save(step=1, extra={"vlm_freeze": saved})

        mgr2 = _make_mock_mgr(tmp_path, monkeypatch)
        expected = _freeze_meta(("vision_encoder", True))
        step, _, _ = mgr2.load(path=str(tmp_path / "step_1"), vlm_freeze_expected=expected)
        assert step == 1

    def test_cross_arch_error_message_lists_dropped(self, tmp_path, monkeypatch):
        import pytest

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        saved = _freeze_meta(("future_arch", False), ("vision_encoder", True))
        mgr.save(step=1, extra={"vlm_freeze": saved})

        mgr2 = _make_mock_mgr(tmp_path, monkeypatch)
        mismatched = _freeze_meta(("vision_encoder", False))
        with pytest.raises(ValueError) as exc_info:
            mgr2.load(path=str(tmp_path / "step_1"), vlm_freeze_expected=mismatched)
        assert "cross-arch" in str(exc_info.value)
        assert "future_arch" in str(exc_info.value)


def _manager_warnings(call):
    """Run ``call`` and return its result and the warnings the checkpoint manager logged."""
    import logging

    records: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    target = logging.getLogger("kempnerforge.checkpoint.manager")
    capture = _Capture(level=logging.WARNING)
    target.addHandler(capture)
    try:
        result = call()
    finally:
        target.removeHandler(capture)
    return result, [record.getMessage() for record in records]


class TestPluginsRecord:
    """The plugins list is recorded in metadata.json and compared before any state is read."""

    @staticmethod
    def _saved(tmp_path, monkeypatch, plugins):
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        mgr.save(step=1, extra=None if plugins is None else {"plugins": plugins})
        return tmp_path / "step_1"

    def test_save_records_the_plugins_list(self, tmp_path, monkeypatch):
        path = self._saved(tmp_path, monkeypatch, ["pkg.a"])
        assert json.loads((path / "metadata.json").read_text())["plugins"] == ["pkg.a"]

    @pytest.mark.parametrize(
        ("saved", "current"),
        [([], ["pkg.big"]), (["pkg.big"], []), (["pkg.a", "pkg.b"], ["pkg.b", "pkg.a"])],
        ids=["added", "removed", "reordered"],
    )
    def test_another_list_is_refused_before_any_state_is_read(
        self, tmp_path, monkeypatch, saved, current
    ):
        """A plugin can register a component the model is built from, or override another's
        names, so the lists compare in order, and the refusal comes before DCP reads."""
        from kempnerforge.checkpoint import manager as mgr_mod

        path = self._saved(tmp_path, monkeypatch, saved)
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        with pytest.raises(ValueError, match=r"was saved with plugins = .*\. Set plugins as"):
            mgr.load(path=str(path), plugins_expected=current)
        mgr_mod.dcp.FileSystemReader.assert_not_called()
        mgr_mod.dcp.load.assert_not_called()

    @pytest.mark.parametrize(
        ("saved", "current"),
        [
            ([], []),
            (["pkg.a"], ["pkg.a", "pkg.a"]),
            (["pkg.a", "pkg.b", "pkg.a"], ["pkg.a", "pkg.b"]),
        ],
        ids=["empty", "repeated", "repeat-saved"],
    )
    def test_the_same_modules_in_the_same_order_load(self, tmp_path, monkeypatch, saved, current):
        """A module listed again is imported once, so a repeat does not change the list."""
        path = self._saved(tmp_path, monkeypatch, saved)
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        assert mgr.load(path=str(path), plugins_expected=current)[0] == 1

    @pytest.mark.parametrize(
        ("record", "reason"),
        [
            (None, "records no plugins list"),
            ("pkg.a", "records plugins = 'pkg.a'"),
            ("unreadable", "cannot read"),
        ],
        ids=["none", "invalid", "unreadable"],
    )
    def test_a_checkpoint_without_a_valid_record_loads_with_one_warning(
        self, tmp_path, monkeypatch, record, reason
    ):
        """A missing, invalid or unreadable record is not compared, and rank 0 alone warns,
        once."""
        path = self._saved(tmp_path, monkeypatch, None)
        meta_path = path / "metadata.json"
        if record == "unreadable":
            meta_path.write_text("{")
        elif record is not None:
            meta_path.write_text(
                json.dumps({**json.loads(meta_path.read_text()), "plugins": record})
            )
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        (step, _, _), warnings = _manager_warnings(
            lambda: mgr.load(path=str(path), plugins_expected=["pkg.a"])
        )
        assert step == 1
        skipped = [w for w in warnings if "is not compared" in w]
        assert len(skipped) == 1 and reason in skipped[0]
        mgr._rank = 1
        _, quiet = _manager_warnings(
            lambda: mgr._check_plugins(mgr._broadcast_metadata(path), path, ["pkg.a"])
        )
        assert quiet == []

    def test_ignore_plugins_mismatch_loads_with_a_warning(self, tmp_path, monkeypatch):
        path = self._saved(tmp_path, monkeypatch, ["pkg.big"])
        mgr = _make_mock_mgr(tmp_path, monkeypatch, ignore_plugins_mismatch=True)
        (step, _, _), warnings = _manager_warnings(
            lambda: mgr.load(path=str(path), plugins_expected=[])
        )
        assert step == 1
        assert any("checkpoint.ignore_plugins_mismatch is set" in w for w in warnings)

    @pytest.mark.parametrize("expected", [None, ["pkg.other"]], ids=["not-given", "weights-only"])
    def test_no_list_or_a_weights_only_load_is_not_compared(self, tmp_path, monkeypatch, expected):
        path = self._saved(tmp_path, monkeypatch, ["pkg.big"])
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        exclude = ["optimizer", "train_state"] if expected is not None else None
        _, warnings = _manager_warnings(
            lambda: mgr.load(path=str(path), exclude_keys=exclude, plugins_expected=expected)
        )
        assert not any("plugins" in w for w in warnings)

    def test_every_rank_decides_from_rank_zeros_read(self, tmp_path, monkeypatch):
        """A rank other than 0 does not read metadata.json: it refuses from the record rank 0
        broadcast, and under ignore_plugins_mismatch it goes on without a warning of its own."""
        from kempnerforge.checkpoint import manager as mgr_mod

        path = self._saved(tmp_path, monkeypatch, ["pkg.big"])
        record = (json.loads((path / "metadata.json").read_text()), None)

        def broadcast(objects, src):
            if isinstance(objects[0], dict) and objects[0].keys() == {"dir", "layout", "error"}:
                objects[0] = {"dir": str(path.resolve()), "layout": None, "error": None}
            else:
                objects[0] = record

        reads = []

        def unread(ckpt_dir):
            reads.append(ckpt_dir)
            raise AssertionError("only rank 0 reads metadata.json")

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        quiet = _make_mock_mgr(tmp_path, monkeypatch, ignore_plugins_mismatch=True)
        mgr._rank = quiet._rank = 1
        monkeypatch.setattr(mgr_mod.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(mgr_mod.dist, "broadcast_object_list", broadcast)
        monkeypatch.setattr(mgr_mod, "_read_metadata", unread)
        with pytest.raises(ValueError, match="was saved with plugins"):
            mgr.load(path=str(path), plugins_expected=[])
        assert reads == []
        _, warnings = _manager_warnings(lambda: quiet._check_plugins(record, path, []))
        assert warnings == []


class TestAsyncLatestSymlinkSafety:
    """`latest` must never resolve to a checkpoint whose DCP shards are not
    durable, and auto-resume must fall back off an interrupted async flush.

    Bug: ``save()`` advanced ``latest`` (and ran ``_cleanup``) right after
    *dispatching* the async DCP save, so a crash during the ~minute-long
    background flush left ``latest`` pointing at a checkpoint with no DCP
    ``.metadata`` (resume then hard-failed with "metadata is None") while
    ``_cleanup`` may already have pruned the last good checkpoint.
    """

    @staticmethod
    def _mgr(tmp_path, mode, pp_rank=None):
        from kempnerforge.checkpoint.manager import CheckpointManager

        model = torch.nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        cfg = CheckpointConfig(dir=str(tmp_path), keep_last_n=2, async_mode=mode)
        return CheckpointManager(cfg, model, opt, pp_rank=pp_rank)

    @staticmethod
    def _install_async_mock(mgr, monkeypatch):
        """Faithfully model ``AsyncCheckpointer`` for async modes.

        Real contract: ``save(new)`` first awaits the previous flush (so the
        previous checkpoint's DCP ``.metadata`` becomes durable) then
        dispatches the new one (no ``.metadata`` yet). ``wait()`` drains the
        last dispatched flush to durability.
        """

        from kempnerforge.checkpoint.layout import DCP_INDEX_FILE

        st = {"prev": None}

        def _save(state_dict, checkpoint_id, process_group=None):
            if st["prev"] is not None:
                (Path(st["prev"]) / DCP_INDEX_FILE).write_text("ok")
            st["prev"] = checkpoint_id

        def _wait():
            if st["prev"] is not None:
                (Path(st["prev"]) / DCP_INDEX_FILE).write_text("ok")

        monkeypatch.setattr(mgr._async_ckpt, "save", _save)
        monkeypatch.setattr(mgr._async_ckpt, "wait", _wait)
        _mock_dcp_load(monkeypatch)
        return st

    def _latest_target(self, tmp_path):
        latest = Path(tmp_path) / "latest"
        return latest.resolve() if latest.exists() else None

    def test_async_save_defers_latest_until_flush_durable(self, tmp_path, monkeypatch):
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        self._install_async_mock(mgr, monkeypatch)

        mgr.save(step=10)
        assert self._latest_target(tmp_path) is None, (
            "latest advanced before the async flush was durable"
        )

        mgr.save(step=20)
        tgt = self._latest_target(tmp_path)
        assert tgt == (tmp_path / "step_10").resolve()
        assert (tgt / ".metadata").exists()

        mgr.wait()
        tgt = self._latest_target(tmp_path)
        assert tgt == (tmp_path / "step_20").resolve()
        assert (tgt / ".metadata").exists()

    def test_latest_invariant_holds_every_cycle(self, tmp_path, monkeypatch):
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        self._install_async_mock(mgr, monkeypatch)
        for s in (5, 10, 15, 20, 25):
            mgr.save(step=s)
            tgt = self._latest_target(tmp_path)
            if tgt is not None:
                assert (tgt / ".metadata").exists(), (
                    f"latest -> {tgt} but DCP .metadata missing (cycle step {s})"
                )
        mgr.wait()
        tgt = self._latest_target(tmp_path)
        assert tgt == (tmp_path / "step_25").resolve()
        assert (tgt / ".metadata").exists()

    def test_sync_mode_commits_latest_immediately(self, tmp_path, monkeypatch):
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.disabled)
        from kempnerforge.checkpoint.layout import DCP_INDEX_FILE

        def _save(state_dict, checkpoint_id, process_group=None):
            (Path(checkpoint_id) / DCP_INDEX_FILE).write_text("ok")

        monkeypatch.setattr(mgr._async_ckpt, "save", _save)
        _mock_dcp_load(monkeypatch)

        mgr.save(step=7)
        tgt = self._latest_target(tmp_path)
        assert tgt == (tmp_path / "step_7").resolve()
        assert (tgt / ".metadata").exists()

    def _build_ckpt(self, tmp_path, step, *, complete):
        d = Path(tmp_path) / f"step_{step}"
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"step": step, "tokens_seen": step * 100, "rng": {}}, d / "train_state.pt")
        (d / "metadata.json").write_text(json.dumps({"step": step, "tokens_seen": step * 100}))
        if complete:
            (d / ".metadata").write_text("ok")
        return d

    def test_resume_falls_back_to_newest_complete(self, tmp_path, monkeypatch):
        import logging

        self._build_ckpt(tmp_path, 5, complete=True)
        self._build_ckpt(tmp_path, 10, complete=True)
        incomplete = self._build_ckpt(tmp_path, 20, complete=False)
        latest = Path(tmp_path) / "latest"
        latest.symlink_to(incomplete.name)

        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        _mock_dcp_load(monkeypatch)

        records: list[logging.LogRecord] = []

        class _Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        mgr_logger = logging.getLogger("kempnerforge.checkpoint.manager")
        handler = _Capture(level=logging.WARNING)
        prior_level = mgr_logger.level
        mgr_logger.setLevel(logging.WARNING)
        mgr_logger.addHandler(handler)
        try:
            step, tokens, _ = mgr.load(exact_resume=True)
        finally:
            mgr_logger.removeHandler(handler)
            mgr_logger.setLevel(prior_level)

        assert step == 10, "did not fall back to the newest COMPLETE checkpoint"
        assert tokens == 1000
        switch = f"Resuming from {(tmp_path / 'step_10').resolve()} instead"
        assert any(switch in r.getMessage() for r in records), [r.getMessage() for r in records]

    def test_auto_resume_falls_back_when_given_the_resolved_path(self, tmp_path, monkeypatch):
        """Auto-resume passes the path it resolved, and must still fall back.

        This is the shape production takes: ``training/entry.py`` calls
        ``resolve_resume_path()`` and hands the result to
        ``load(path=..., exact_resume=True)``.
        """

        self._build_ckpt(tmp_path, 10, complete=True)
        incomplete = self._build_ckpt(tmp_path, 20, complete=False)

        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        _mock_dcp_load(monkeypatch)

        step, tokens, _ = mgr.load(path=str(incomplete), exact_resume=True)

        assert step == 10, "auto-resume did not fall back to the newest COMPLETE checkpoint"
        assert tokens == 1000

    def test_explicit_load_path_still_fails_loudly(self, tmp_path, monkeypatch):
        """A user-named checkpoint is honored as-is, broken or not.

        The fallback is for auto-resume only. When ``checkpoint.load_path`` is
        set the caller asked for that directory by name, so a missing DCP
        ``.metadata`` must surface rather than being silently substituted.
        """

        self._build_ckpt(tmp_path, 10, complete=True)
        incomplete = self._build_ckpt(tmp_path, 20, complete=False)

        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        mgr.config.load_path = str(incomplete)
        _mock_dcp_load(monkeypatch)

        step, tokens, _ = mgr.load(path=str(incomplete))

        assert step == 20, "explicit load_path was not honored as-is"
        assert tokens == 2000

    def test_a_requeued_warm_start_falls_back_like_any_resume(self, tmp_path, monkeypatch):
        """A run started from ``load_path`` resumes its own checkpoints, and falls back off them.

        Requeued, it auto-resumes from ``checkpoint.dir`` with ``load_path`` still set.
        """
        warm_start = self._build_ckpt(tmp_path / "pretrained", 5, complete=True)
        run = tmp_path / "run"
        self._build_ckpt(run, 10, complete=True)
        incomplete = self._build_ckpt(run, 20, complete=False)

        mgr = self._mgr(run, AsyncCheckpointMode.async_pinned)
        mgr.config.load_path = str(warm_start)
        _mock_dcp_load(monkeypatch)

        step, tokens, _ = mgr.load(path=str(incomplete), exact_resume=True)

        assert (step, tokens) == (10, 1000), "the requeued warm start did not fall back"

    def test_a_named_checkpoint_elsewhere_is_loaded_as_named(self, tmp_path, monkeypatch):
        """A load that names a checkpoint outside ``checkpoint.dir`` never gets one from it."""
        run = tmp_path / "run"
        self._build_ckpt(run, 200, complete=True)
        self._build_ckpt(tmp_path / "other", 5, complete=True)
        requested = self._build_ckpt(tmp_path / "other", 999, complete=False)

        mgr = self._mgr(run, AsyncCheckpointMode.async_pinned)
        _mock_dcp_load(monkeypatch)

        step, tokens, _ = mgr.load(path=str(requested))

        assert (step, tokens) == (999, 99900), "the named checkpoint was swapped for another"

    def test_an_exact_resume_falls_back_only_beside_its_checkpoint(self, tmp_path, monkeypatch):
        """The fallback is the newest complete step next to the one requested, not in ``dir``."""
        run = tmp_path / "run"
        self._build_ckpt(run, 300, complete=True)
        other = tmp_path / "other"
        self._build_ckpt(other, 10, complete=True)
        incomplete = self._build_ckpt(other, 20, complete=False)

        mgr = self._mgr(run, AsyncCheckpointMode.async_pinned)
        _mock_dcp_load(monkeypatch)

        step, tokens, _ = mgr.load(path=str(incomplete), exact_resume=True)

        assert (step, tokens) == (10, 1000), "the fallback came from another directory"

    def test_missing_load_path_raises(self, tmp_path):
        """A typo'd or moved ``load_path`` must not silently train from scratch."""
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        mgr.config.load_path = str(tmp_path / "does_not_exist" / "step_100")

        with pytest.raises(FileNotFoundError, match="does_not_exist"):
            mgr.load()

    def test_missing_explicit_path_raises(self, tmp_path):
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)

        with pytest.raises(FileNotFoundError, match="nope"):
            mgr.load(path=str(tmp_path / "nope"))

    def test_empty_dir_without_load_path_starts_from_scratch(self, tmp_path):
        """Auto-resume from an empty checkpoint dir stays silent."""
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)

        assert mgr.load() == (0, 0, {})

    def test_complete_checkpoint_resumes_unchanged(self, tmp_path, monkeypatch):
        """Regression guard: a durable checkpoint is never redirected."""

        self._build_ckpt(tmp_path, 10, complete=True)
        newest = self._build_ckpt(tmp_path, 20, complete=True)

        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        _mock_dcp_load(monkeypatch)

        step, tokens, _ = mgr.load(path=str(newest))

        assert step == 20
        assert tokens == 2000

    def test_resume_no_fallback_when_dcp_excluded(self, tmp_path, monkeypatch):
        self._build_ckpt(tmp_path, 10, complete=True)
        incomplete = self._build_ckpt(tmp_path, 20, complete=False)
        latest = Path(tmp_path) / "latest"
        latest.symlink_to(incomplete.name)

        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        _mock_dcp_load(monkeypatch)

        step, tokens, _ = mgr.load(exclude_keys=["model", "optimizer"])
        assert step == 20
        assert tokens == 2000

    def test_cleanup_never_deletes_latest_or_in_flight(self, tmp_path, pruned_dirs):
        """Step 6 is newest, so only the latest and in-flight protections keep steps 3 and 5."""
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        mgr.config.keep_last_n = 1
        dirs = {s: self._build_ckpt(tmp_path, s, complete=True) for s in (1, 2, 3, 4, 5, 6)}

        latest = Path(tmp_path) / "latest"
        latest.symlink_to(dirs[3].name)
        mgr._pending_finalize = (5, dirs[5])

        mgr._cleanup()

        assert dirs[3].exists(), "cleanup deleted the live `latest` target"
        assert dirs[5].exists(), "cleanup deleted the in-flight pending checkpoint"
        assert pruned_dirs == [dirs[1], dirs[2], dirs[4]]
        assert pruned_dirs.still_present() == []

    @pytest.mark.parametrize("pp_rank", [None, 0], ids=["no_pp", "pp_stage_0"])
    @pytest.mark.parametrize(
        "mode",
        [AsyncCheckpointMode.async_, AsyncCheckpointMode.async_pinned],
        ids=["async", "async_with_pinned_mem"],
    )
    def test_an_async_save_after_a_rewind_keeps_the_directory_it_writes(
        self, tmp_path, monkeypatch, mode, pp_rank
    ):
        """Newer leftovers fill ``keep_last_n``, yet the save in flight keeps its directory.

        Under pipeline parallelism a stage writes into ``step_N/pp<rank>``, and it is
        ``step_N`` itself that retention must spare.
        """
        mgr = self._mgr(tmp_path, mode, pp_rank)
        self._install_async_mock(mgr, monkeypatch)
        for step in (100, 300, 400, 500):
            self._build_ckpt(tmp_path, step, complete=True)
        (Path(tmp_path) / "latest").symlink_to("step_100")

        mgr.save(step=150)
        mgr.save(step=200)
        mgr.wait()

        written = Path(tmp_path) / "step_200"
        shards = written / f"pp{pp_rank}" if pp_rank is not None else written
        assert self._latest_target(tmp_path) == written.resolve()
        assert (shards / ".metadata").exists()
        assert (written / "train_state.pt").exists()
        step, _, _ = mgr.load()
        assert step == 200

    def test_a_saves_directory_is_pruned_once_a_newer_save_is_under_way(
        self, tmp_path, monkeypatch
    ):
        """Only the latest save is spared as in flight; older ones fall to ``keep_last_n``."""
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_)
        mgr.config.keep_last_n = 1
        self._install_async_mock(mgr, monkeypatch)

        for step in (1, 2, 3):
            mgr.save(step=step)
        mgr.wait()

        assert sorted(p.name for p in Path(tmp_path).glob("step_*")) == ["step_3"]
        assert self._latest_target(tmp_path) == (Path(tmp_path) / "step_3").resolve()

    @staticmethod
    def _record_agreements(monkeypatch) -> list[object]:
        """Run the manager's status agreement as a one-rank all-reduce, recording each one.

        ``save()`` also gathers every rank's loader/RNG payload, over the same
        one-rank world.
        """
        groups: list[object] = []
        _fake_gather_of_one(monkeypatch)
        monkeypatch.setattr("kempnerforge.checkpoint.manager.dist.is_initialized", lambda: True)
        monkeypatch.setattr("kempnerforge.checkpoint.manager.dist.get_rank", lambda group=None: 0)
        monkeypatch.setattr(
            "kempnerforge.checkpoint.manager.dist.get_world_size", lambda group=None: 1
        )
        monkeypatch.setattr(
            "kempnerforge.checkpoint.manager.dist.all_reduce",
            lambda flags, group=None: groups.append(group),
        )
        return groups

    def test_save_agrees_when_distributed(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        mgr = self._mgr(tmp_path, AsyncCheckpointMode.disabled)
        monkeypatch.setattr(mgr._async_ckpt, "save", MagicMock())
        agreements = self._record_agreements(monkeypatch)
        mgr.save(step=1)
        assert agreements, "save() did not agree with the other ranks when distributed"

    def test_wait_and_flush_drain_and_agree_when_distributed(self, tmp_path, monkeypatch):
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        agreements = self._record_agreements(monkeypatch)
        mgr.wait()
        mgr.flush_pending_save()
        assert len(agreements) == 2

    def test_a_checkpoint_every_stage_saved_is_kept(self, tmp_path):
        from kempnerforge.checkpoint.manager import CheckpointManager

        self._build_ckpt(tmp_path, 9, complete=True)
        kept = self._build_ckpt(tmp_path, 5, complete=True)
        assert CheckpointManager._newest_saved_beside(kept) == kept

    def test_a_torn_checkpoint_with_nothing_complete_beside_it_is_kept(self, tmp_path):
        from kempnerforge.checkpoint.manager import CheckpointManager

        self._build_ckpt(tmp_path, 1, complete=False)
        incomplete = self._build_ckpt(tmp_path, 2, complete=False)
        assert CheckpointManager._newest_saved_beside(incomplete) == incomplete

    def test_the_newest_step_every_stage_saved_replaces_a_torn_one(self, tmp_path):
        """Other names, files and a step one stage did not save are passed over."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        self._build_ckpt(tmp_path, 3, complete=True)
        self._build_ckpt(tmp_path, 12, complete=True)
        torn = self._build_ckpt(tmp_path, 40, complete=False)
        one_stage = self._build_ckpt(tmp_path, 30, complete=False)
        for stage in ("pp0", "pp1"):
            (one_stage / stage).mkdir()
        (one_stage / "pp0" / ".metadata").write_text("ok")
        for name in ("step_abc", "other"):
            (tmp_path / name).mkdir()
            (tmp_path / name / ".metadata").write_text("ok")
        (tmp_path / "step_50").write_text("not a directory")
        assert CheckpointManager._newest_saved_beside(torn) == tmp_path / "step_12"

    @pytest.mark.parametrize("lost", ["train_state.pt", "metadata.json"])
    def test_a_step_that_lost_a_file_of_its_train_state_is_passed_over(self, tmp_path, lost):
        """The fallback counts a checkpoint as saved by the rule auto-resume applies, so a step
        whose shards hold optimizer state needs ``train_state.pt`` and ``metadata.json``."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        self._build_ckpt(tmp_path, 5, complete=True)
        stepped = self._build_ckpt(tmp_path, 10, complete=False)
        state = {"model": {"w": torch.zeros(2)}, "optimizer": {"state": {"w": torch.ones(2)}}}
        dcp.save(state, checkpoint_id=str(stepped))
        (stepped / lost).unlink()
        torn = self._build_ckpt(tmp_path, 20, complete=False)

        assert CheckpointManager._newest_saved_beside(torn) == tmp_path / "step_5"
        assert CheckpointManager._newest_saved_beside(stepped) == tmp_path / "step_5"

    def test_an_exact_resume_falls_back_past_a_step_that_lost_its_train_state(
        self, tmp_path, monkeypatch
    ):
        """Resolved, then without ``train_state.pt``: the load resumes the step auto-resume
        would now choose, instead of refusing the one it was given."""
        self._build_ckpt(tmp_path, 5, complete=True)
        stepped = self._build_ckpt(tmp_path, 10, complete=True)
        (stepped / "train_state.pt").unlink()

        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        _mock_dcp_load(monkeypatch)

        assert mgr.load(path=str(stepped), exact_resume=True)[:2] == (5, 500)

    def test_an_exact_resume_without_shards_takes_its_checkpoint(self, tmp_path, monkeypatch):
        """A resume that reads only the train state needs no shards, so it does not fall back."""
        self._build_ckpt(tmp_path, 10, complete=True)
        incomplete = self._build_ckpt(tmp_path, 20, complete=False)

        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        _mock_dcp_load(monkeypatch)

        loaded = mgr.load(
            path=str(incomplete), exclude_keys=["model", "optimizer"], exact_resume=True
        )
        assert loaded[:2] == (20, 2000)

    def test_a_named_symlink_is_loaded_at_the_target_rank_0_resolved(self, tmp_path, monkeypatch):
        """A checkpoint.load_path that is a link loads the directory it named when rank 0
        resolved it, even if the link moves before the files are read."""
        self._build_ckpt(tmp_path, 5, complete=True)
        moved_to = self._build_ckpt(tmp_path, 6, complete=True)
        link = Path(tmp_path) / "pick"
        link.symlink_to("step_5")

        mgr = self._mgr(tmp_path / "new_run", AsyncCheckpointMode.async_pinned)
        mgr.config.load_path = str(link)
        _mock_dcp_load(monkeypatch)
        agreed = mgr._agreed_load_dir

        def agree_then_move(path, fall_back):
            chosen = agreed(path, fall_back)
            link.unlink()
            link.symlink_to(moved_to.name)
            return chosen

        monkeypatch.setattr(mgr, "_agreed_load_dir", agree_then_move)
        assert mgr.load()[:2] == (5, 500)

    def test_a_fallback_that_is_a_link_is_loaded_at_its_target(self, tmp_path, monkeypatch):
        """An exact resume falls back to the directory a step_N link pointed to when rank 0
        resolved it, even if the link moves before the files are read."""
        self._build_ckpt(tmp_path / "external", 5, complete=True)
        moved_to = self._build_ckpt(tmp_path / "external", 6, complete=True)
        incomplete = self._build_ckpt(tmp_path, 20, complete=False)
        link = Path(tmp_path) / "step_10"
        link.symlink_to(Path("external") / "step_5")

        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        _mock_dcp_load(monkeypatch)
        agreed = mgr._agreed_load_dir

        def agree_then_move(path, fall_back):
            chosen = agreed(path, fall_back)
            link.unlink()
            link.symlink_to(Path("external") / moved_to.name)
            return chosen

        monkeypatch.setattr(mgr, "_agreed_load_dir", agree_then_move)
        assert mgr.load(path=str(incomplete), exact_resume=True)[:2] == (5, 500)

    def test_a_load_that_is_not_a_resume_takes_latest_as_is(self, tmp_path, monkeypatch):
        """Without ``exact_resume`` the checkpoint ``latest`` names loads, torn or not."""
        self._build_ckpt(tmp_path, 10, complete=True)
        incomplete = self._build_ckpt(tmp_path, 20, complete=False)
        (Path(tmp_path) / "latest").symlink_to(incomplete.name)

        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_pinned)
        _mock_dcp_load(monkeypatch)

        assert mgr.load()[:2] == (20, 2000)


def _no_space(*args: object, **kwargs: object) -> None:
    raise OSError(28, "No space left on device")


TIMED_OUT = "Timed out waiting 5000ms for recv operation to complete"


class TestAFailedSaveCommitsNothing:
    """A part of a save that raises reaches the caller, and that save is never committed."""

    @staticmethod
    def _mgr(tmp_path, mode):
        from kempnerforge.checkpoint.manager import CheckpointManager

        model = torch.nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        return CheckpointManager(CheckpointConfig(dir=str(tmp_path), async_mode=mode), model, opt)

    @staticmethod
    def _flushes(monkeypatch, failure: BaseException | None = None) -> list[str]:
        """Make each ``dcp.async_save`` a flush that has ended: the first failed with
        ``failure`` if given, and every other one succeeded.

        Returns the checkpoint ids the saves were dispatched to.
        """
        dispatched: list[str] = []

        def async_save(state_dict, checkpoint_id, process_group=None):
            dispatched.append(checkpoint_id)
            flush: Future[None] = Future()
            if failure is None or len(dispatched) > 1:
                flush.set_result(None)
            else:
                flush.set_exception(failure)
            return flush

        monkeypatch.setattr("kempnerforge.checkpoint.async_save.dcp.async_save", async_save)
        return dispatched

    @staticmethod
    def _no_space_for(monkeypatch, name: str) -> None:
        """Make ``Path.mkdir`` of a directory called ``name`` fail as on a full disk."""
        mkdir = Path.mkdir

        def mkdir_but(path: Path, *args: object, **kwargs: object) -> None:
            if path.name == name:
                _no_space()
            mkdir(path, *args, **kwargs)

        monkeypatch.setattr(Path, "mkdir", mkdir_but)

    def test_a_failed_shard_write_skips_the_train_state(self, tmp_path, monkeypatch):
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.disabled)
        monkeypatch.setattr(mgr._async_ckpt, "save", _no_space)
        with pytest.raises(OSError, match="No space left"):
            mgr.save(step=1)
        assert not (tmp_path / "step_1" / "train_state.pt").exists()
        assert not (tmp_path / "latest").exists()

    def test_a_dcp_failure_is_reported_to_the_other_ranks(self, tmp_path, monkeypatch):
        """DCP's ``CheckpointException``, a ``BaseException``, still reaches the agreement that
        ends the save, after the one before the write found no failure."""
        failure = dcp.CheckpointException("write failed", {})

        def write(*args, **kwargs):
            raise failure

        mgr = self._mgr(tmp_path, AsyncCheckpointMode.disabled)
        monkeypatch.setattr(mgr._async_ckpt, "save", write)
        reported: list[list] = []
        _fake_gather_of_one(monkeypatch)
        monkeypatch.setattr("kempnerforge.checkpoint.manager.dist.is_initialized", lambda: True)
        monkeypatch.setattr("kempnerforge.checkpoint.manager.dist.get_rank", lambda group=None: 0)
        monkeypatch.setattr(
            "kempnerforge.checkpoint.manager.dist.get_world_size", lambda group=None: 1
        )
        monkeypatch.setattr(
            "kempnerforge.checkpoint.manager.dist.all_reduce",
            lambda flags, group=None: reported.append(flags.tolist()),
        )
        with pytest.raises(dcp.CheckpointException) as raised:
            mgr.save(step=1)
        assert raised.value is failure
        assert reported == [[[0], [0]], [1]]

    @pytest.mark.parametrize(
        "mode", [AsyncCheckpointMode.disabled, AsyncCheckpointMode.async_], ids=str
    )
    def test_a_failed_metadata_write_commits_nothing(self, tmp_path, monkeypatch, mode):
        mgr = self._mgr(tmp_path, mode)
        monkeypatch.setattr(mgr._async_ckpt, "save", lambda *a, **k: None)
        monkeypatch.setattr(mgr._async_ckpt, "wait", lambda: None)
        monkeypatch.setattr("kempnerforge.checkpoint.manager._replace_file", _no_space)
        with pytest.raises(OSError, match="No space left"):
            mgr.save(step=1)
        mgr.wait()
        assert not (tmp_path / "latest").exists()

    def test_a_failed_commit_raises(self, tmp_path, monkeypatch):
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.disabled)
        monkeypatch.setattr(mgr._async_ckpt, "save", lambda *a, **k: None)
        monkeypatch.setattr(mgr, "_commit_latest", _no_space)
        with pytest.raises(OSError, match="No space left"):
            mgr.save(step=1)

    @pytest.mark.parametrize("drain", ["wait", "flush_pending_save"])
    def test_a_failed_flush_raises_and_commits_nothing(self, tmp_path, monkeypatch, drain):
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_)
        monkeypatch.setattr(mgr._async_ckpt, "save", lambda *a, **k: None)
        mgr.save(step=1)
        monkeypatch.setattr(mgr._async_ckpt, "wait", _no_space)
        with pytest.raises(OSError, match="No space left"):
            getattr(mgr, drain)()
        assert mgr._pending_finalize is None
        assert not (tmp_path / "latest").exists()

    def test_a_flush_that_failed_before_the_next_save_commits_nothing(self, tmp_path, monkeypatch):
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_)
        dispatched = self._flushes(monkeypatch, OSError(28, "No space left on device"))
        mgr.save(step=1)
        with pytest.raises(OSError, match="No space left"):
            mgr.save(step=2)
        assert dispatched == [str(tmp_path / "step_1")]
        assert mgr._pending_finalize is None
        assert not (tmp_path / "latest").exists()
        assert not (tmp_path / "step_2" / "train_state.pt").exists()

    def test_a_save_that_fails_to_dispatch_still_commits_the_one_before(
        self, tmp_path, monkeypatch
    ):
        """Staging step 2 fails after step 1's flush ended: only step 2 is dropped."""
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_)
        self._flushes(monkeypatch)
        mgr.save(step=1)
        monkeypatch.setattr("kempnerforge.checkpoint.async_save.dcp.async_save", _no_space)
        with pytest.raises(OSError, match="No space left"):
            mgr.save(step=2)
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_1").resolve()
        assert not (tmp_path / "step_2" / "train_state.pt").exists()
        mgr.wait()
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_1").resolve()

    def test_a_failed_flush_raises_once_and_the_next_save_commits(self, tmp_path, monkeypatch):
        """Step 1's flush fails: ``save(2)`` raises it and logs nothing, and step 3 is then
        written and committed. ``latest`` never names step 1."""
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_)
        dispatched = self._flushes(monkeypatch, OSError(28, "No space left on device"))
        mgr.save(step=1)

        def save_step_2() -> None:
            with pytest.raises(OSError, match="No space left"):
                mgr.save(step=2)

        _, warned = _manager_warnings(save_step_2)
        assert warned == []
        mgr.save(step=3)
        assert not (tmp_path / "latest").exists()
        mgr.wait()
        assert dispatched == [str(tmp_path / "step_1"), str(tmp_path / "step_3")]
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_3").resolve()
        assert not mgr.has_pending_save

    def test_a_wait_interrupted_after_a_failed_flush_commits_nothing(self, tmp_path, monkeypatch):
        """An interrupt lands in ``wait()`` once step 1's flush has failed: the save stays
        pending, the next ``wait()`` raises the flush's error, and ``latest`` never names
        step 1. Step 2 is then written and committed."""
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_)
        dispatched = self._flushes(monkeypatch, OSError(28, "No space left on device"))
        mgr.save(step=1)
        _interrupt_first_result(monkeypatch, mgr._async_ckpt._pending_future)
        with pytest.raises(KeyboardInterrupt):
            mgr.wait()
        assert mgr.has_pending_save
        with pytest.raises(OSError, match="No space left"):
            mgr.wait()
        assert not (tmp_path / "latest").exists()
        assert not mgr.has_pending_save
        mgr.save(step=2)
        mgr.wait()
        assert dispatched == [str(tmp_path / "step_1"), str(tmp_path / "step_2")]
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_2").resolve()

    @pytest.mark.parametrize("failing", ["mkdir", "state"])
    def test_a_save_that_fails_before_its_write_still_commits_the_one_before(
        self, tmp_path, monkeypatch, failing
    ):
        """Step 2's directory or state cannot be made after step 1's flush ended: step 2 is
        never dispatched, and step 1 is committed, with no warning, before the save raises."""
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_)
        dispatched = self._flushes(monkeypatch)
        mgr.save(step=1)
        if failing == "mkdir":
            self._no_space_for(monkeypatch, "step_2")
        else:
            monkeypatch.setattr("kempnerforge.checkpoint.manager.get_model_state_dict", _no_space)

        def save_step_2() -> None:
            with pytest.raises(OSError, match="No space left"):
                mgr.save(step=2)

        _, warned = _manager_warnings(save_step_2)
        assert warned == []
        assert dispatched == [str(tmp_path / "step_1")]
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_1").resolve()
        assert not mgr.has_pending_save

    @pytest.mark.parametrize("flush_failed", [False, True], ids=["its_part", "its_flush"])
    def test_a_peer_that_fails_before_the_write_stops_this_rank_before_it(
        self, tmp_path, monkeypatch, flush_failed
    ):
        """Rank 1 fails before step 2's write: rank 0 dispatches nothing and raises naming it.

        The same agreement tells rank 0 whether rank 1's flush of step 1 failed too. Step 1
        is committed when only rank 1's part of step 2 failed, and dropped when that flush
        failed, though rank 0's own flush of it ended well.
        """
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_)
        dispatched = self._flushes(monkeypatch)
        _fake_world_of_two(mgr, monkeypatch)
        mgr.save(step=1)

        def rank_one_failed(flags: torch.Tensor, group: object = None) -> None:
            """Rank 1 reports a failure at any agreement, and at the one before the write
            whether its flush of step 1 failed too."""
            if flags.dim() == 1:
                flags[1] = 1
            else:
                flags[0, 1] = 1
                flags[1, 1] = int(flush_failed)

        monkeypatch.setattr("kempnerforge.checkpoint.manager.dist.all_reduce", rank_one_failed)
        with pytest.raises(RuntimeError, match=r"Checkpoint save failed on ranks \[1\]"):
            mgr.save(step=2)
        assert dispatched == [str(tmp_path / "step_1")]
        if flush_failed:
            assert not (tmp_path / "latest").exists()
        else:
            assert (tmp_path / "latest").resolve() == (tmp_path / "step_1").resolve()
        assert not mgr.has_pending_save

    def _save_step_2_as_its_agreement_fails(self, tmp_path, monkeypatch, flush_error=None):
        """Save step 1 as rank 0 of two, then have the all-reduce of the agreement before step
        2's write, the first collective of that save, raise as on a rank that waited in it past
        the group's timeout. ``flush_error`` fails step 1's flush.

        Returns the manager, the checkpoint ids the saves were dispatched to, and the failure.
        """
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_)
        dispatched = self._flushes(monkeypatch, flush_error)
        _fake_world_of_two(mgr, monkeypatch)
        mgr.save(step=1)
        failure = RuntimeError(TIMED_OUT)

        def all_reduce(flags: torch.Tensor, group: object = None) -> None:
            raise failure

        monkeypatch.setattr("kempnerforge.checkpoint.manager.dist.all_reduce", all_reduce)
        return mgr, dispatched, failure

    @pytest.mark.parametrize("failed", ["its_part", "its_flush"])
    def test_a_rank_whose_part_failed_keeps_its_error_when_the_agreement_fails(
        self, tmp_path, monkeypatch, failed
    ):
        """The agreement before step 2's write fails. The rank still raises what its part of
        the save raised, the error creating its step directory or the one its flush of step 1
        ended with, with the all-reduce's failure in a note. Step 2 is never dispatched, and
        step 1 not committed."""
        flush_error = OSError(5, "Input/output error") if failed == "its_flush" else None
        mgr, dispatched, _ = self._save_step_2_as_its_agreement_fails(
            tmp_path, monkeypatch, flush_error
        )
        if failed == "its_part":
            self._no_space_for(monkeypatch, "step_2")
        with pytest.raises(OSError) as raised:
            mgr.save(step=2)
        assert raised.value.errno == (5 if failed == "its_flush" else 28)
        assert raised.value.__notes__ == [
            f"Checkpoint save could not be agreed across ranks: RuntimeError: {TIMED_OUT}"
        ]
        assert dispatched == [str(tmp_path / "step_1")]
        assert not (tmp_path / "latest").exists()

    def test_a_rank_whose_part_succeeded_names_the_save_when_the_agreement_fails(
        self, tmp_path, monkeypatch
    ):
        """The agreement before step 2's write fails on a rank whose part of the save
        succeeded: it raises the all-reduce's failure, with a note naming the save."""
        mgr, dispatched, failure = self._save_step_2_as_its_agreement_fails(tmp_path, monkeypatch)
        with pytest.raises(RuntimeError) as raised:
            mgr.save(step=2)
        assert raised.value is failure
        assert failure.__notes__ == [
            "Checkpoint save succeeded on this rank but could not be agreed across ranks"
        ]
        assert dispatched == [str(tmp_path / "step_1")]

    def test_a_failed_part_after_a_failed_flush_raises_the_part_and_logs_the_flush(
        self, tmp_path, monkeypatch
    ):
        """Step 1's flush and step 2's directory both fail on this rank: ``save(2)`` raises
        the directory's error and logs the flush's, without the userinfo of its URI, so
        neither is lost. Step 1 is dropped, and the flush's error is not raised again: step 3
        is written and committed."""
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_)
        flush_error = OSError(5, "Input/output error writing s3://ckpt:secret@bucket/step_1")
        dispatched = self._flushes(monkeypatch, flush_error)
        mgr.save(step=1)
        self._no_space_for(monkeypatch, "step_2")

        def save_step_2() -> None:
            with pytest.raises(OSError, match="No space left"):
                mgr.save(step=2)

        _, warned = _manager_warnings(save_step_2)
        assert warned == [
            "The previous async checkpoint write also failed on this rank: "
            "OSError: [Errno 5] Input/output error writing s3://bucket/step_1"
        ]
        assert dispatched == [str(tmp_path / "step_1")]
        assert _listing(tmp_path) == ["step_1"]
        assert not mgr.has_pending_save
        mgr.save(step=3)
        mgr.wait()
        assert dispatched == [str(tmp_path / "step_1"), str(tmp_path / "step_3")]
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_3").resolve()

    @pytest.mark.parametrize("failed", ["its_part", "a_peer"])
    def test_a_commit_that_fails_after_a_save_failed_before_its_write_is_logged(
        self, tmp_path, monkeypatch, failed
    ):
        """Step 2 fails before its write, on this rank or on rank 1, after step 1's flush
        ended well, and rank 0's commit of step 1 fails: the save raises its own error and
        logs the commit's, ``latest`` is not written, and no temporary link is left."""
        mgr = self._mgr(tmp_path, AsyncCheckpointMode.async_)
        dispatched = self._flushes(monkeypatch)
        if failed == "a_peer":
            _fake_world_of_two(mgr, monkeypatch)
        mgr.save(step=1)
        if failed == "its_part":
            self._no_space_for(monkeypatch, "step_2")
            raised, match = OSError, "No space left"
        else:

            def rank_one_failed(flags: torch.Tensor, group: object = None) -> None:
                flags[0, 1] = 1

            monkeypatch.setattr("kempnerforge.checkpoint.manager.dist.all_reduce", rank_one_failed)
            raised, match = RuntimeError, r"Checkpoint save failed on ranks \[1\]"
        rename = Path.rename

        def rename_but_latest(path: Path, target: Path) -> Path:
            if path.name.startswith("latest."):
                raise OSError(116, "Stale file handle")
            return rename(path, target)

        monkeypatch.setattr(Path, "rename", rename_but_latest)

        def save_step_2() -> None:
            with pytest.raises(raised, match=match):
                mgr.save(step=2)

        _, warned = _manager_warnings(save_step_2)
        assert warned == [
            "Could not commit the previous checkpoint after a save failed before its write: "
            "OSError: [Errno 116] Stale file handle"
        ]
        assert dispatched == [str(tmp_path / "step_1")]
        assert _listing(tmp_path / "step_1") == ["metadata.json", "train_state.pt"]
        if failed == "its_part":
            assert _listing(tmp_path) == ["step_1"]
        else:
            assert _listing(tmp_path) == ["step_1", "step_2"]
            assert _listing(tmp_path / "step_2") == []
        assert not mgr.has_pending_save

    @pytest.mark.parametrize(
        "mode", [AsyncCheckpointMode.disabled, AsyncCheckpointMode.async_], ids=str
    )
    def test_a_pruning_error_once_latest_moved_fails_nothing(self, tmp_path, monkeypatch, mode):
        """A checkpoint is committed once ``latest`` names it; pruning after that only warns."""
        mgr = self._mgr(tmp_path, mode)
        monkeypatch.setattr(mgr._async_ckpt, "save", lambda *a, **k: None)
        monkeypatch.setattr(mgr, "_cleanup", _no_space)
        warned: list[str] = []
        monkeypatch.setattr(
            "kempnerforge.checkpoint.manager.logger.warning",
            lambda message, *args: warned.append(str(message)),
        )
        mgr.save(step=1)
        mgr.wait()
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_1").resolve()
        assert any("No space left" in message for message in warned), warned


def _held_on_rank_one(rank: int, release: threading.Event):
    """A ``dcp.async_save`` whose write runs on rank 1 until ``release`` is set, and ends at
    once on any other rank."""

    def async_save(state_dict, checkpoint_id, process_group=None):
        written: Future[None] = Future()
        if rank == 1:

            def write() -> None:
                release.wait()
                written.set_result(None)

            threading.Thread(target=write, daemon=True).start()
        else:
            written.set_result(None)
        return written

    return async_save


def _save_past_a_hung_write(rank: int, world: int, port: int, ckpt_dir: str) -> None:
    """Save step 1 while rank 1's write hangs, then step 2: both ranks raise, at once."""
    from datetime import timedelta
    from unittest.mock import patch

    from kempnerforge.checkpoint.async_save import CheckpointWriteTimeout
    from kempnerforge.checkpoint.manager import CheckpointManager

    release = threading.Event()
    config = CheckpointConfig(
        dir=ckpt_dir, async_mode=AsyncCheckpointMode.async_, wait_timeout_sec=1.0
    )
    latest = Path(ckpt_dir) / "latest"
    with gloo_group(rank, world, port, timeout=timedelta(seconds=30)):
        model = torch.nn.Linear(4, 4)
        manager = CheckpointManager(config, model, torch.optim.SGD(model.parameters(), lr=0.1))
        with patch.object(dcp, "async_save", _held_on_rank_one(rank, release)):
            manager.save(step=1)
            if rank == 1:
                raised, match = CheckpointWriteTimeout, "step_1"
            else:
                raised, match = RuntimeError, r"Checkpoint save failed on ranks \[1\]"
            start = time.monotonic()
            with pytest.raises(raised, match=match):
                manager.save(step=2)
            assert time.monotonic() - start < 20
            assert not latest.exists()
            assert manager.has_pending_save == (rank == 1)
            release.set()
            manager.wait()
            assert not manager.has_pending_save
            assert not latest.exists()
            manager.save(step=3)
            manager.wait()
        assert latest.resolve() == (Path(ckpt_dir) / "step_3").resolve()


def _wait_past_a_hung_stage_write(rank: int, world: int, port: int, ckpt_dir: str) -> None:
    """Each rank saves a pipeline stage of its own, and rank 1's write of step 1 hangs: the
    wait raises on both ranks, and step 1 is never committed."""
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from kempnerforge.checkpoint.async_save import CheckpointWriteTimeout
    from kempnerforge.checkpoint.manager import CheckpointManager

    release = threading.Event()
    config = CheckpointConfig(
        dir=ckpt_dir, async_mode=AsyncCheckpointMode.async_, wait_timeout_sec=1.0
    )
    latest = Path(ckpt_dir) / "latest"
    with gloo_group(rank, world, port, timeout=timedelta(seconds=30)):
        stages = [dist.new_group([r], backend="gloo") for r in range(world)]
        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        manager = CheckpointManager(
            config, model, optimizer, process_group=stages[rank], pp_rank=rank, pp_size=world
        )
        with patch.object(dcp, "async_save", _held_on_rank_one(rank, release)):
            manager.save(step=1)
            if rank == 1:
                stage = Path(ckpt_dir) / "step_1" / "pp1"
                raised, match = CheckpointWriteTimeout, re.escape(f"write of {stage} did not end")
            else:
                raised, match = RuntimeError, r"Checkpoint save failed on ranks \[1\]"
            with pytest.raises(raised, match=match):
                manager.wait()
            assert not latest.exists()
            release.set()
            manager.wait()
            assert not latest.exists()
            manager.save(step=3)
            manager.wait()
        assert latest.resolve() == (Path(ckpt_dir) / "step_3").resolve()


class TestWaitTimeout:
    """``checkpoint.wait_timeout_sec`` bounds each wait for an async write.

    A write still running when the wait runs out raises ``CheckpointWriteTimeout``, naming
    its checkpoint, instead of blocking the run with no error. The save stays pending, so
    no second write starts while it runs, and ``latest`` never names a step whose write did
    not finish.
    """

    @pytest.fixture
    def held(self, monkeypatch):
        """Make each ``dcp.async_save`` a write that runs on a thread until the event is set.

        Yields the event and the checkpoint ids the saves were dispatched to.
        """
        release = threading.Event()
        dispatched: list[str] = []

        def async_save(state_dict, checkpoint_id, process_group=None):
            dispatched.append(checkpoint_id)
            written: Future[None] = Future()

            def write() -> None:
                release.wait()
                written.set_result(None)

            threading.Thread(target=write, daemon=True).start()
            return written

        monkeypatch.setattr("kempnerforge.checkpoint.async_save.dcp.async_save", async_save)
        yield release, dispatched
        release.set()

    @staticmethod
    def _mgr(tmp_path, wait_timeout_sec):
        from kempnerforge.checkpoint.manager import CheckpointManager

        model = torch.nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        config = CheckpointConfig(
            dir=str(tmp_path),
            async_mode=AsyncCheckpointMode.async_,
            wait_timeout_sec=wait_timeout_sec,
        )
        return CheckpointManager(config, model, opt)

    def test_a_wait_that_runs_out_names_the_write_and_keeps_it_pending(self, held, tmp_path):
        """The wait raises after about the timeout, naming the checkpoint, the timeout and
        the writer thread still running; once the write ends, the next wait drains it. The
        error is imported from the package, which exports it."""
        from kempnerforge.checkpoint import CheckpointWriteTimeout

        release, _ = held
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_, wait_timeout_sec=0.5)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_7"))
        start = time.monotonic()
        with pytest.raises(CheckpointWriteTimeout) as raised:
            ckpt.wait()
        assert 0.4 < time.monotonic() - start < 30
        assert isinstance(raised.value, TimeoutError)
        message = str(raised.value)
        assert f"write of {tmp_path / 'step_7'} did not end" in message
        assert "within checkpoint.wait_timeout_sec=0.5 s" in message
        assert "writer thread is still running" in message
        assert ckpt.is_pending and ckpt.is_flushing
        release.set()
        ckpt.wait()
        assert not ckpt.is_pending

    def test_a_save_behind_a_write_that_runs_out_dispatches_nothing(self, held, tmp_path):
        """No second write starts while the first is still running."""
        from kempnerforge.checkpoint.async_save import CheckpointWriteTimeout

        release, dispatched = held
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_, wait_timeout_sec=0.2)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        with pytest.raises(CheckpointWriteTimeout, match="step_1"):
            ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_2"))
        assert dispatched == [str(tmp_path / "step_1")]
        assert ckpt.is_pending
        release.set()
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_2"))
        ckpt.wait()
        assert dispatched == [str(tmp_path / "step_1"), str(tmp_path / "step_2")]
        assert not ckpt.is_pending

    def test_without_a_timeout_a_wait_lasts_as_long_as_the_write(self, monkeypatch, tmp_path):
        """Unset, the wait passes no timeout and returns once the write ends, as before."""
        from unittest.mock import MagicMock

        written: Future[None] = Future()
        result = written.result
        timeouts: list[float | None] = []

        def recorded(timeout: float | None = None) -> object:
            timeouts.append(timeout)
            return result(timeout)

        monkeypatch.setattr(written, "result", recorded)
        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.dcp.async_save", MagicMock(return_value=written)
        )
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        threading.Timer(0.3, written.set_result, args=(None,)).start()
        ckpt.wait()
        assert written.done() and timeouts == [None]
        assert not ckpt.is_pending

    def test_a_timeout_error_the_write_raised_is_its_own_error(self, monkeypatch, tmp_path):
        """A write that ends with a ``TimeoutError`` raises it as is, once, like any error."""
        from unittest.mock import MagicMock

        from kempnerforge.checkpoint.async_save import CheckpointWriteTimeout

        failed: Future[None] = Future()
        failed.set_exception(TimeoutError("object store request timed out"))
        monkeypatch.setattr(
            "kempnerforge.checkpoint.async_save.dcp.async_save", MagicMock(return_value=failed)
        )
        ckpt = AsyncCheckpointer(mode=AsyncCheckpointMode.async_, wait_timeout_sec=5.0)
        ckpt.save({"model": {}}, checkpoint_id=str(tmp_path / "step_1"))
        with pytest.raises(TimeoutError, match="object store request timed out") as raised:
            ckpt.wait()
        assert not isinstance(raised.value, CheckpointWriteTimeout)
        assert not ckpt.is_pending
        ckpt.wait()

    @pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf])
    def test_the_timeout_must_be_a_positive_finite_number(self, value):
        with pytest.raises(ValueError, match="wait_timeout_sec must be a finite number"):
            AsyncCheckpointer(mode=AsyncCheckpointMode.async_, wait_timeout_sec=value)

    def test_a_save_behind_a_hung_write_raises_and_commits_nothing(self, held, tmp_path):
        """``save()`` raises instead of blocking, writes nothing of its own step, and never
        commits the hung step, even once its write ends; the next save commits as usual."""
        from kempnerforge.checkpoint.async_save import CheckpointWriteTimeout

        release, dispatched = held
        mgr = self._mgr(tmp_path, 0.5)
        mgr.save(step=1)
        start = time.monotonic()
        with pytest.raises(CheckpointWriteTimeout, match="step_1"):
            mgr.save(step=2)
        assert time.monotonic() - start < 30
        assert dispatched == [str(tmp_path / "step_1")]
        assert not (tmp_path / "latest").exists()
        assert not (tmp_path / "step_2" / "train_state.pt").exists()
        assert mgr.has_pending_save and mgr.flushing
        release.set()
        mgr.wait()
        assert not mgr.has_pending_save
        assert not (tmp_path / "latest").exists()
        mgr.save(step=3)
        mgr.wait()
        assert dispatched == [str(tmp_path / "step_1"), str(tmp_path / "step_3")]
        assert (tmp_path / "latest").resolve() == (tmp_path / "step_3").resolve()

    @pytest.mark.parametrize("drain", ["wait", "flush_pending_save"])
    def test_a_drain_that_runs_out_raises_and_commits_nothing(self, held, tmp_path, drain):
        from kempnerforge.checkpoint.async_save import CheckpointWriteTimeout

        release, _ = held
        mgr = self._mgr(tmp_path, 0.5)
        mgr.save(step=1)
        with pytest.raises(CheckpointWriteTimeout, match="step_1"):
            getattr(mgr, drain)()
        assert not (tmp_path / "latest").exists()
        assert mgr.has_pending_save and mgr.flushing
        release.set()
        mgr.wait()
        assert not mgr.has_pending_save
        assert not (tmp_path / "latest").exists()

    def test_every_rank_raises_when_a_peers_write_runs_out(self, tmp_path):
        """The agreement after the wait carries the timeout to the other rank, which raises
        naming it rather than waiting; both stay in step for the next wait and save."""
        spawn(_save_past_a_hung_write, 2, str(tmp_path))

    def test_a_hung_stage_write_fails_every_stage_and_commits_nothing(self, tmp_path):
        """Under PP the error names the stage directory, ``step_N/ppK``, and the stage
        agreement in ``wait()`` makes every rank raise before rank 0 can commit."""
        spawn(_wait_past_a_hung_stage_write, 2, str(tmp_path))


class TestDurableTrainState:
    """``train_state.pt`` is replaced through a synced temp file, and the directories are synced.

    A kill while ``train_state.pt`` is written leaves the file it replaces whole, and a crash
    after a save keeps the names it renamed into place (#319).
    """

    def test_a_resave_killed_inside_torch_save_leaves_a_checkpoint_that_loads(
        self, tmp_path, monkeypatch
    ):
        """A save of step 10 again is killed while it writes ``train_state.pt``.

        The kill leaves the first half of the file it was writing. Written in place, that half
        is what ``latest`` names, and every resume fails to unpickle it.
        """
        from kempnerforge.checkpoint.manager import CheckpointManager

        config = CheckpointConfig(dir=str(tmp_path))
        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model(torch.randn(2, 4)).sum().backward()
        optimizer.step()
        mgr = CheckpointManager(config, model, optimizer)
        mgr.save(step=10, tokens_seen=40)
        step_dir = tmp_path / "step_10"
        saved = (step_dir / "train_state.pt").read_bytes()
        save = torch.save

        def killed_mid_write(obj, f, *args, **kwargs):
            if not (isinstance(obj, dict) and "tokens_seen" in obj):
                return save(obj, f, *args, **kwargs)
            if isinstance(f, (str, os.PathLike)):
                Path(f).write_bytes(saved[: len(saved) // 2])
            else:
                f.write(saved[: len(saved) // 2])
            raise KeyboardInterrupt

        with monkeypatch.context() as m:
            m.setattr(torch, "save", killed_mid_write)
            with pytest.raises(KeyboardInterrupt):
                mgr.save(step=10, tokens_seen=40)

        assert (step_dir / "train_state.pt").read_bytes() == saved
        assert [name for name in _listing(step_dir) if name.endswith(".tmp")] == []
        restored = torch.nn.Linear(4, 4)
        loader = CheckpointManager(config, restored, torch.optim.AdamW(restored.parameters()))
        step, tokens_seen, _ = loader.load()
        assert (step, tokens_seen) == (10, 40)
        assert torch.equal(restored.weight, model.weight)

    @staticmethod
    def _syncs_and_renames(monkeypatch) -> list[tuple[str, object]]:
        """Record each fsync by the inode it syncs, and each replace and rename by the target."""
        events: list[tuple[str, object]] = []
        fsync, replace, rename = os.fsync, os.replace, os.rename

        def synced(fd):
            events.append(("fsync", os.fstat(fd).st_ino))
            fsync(fd)

        def replaced(src, dst):
            replace(src, dst)
            events.append(("replace", Path(dst).name))

        def renamed(src, dst):
            rename(src, dst)
            events.append(("rename", Path(dst).name))

        monkeypatch.setattr(os, "fsync", synced)
        monkeypatch.setattr(os, "replace", replaced)
        monkeypatch.setattr(os, "rename", renamed)
        return events

    def test_a_save_syncs_each_file_before_its_rename_and_the_step_before_latest_moves(
        self, tmp_path, monkeypatch
    ):
        """The fsyncs, replaces and renames of a synchronous save, in order.

        Each file is synced before it replaces the old one. The step directory is synced once
        both are in place, before ``latest`` moves to it, and the checkpoint directory that holds
        ``latest`` after.
        """
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        events = self._syncs_and_renames(monkeypatch)
        mgr.save(step=1)

        step_dir = tmp_path / "step_1"
        names = {
            (step_dir / "train_state.pt").stat().st_ino: "train_state.pt",
            (step_dir / "metadata.json").stat().st_ino: "metadata.json",
            step_dir.stat().st_ino: "step_1",
            tmp_path.stat().st_ino: "checkpoint.dir",
        }
        assert [(kind, names.get(what, what)) for kind, what in events] == [
            ("fsync", "train_state.pt"),
            ("replace", "train_state.pt"),
            ("fsync", "metadata.json"),
            ("replace", "metadata.json"),
            ("fsync", "step_1"),
            ("rename", "latest"),
            ("fsync", "checkpoint.dir"),
        ]

    def test_a_save_syncs_each_stage_directory_before_latest_moves(self, tmp_path, monkeypatch):
        """Under pipeline parallelism each stage's shards and ``.metadata`` are in a ``pp{k}``
        of the step, and both stage directories are synced before ``latest`` names the step."""
        for k in (0, 1):
            (tmp_path / "step_1" / f"pp{k}").mkdir(parents=True)
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        events = self._syncs_and_renames(monkeypatch)
        mgr.save(step=1)

        stages = {(tmp_path / "step_1" / f"pp{k}").stat().st_ino for k in (0, 1)}
        before = events[: events.index(("rename", "latest"))]
        assert stages <= {what for kind, what in before if kind == "fsync"}

    def test_an_amend_syncs_the_step_directory_after_its_rename(self, tmp_path, monkeypatch):
        """A registrar's amend of a committed ``metadata.json`` survives a crash as well."""
        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        registrar = _Registrar()
        mgr.set_tracking_source(lambda: [dict(TestSaveTrackingSidecar.MLFLOW)])
        mgr.set_checkpoint_registrar(registrar)
        mgr.save(step=1)
        events = self._syncs_and_renames(monkeypatch)
        registrar.records[0]("mlflow", {"model_id": "m-1"})

        step_dir = tmp_path / "step_1"
        names = {
            (step_dir / "metadata.json").stat().st_ino: "metadata.json",
            step_dir.stat().st_ino: "step_1",
        }
        assert [(kind, names.get(what, what)) for kind, what in events] == [
            ("fsync", "metadata.json"),
            ("replace", "metadata.json"),
            ("fsync", "step_1"),
        ]
        sidecar = json.loads((step_dir / "metadata.json").read_text())
        assert sidecar["tracking"][0]["model_id"] == "m-1"

    @pytest.mark.parametrize(("code", "level"), [("EINVAL", "debug"), ("EIO", "warning")])
    def test_a_directory_that_cannot_be_synced_fails_no_save(
        self, tmp_path, monkeypatch, code, level
    ):
        """A directory sync is best effort: a filesystem that refuses one, as some answer with
        ``EINVAL``, is logged at debug level, any other error as a warning, and the save
        commits either way. A save without pipeline parallelism syncs two directories: the
        step's before ``latest`` moves, and the one that holds ``latest`` after."""
        import errno

        from kempnerforge.checkpoint import manager as mgr_mod

        mgr = _make_mock_mgr(tmp_path, monkeypatch)
        fsync = os.fsync
        refused: list[str] = []

        def no_directories(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                refused.append(code)
                raise OSError(getattr(errno, code), os.strerror(getattr(errno, code)))
            fsync(fd)

        logged: dict[str, list[str]] = {"debug": [], "warning": []}
        for name, seen in logged.items():
            monkeypatch.setattr(mgr_mod.logger, name, lambda msg, *a, seen=seen: seen.append(msg))
        monkeypatch.setattr(os, "fsync", no_directories)
        mgr.save(step=1)

        assert os.readlink(tmp_path / "latest") == "step_1"
        assert len(refused) == 2
        synced = [m for m in logged[level] if m.startswith("Could not fsync directory")]
        assert len(synced) == 2, logged
        other = "warning" if level == "debug" else "debug"
        assert [m for m in logged[other] if "fsync" in m] == []


class TestSyncBarrierGroup:
    """save()'s end barrier must run on a dedicated gloo group, not the
    default process group that DCP's async-save background thread uses.

    Sharing that group across the main thread (barrier) and DCP's executor
    thread (all_gather / reduce_scatter) interleaves two collectives on one
    communicator and deadlocks under tight async saves.
    """

    def _mgr(self, tmp_path):
        from kempnerforge.checkpoint.manager import CheckpointManager

        model = torch.nn.Linear(4, 4)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        return CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt)

    def test_sync_group_none_when_not_distributed(self, tmp_path):
        mgr = self._mgr(tmp_path)
        assert mgr._sync_group is None

    def test_agree_without_a_process_group_raises_only_its_own_error(self, tmp_path):
        mgr = self._mgr(tmp_path)
        mgr.agree(None)
        with pytest.raises(OSError, match="No space left"):
            mgr.agree(OSError(28, "No space left on device"))

    def test_init_creates_dedicated_gloo_group(self, tmp_path, monkeypatch):
        import kempnerforge.checkpoint.manager as mgr_mod

        calls = {}

        def fake_new_group(backend=None):
            calls["backend"] = backend
            return "SENTINEL_GLOO_GROUP"

        monkeypatch.setattr(mgr_mod.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(mgr_mod.dist, "new_group", fake_new_group)
        monkeypatch.setattr(mgr_mod.dist, "get_rank", lambda: 0)
        monkeypatch.setattr(mgr_mod.dist, "get_world_size", lambda: 1)

        mgr = self._mgr(tmp_path)
        assert calls["backend"] == "gloo"
        assert mgr._sync_group == "SENTINEL_GLOO_GROUP"

    @staticmethod
    def _four_ranks(monkeypatch, failing_elsewhere: list[int]) -> list[object]:
        """Make this rank 0 of 4, with ``failing_elsewhere`` reporting a failure in the all-reduce.

        Returns the groups the all-reduce was issued on.
        """
        import kempnerforge.checkpoint.manager as mgr_mod

        groups: list[object] = []

        def all_reduce(flags, group=None):
            groups.append(group)
            flags[failing_elsewhere] = 1

        monkeypatch.setattr(mgr_mod.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(mgr_mod.dist, "new_group", lambda backend=None: "GLOO_PG")
        monkeypatch.setattr(mgr_mod.dist, "get_rank", lambda group=None: 0)
        monkeypatch.setattr(mgr_mod.dist, "get_world_size", lambda group=None: 4)
        monkeypatch.setattr(mgr_mod.dist, "all_reduce", all_reduce)
        return groups

    def test_agree_uses_dedicated_group_not_default(self, tmp_path, monkeypatch):
        groups = self._four_ranks(monkeypatch, [])
        self._mgr(tmp_path).agree(None)
        assert groups == ["GLOO_PG"]

    def test_agree_raises_on_every_rank_when_others_failed(self, tmp_path, monkeypatch):
        self._four_ranks(monkeypatch, [1, 3])
        with pytest.raises(RuntimeError, match=r"Checkpoint save failed on ranks \[1, 3\]"):
            self._mgr(tmp_path).agree(None)

    def test_agree_reraises_this_ranks_own_error(self, tmp_path, monkeypatch):
        self._four_ranks(monkeypatch, [2])
        with pytest.raises(OSError, match="No space left"):
            self._mgr(tmp_path).agree(OSError(28, "No space left on device"))


class TestCheckpointManagerLoad:
    """End-to-end ``load()`` tests on the real DCP save/load path
    (single-process mode). Lives in tests/unit/ so it counts toward CI
    coverage of ``manager.py`` -- the same single-GPU regression coverage
    that previously lived in tests/integration/.
    """

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_CONFIG = ModelConfig(dim=64, n_layers=2, n_heads=2, vocab_size=256, max_seq_len=64)

    @staticmethod
    def _moments(optimizer):
        out = []
        for group in optimizer.param_groups:
            for p in group["params"]:
                st = optimizer.state.get(p, {})
                if "exp_avg" in st:
                    out.append((st["exp_avg"].clone(), st["exp_avg_sq"].clone()))
        return out

    def _train_few_steps(self, model, opt):
        for _ in range(3):
            tokens = torch.randint(0, 256, (2, 32), device=self.DEVICE)
            model(tokens).sum().backward()
            opt.step()
            opt.zero_grad()

    def test_restores_optimizer_moments_into_fresh_optimizer(self, tmp_path):
        """Regression: the manager's DCP path used to fill the load template
        from a freshly-built optimizer's *empty* state_dict, silently dropping
        the moments. After the fix, moments must restore bit-exactly into a
        fresh optimizer."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        torch.manual_seed(0)
        model = Transformer(self.MODEL_CONFIG).to(self.DEVICE)
        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        self._train_few_steps(model, opt)

        ref = self._moments(opt)
        assert ref and any(ea.abs().sum().item() > 0 for ea, _ in ref), (
            "no non-zero moments to test"
        )

        ckpt_dir = str(tmp_path / "ckpt")
        CheckpointManager(CheckpointConfig(dir=ckpt_dir), model, opt).save(step=3)

        model2 = Transformer(self.MODEL_CONFIG).to(self.DEVICE)
        opt2 = build_optimizer(model2, OptimizerConfig(lr=1e-3, fused=False))
        assert not self._moments(opt2), "fresh optimizer should have empty state before load"
        CheckpointManager(CheckpointConfig(dir=ckpt_dir), model2, opt2).load()

        loaded = self._moments(opt2)
        assert loaded, "optimizer moments not restored (momentum reset on resume)"
        for (rea, rev), (lea, lev) in zip(ref, loaded, strict=True):
            assert torch.equal(rea, lea), "exp_avg not restored bit-exactly"
            assert torch.equal(rev, lev), "exp_avg_sq not restored bit-exactly"

    def test_load_excludes_optimizer(self, tmp_path):
        """``exclude_keys=['optimizer']`` (the scripts/eval.py / fine-tune
        flow): load model state but leave the fresh optimizer untouched.
        Covers the inner ``if load_optim:`` False branch in
        ``CheckpointManager.load``."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        torch.manual_seed(0)
        model = Transformer(self.MODEL_CONFIG).to(self.DEVICE)
        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        self._train_few_steps(model, opt)
        ref_weights = {n: p.clone() for n, p in model.named_parameters()}

        ckpt_dir = str(tmp_path / "ckpt")
        CheckpointManager(CheckpointConfig(dir=ckpt_dir), model, opt).save(step=3)

        torch.manual_seed(99)
        model2 = Transformer(self.MODEL_CONFIG).to(self.DEVICE)
        opt2 = build_optimizer(model2, OptimizerConfig(lr=1e-3, fused=False))
        pre_load = {n: p.clone() for n, p in model2.named_parameters()}
        CheckpointManager(CheckpointConfig(dir=ckpt_dir), model2, opt2).load(
            exclude_keys=["optimizer"]
        )

        for n, p in model2.named_parameters():
            assert not torch.equal(pre_load[n], p), f"{n} was not loaded"
            assert torch.equal(ref_weights[n], p), f"{n} mismatch vs saved"
        assert not self._moments(opt2), (
            "optimizer should remain empty on exclude_keys=['optimizer']"
        )

    def test_load_excludes_model(self, tmp_path):
        """``exclude_keys=['model']`` (symmetric case): load optimizer moments
        but leave the existing model weights untouched. Covers the inner
        ``if load_model:`` False branch in ``CheckpointManager.load``."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        torch.manual_seed(0)
        model = Transformer(self.MODEL_CONFIG).to(self.DEVICE)
        opt = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        self._train_few_steps(model, opt)
        ref_moments = self._moments(opt)
        assert ref_moments, "fixture: expected non-empty optimizer state"

        ckpt_dir = str(tmp_path / "ckpt")
        CheckpointManager(CheckpointConfig(dir=ckpt_dir), model, opt).save(step=3)

        torch.manual_seed(99)
        model2 = Transformer(self.MODEL_CONFIG).to(self.DEVICE)
        opt2 = build_optimizer(model2, OptimizerConfig(lr=1e-3, fused=False))
        pre_load = {n: p.clone() for n, p in model2.named_parameters()}
        CheckpointManager(CheckpointConfig(dir=ckpt_dir), model2, opt2).load(exclude_keys=["model"])

        for n, p in model2.named_parameters():
            assert torch.equal(pre_load[n], p), f"{n} should not have changed"
        loaded = self._moments(opt2)
        assert loaded, "optimizer moments should load with exclude_keys=['model']"
        for (rea, rev), (lea, lev) in zip(ref_moments, loaded, strict=True):
            assert torch.equal(rea, lea), "exp_avg not restored"
            assert torch.equal(rev, lev), "exp_avg_sq not restored"


class _UsedAndUnused(torch.nn.Module):
    """``unused`` is trainable but reaches the loss only when ``both`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.used = torch.nn.Linear(4, 4)
        self.unused = torch.nn.Linear(4, 4)

    def forward(self, x: torch.Tensor, both: bool = False) -> torch.Tensor:
        return self.used(x) + self.unused(x) if both else self.used(x)


class _Renamed(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.renamed = torch.nn.Linear(4, 4)
        self.unused = torch.nn.Linear(4, 4)


class _WithExtra(_UsedAndUnused):
    def __init__(self) -> None:
        super().__init__()
        self.extra = torch.nn.Linear(4, 4)


class _CountingOptimizer(torch.optim.Optimizer):
    """Optimizer whose whole per-parameter state is a plain step counter."""

    def __init__(self, params, lr: float = 1e-2) -> None:
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None) -> None:  # type: ignore[override]
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                state = self.state[param]
                state["step"] = state.get("step", 0) + 1
                param.add_(param.grad, alpha=-group["lr"])


class TestResumeWithUnsteppedParameters:
    """A checkpoint holds optimizer state only for parameters that were stepped."""

    @staticmethod
    def _build(seed, ckpt_dir, model_cls=_UsedAndUnused, freeze_unused=False):
        from kempnerforge.checkpoint.manager import CheckpointManager

        torch.manual_seed(seed)
        model = model_cls()
        if freeze_unused:
            model.unused.requires_grad_(False)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=1e-2)
        manager = CheckpointManager(CheckpointConfig(dir=str(ckpt_dir)), model, optimizer)
        return model, optimizer, manager

    @staticmethod
    def _step(model, optimizer, seed, both=False):
        x = torch.randn(3, 4, generator=torch.Generator().manual_seed(seed))
        model(x, both=both).pow(2).sum().backward()
        optimizer.step()
        optimizer.zero_grad()

    @staticmethod
    def _assert_same_run(model, optimizer, model2, optimizer2, stepped=("used.",)):
        for (name, p), p2 in zip(model.named_parameters(), model2.parameters(), strict=True):
            assert torch.equal(p, p2), name
            state, state2 = optimizer.state.get(p, {}), optimizer2.state.get(p2, {})
            assert state.keys() == state2.keys(), name
            assert bool(state2) is name.startswith(stepped), name
            for key in state:
                assert torch.equal(state[key], state2[key]), f"{name}.{key}"

    def test_resume_leaves_never_stepped_parameters_stateless(self, tmp_path):
        import logging

        model, optimizer, manager = self._build(0, tmp_path)
        self._step(model, optimizer, 1)
        manager.save(step=1)

        records: list[logging.LogRecord] = []

        class _Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        mgr_logger = logging.getLogger("kempnerforge.checkpoint.manager")
        handler, prior_level = _Capture(level=logging.INFO), mgr_logger.level
        mgr_logger.addHandler(handler)
        mgr_logger.setLevel(logging.INFO)
        try:
            model2, optimizer2, manager2 = self._build(1, tmp_path)
            assert manager2.load() == (1, 0, {})
        finally:
            mgr_logger.removeHandler(handler)
            mgr_logger.setLevel(prior_level)

        self._assert_same_run(model, optimizer, model2, optimizer2)
        assert [r.getMessage() for r in records if "never stepped" in r.getMessage()] == [
            "2 parameters the saved optimizer held were never stepped and resume without "
            "state: ['unused.bias', 'unused.weight']"
        ]

    def test_resumed_steps_match_the_uninterrupted_run(self, tmp_path):
        model, optimizer, manager = self._build(0, tmp_path)
        self._step(model, optimizer, 1)
        manager.save(step=1)
        self._step(model, optimizer, 2)
        self._step(model, optimizer, 3)

        model2, optimizer2, manager2 = self._build(1, tmp_path)
        manager2.load()
        self._step(model2, optimizer2, 2)
        self._step(model2, optimizer2, 3)
        self._assert_same_run(model, optimizer, model2, optimizer2)

    def test_first_gradient_after_resume_matches_the_uninterrupted_run(self, tmp_path):
        model, optimizer, manager = self._build(0, tmp_path)
        self._step(model, optimizer, 1)
        manager.save(step=1)
        self._step(model, optimizer, 2, both=True)
        self._step(model, optimizer, 3, both=True)

        model2, optimizer2, manager2 = self._build(1, tmp_path)
        manager2.load()
        assert not optimizer2.state.get(model2.unused.weight)
        self._step(model2, optimizer2, 2, both=True)
        self._step(model2, optimizer2, 3, both=True)
        self._assert_same_run(model, optimizer, model2, optimizer2, stepped=("used.", "unused."))

    def test_a_stepped_parameter_missing_part_of_its_state_still_fails(self, tmp_path):
        model, optimizer, manager = self._build(0, tmp_path)
        self._step(model, optimizer, 1)
        del optimizer.state[model.used.weight]["exp_avg_sq"]
        manager.save(step=1)

        _, _, manager2 = self._build(1, tmp_path)
        with pytest.raises(RuntimeError, match=r"used\.weight was saved without \['exp_avg_sq'\]"):
            manager2.load()

    @pytest.mark.parametrize(
        ("case", "named"),
        [
            ("frozen_at_save", "unused.weight"),
            ("renamed_without_model", "renamed.weight"),
            ("added_without_model", "extra.weight"),
            ("integer_keyed", "used.weight"),
        ],
    )
    def test_state_the_saved_optimizer_did_not_hold_still_fails(self, tmp_path, case, named):
        """Checkpoints that never held a parameter's state still fail, as they always have."""
        from torch.distributed.checkpoint.api import CheckpointException

        model, optimizer, manager = self._build(0, tmp_path, freeze_unused=case == "frozen_at_save")
        self._step(model, optimizer, 1, both=case == "added_without_model")
        if case == "integer_keyed":
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
            dcp.save(state, checkpoint_id=str(tmp_path / "step_1"))
            torch.save(
                build_train_state(step=1, tokens_seen=0), tmp_path / "step_1" / "train_state.pt"
            )
        else:
            manager.save(step=1)

        model_cls = {"renamed_without_model": _Renamed, "added_without_model": _WithExtra}
        _, _, manager2 = self._build(1, tmp_path, model_cls=model_cls.get(case, _UsedAndUnused))
        exclude = ["model"] if case.endswith("without_model") else None
        with pytest.raises((CheckpointException, RuntimeError), match=re.escape(named)):
            manager2.load(path=str(tmp_path / "step_1"), exclude_keys=exclude)

    def test_the_save_records_the_parameters_held_without_state(self):
        from kempnerforge.checkpoint.manager import _never_stepped_record

        optim_state = {
            "state": {"a.weight": {"step": 1}, "b": {}},
            "param_groups": [{"params": ["a.weight", "b"]}, {"params": ["c.bias"]}],
        }
        record = _never_stepped_record(optim_state)
        assert sorted(record) == ["b", "c.bias"]
        assert all(isinstance(entry, torch.Tensor) for entry in record.values())

    def test_only_recorded_parameters_count_as_never_stepped(self):
        from kempnerforge.checkpoint.manager import _params_recorded_never_stepped

        fqns = {"a.weight", "absent", "proj.weight", "proj.weight_scale"}
        saved_keys = [
            "model.proj.weight",
            "optimizer.param_groups.0.lr",
            "optimizer.state.a.weight.nested.moment",
            "optimizer.state.proj.weight_scale.step",
            "optimizer_never_stepped.proj.weight",
            "optimizer_never_stepped.not.in.this.model",
        ]
        assert _params_recorded_never_stepped(fqns, saved_keys) == {"proj.weight"}

        contradicted = "recorded as never stepped but have saved optimizer state: ['a.weight']"
        with pytest.raises(ValueError, match=re.escape(contradicted)):
            _params_recorded_never_stepped(fqns, [*saved_keys, "optimizer_never_stepped.a.weight"])

    def test_only_parameters_the_saved_optimizer_held_stay_stateless(self):
        from kempnerforge.checkpoint.manager import _restore_never_stepped

        groups = [{"params": ["a.weight", "b.weight"]}, {"params": ["a.bias"]}]
        held = {"param_groups": groups, "state": {"a.weight": {"step": 1}}}
        _restore_never_stepped(held, {"b.weight", "a.bias"}, Path("ckpt"))
        assert held["state"] == {"a.weight": {"step": 1}, "b.weight": {}, "a.bias": {}}

        unheld = {"param_groups": groups + [{"params": [0, 1]}], "state": {}}
        message = "for 2 trainable parameters the saved optimizer did not hold: ['c', 'd']"
        with pytest.raises(RuntimeError, match=re.escape(message)):
            _restore_never_stepped(unheld, {"b.weight", "c", "d"}, Path("ckpt"))
        assert unheld["state"] == {}

    @pytest.mark.parametrize(
        ("mutate", "message"),
        [
            pytest.param(
                lambda state: state["optimizer"]["state"].pop("unused.weight"),
                "Missing key in checkpoint state_dict: optimizer.state.unused.weight.",
                id="whole_state_missing",
            ),
            pytest.param(
                lambda state: state["optimizer"].update(state={}),
                "Missing key in checkpoint state_dict: optimizer.state.",
                id="state_omitted",
            ),
            pytest.param(
                lambda state: state["optimizer"]["state"].update(
                    renamed=state["optimizer"]["state"].pop("unused.weight")
                ),
                "Missing key in checkpoint state_dict: optimizer.state.unused.weight.",
                id="state_key_renamed",
            ),
            pytest.param(
                lambda state: state.update(
                    optimizer_never_stepped={"unused.weight": torch.zeros((), dtype=torch.bool)}
                ),
                "recorded as never stepped but have saved optimizer state: ['unused.weight']",
                id="record_contradicts_saved_state",
            ),
            pytest.param(
                lambda state: (
                    state.update(
                        optimizer_never_stepped={"unused.weight": torch.zeros((), dtype=torch.bool)}
                    ),
                    state["optimizer"]["state"].pop("unused.weight"),
                    state["optimizer"]["param_groups"][0]["params"].remove("unused.weight"),
                ),
                "the saved optimizer did not hold: ['unused.weight']",
                id="record_names_a_parameter_the_groups_omit",
            ),
        ],
    )
    def test_a_stepped_parameter_without_a_sound_record_still_fails(
        self, tmp_path, mutate, message
    ):
        """State that went missing is not a parameter that never received a gradient."""
        from torch.distributed.checkpoint.api import CheckpointException
        from torch.distributed.checkpoint.state_dict import (
            get_model_state_dict,
            get_optimizer_state_dict,
        )

        model, optimizer, _ = self._build(0, tmp_path)
        self._step(model, optimizer, 1, both=True)
        saved = {
            "model": get_model_state_dict(model),
            "optimizer": get_optimizer_state_dict(model, optimizer),
        }
        mutate(saved)
        dcp.save(saved, checkpoint_id=str(tmp_path / "step_1"))
        torch.save(build_train_state(step=1, tokens_seen=0), tmp_path / "step_1" / "train_state.pt")

        _, _, manager2 = self._build(1, tmp_path)
        with pytest.raises(
            (CheckpointException, ValueError, RuntimeError), match=re.escape(message)
        ):
            manager2.load(path=str(tmp_path / "step_1"))

    def test_an_opaque_optimizer_entry_keeps_its_loaded_state(self, tmp_path, monkeypatch):
        """A checkpoint that stores the optimizer as one entry loads it whole, and no named
        parameter counts as left out of it."""
        from torch.distributed.checkpoint import FileSystemReader, _version
        from torch.distributed.checkpoint.state_dict import (
            get_model_state_dict,
            get_optimizer_state_dict,
        )

        from kempnerforge.checkpoint.manager import CheckpointManager

        def build(seed):
            torch.manual_seed(seed)
            model = _UsedAndUnused()
            return model, _CountingOptimizer(model.parameters())

        model, optimizer = build(0)
        for seed in (1, 2):
            self._step(model, optimizer, seed, both=True)
        saved = {
            "model": get_model_state_dict(model),
            "optimizer": get_optimizer_state_dict(model, optimizer),
        }
        monkeypatch.setattr(_version, "_derived_version", "2_3")
        dcp.save(saved, checkpoint_id=str(tmp_path / "step_1"))
        monkeypatch.undo()
        torch.save(build_train_state(step=2, tokens_seen=0), tmp_path / "step_1" / "train_state.pt")
        index = FileSystemReader(str(tmp_path / "step_1")).read_metadata()
        assert "optimizer" in index.state_dict_metadata

        model2, optimizer2 = build(1)
        manager2 = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, optimizer2)
        manager2.load(path=str(tmp_path / "step_1"), fresh_if_unheld=["unused.weight"])
        assert [optimizer2.state[p] for p in model2.parameters()] == [{"step": 2}] * 4

    def test_a_resumed_run_saves_and_resumes_again(self, tmp_path):
        """The second checkpoint records the never-stepped parameter the first one did."""
        model, optimizer, manager = self._build(0, tmp_path)
        self._step(model, optimizer, 1)
        manager.save(step=1)

        model2, optimizer2, manager2 = self._build(1, tmp_path)
        manager2.load()
        self._step(model2, optimizer2, 2)
        manager2.save(step=2)

        model3, optimizer3, manager3 = self._build(2, tmp_path)
        assert manager3.load() == (2, 0, {})
        self._step(model, optimizer, 2)
        self._assert_same_run(model, optimizer, model3, optimizer3)


class TestFreshIfUnheld:
    """``load(fresh_if_unheld=...)`` resumes the named parameters a saved optimizer did not
    hold with empty state, and every other parameter with its saved state."""

    _build = staticmethod(TestResumeWithUnsteppedParameters._build)
    _step = staticmethod(TestResumeWithUnsteppedParameters._step)
    _assert_same_run = staticmethod(TestResumeWithUnsteppedParameters._assert_same_run)
    UNUSED = ("unused.weight", "unused.bias")

    def test_a_module_the_saved_optimizer_left_out_resumes_without_state(self, tmp_path):
        model, optimizer, manager = self._build(0, tmp_path, freeze_unused=True)
        self._step(model, optimizer, 1)
        manager.save(step=1)

        model2, optimizer2, manager2 = self._build(1, tmp_path)
        loaded = manager2.load(path=str(tmp_path / "step_1"), fresh_if_unheld=self.UNUSED)
        assert loaded == (1, 0, {})
        self._assert_same_run(model, optimizer, model2, optimizer2)
        assert [len(g["params"]) for g in optimizer2.param_groups] == [4]
        assert optimizer2.param_groups[0]["lr"] == 1e-2

        self._step(model2, optimizer2, 2, both=True)
        steps = {name: optimizer2.state[p]["step"].item() for name, p in model2.named_parameters()}
        assert steps == {"used.weight": 2, "used.bias": 2, "unused.weight": 1, "unused.bias": 1}

    def test_a_left_out_parameter_that_is_not_named_still_fails(self, tmp_path):
        from torch.distributed.checkpoint.api import CheckpointException

        model, optimizer, manager = self._build(0, tmp_path, freeze_unused=True)
        self._step(model, optimizer, 1)
        manager.save(step=1)

        _, _, manager2 = self._build(1, tmp_path)
        missing = r"Missing key in checkpoint state_dict: optimizer\.state\.unused\.bias\."
        with pytest.raises(CheckpointException, match=missing):
            manager2.load(path=str(tmp_path / "step_1"), fresh_if_unheld=["unused.weight"])

    def test_a_never_stepped_record_keeps_its_parameter_out_of_the_left_out(self, tmp_path):
        model, optimizer, manager = self._build(0, tmp_path)
        self._step(model, optimizer, 1)
        manager.save(step=1)

        model2, optimizer2, manager2 = self._build(1, tmp_path)
        manager2.load(path=str(tmp_path / "step_1"), fresh_if_unheld=self.UNUSED)
        self._assert_same_run(model, optimizer, model2, optimizer2)

    def test_names_are_compared_without_the_activation_checkpoint_prefix(self, tmp_path):
        model, optimizer, manager = self._build(0, tmp_path, freeze_unused=True)
        self._step(model, optimizer, 1)
        manager.save(step=1)

        model2, optimizer2, manager2 = self._build(1, tmp_path)
        manager2.load(
            path=str(tmp_path / "step_1"),
            fresh_if_unheld=[
                "unused._checkpoint_wrapped_module.weight",
                "unused._checkpoint_wrapped_module.bias",
            ],
        )
        self._assert_same_run(model, optimizer, model2, optimizer2)

    @staticmethod
    def _grouped(seed, tmp_path, groups_of, lrs):
        """A model with ``unused`` frozen unless a group holds it, and an AdamW whose groups
        ``groups_of`` picks from the model, each with the lr in ``lrs``."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        torch.manual_seed(seed)
        model = _UsedAndUnused()
        groups = [
            {"params": params, "lr": lr} for params, lr in zip(groups_of(model), lrs, strict=True)
        ]
        held = {id(p) for group in groups for p in group["params"]}
        model.unused.requires_grad_(any(id(p) in held for p in model.unused.parameters()))
        optimizer = torch.optim.AdamW(groups)
        manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, optimizer)
        return model, optimizer, manager

    def test_left_out_parameters_join_the_empty_saved_group_in_their_groups_place(self, tmp_path):
        """With no saved peer, they take the saved settings of the empty group in their place."""
        model, optimizer, manager = self._grouped(
            0, tmp_path, lambda m: [list(m.used.parameters()), []], [5e-3, 2e-3]
        )
        self._step(model, optimizer, 1)
        manager.save(step=1)

        model2, optimizer2, manager2 = self._grouped(
            1,
            tmp_path,
            lambda m: [list(m.used.parameters()), list(m.unused.parameters())],
            [1e-2, 1e-2],
        )
        manager2.load(path=str(tmp_path / "step_1"), fresh_if_unheld=self.UNUSED)
        assert [g["lr"] for g in optimizer2.param_groups] == [5e-3, 2e-3]
        assert [len(g["params"]) for g in optimizer2.param_groups] == [2, 2]
        assert not any(optimizer2.state.get(p) for p in model2.unused.parameters())
        self._step(model2, optimizer2, 2, both=True)
        assert all(optimizer2.state[p]["step"].item() == 1 for p in model2.unused.parameters())

    def test_a_group_no_saved_group_fits_is_refused(self, tmp_path):
        """The saved group in their group's place holds other parameters, so no saved group
        gives the left-out parameters their settings."""
        model, optimizer, manager = self._grouped(
            0, tmp_path, lambda m: [[m.used.weight], [m.used.bias]], [1e-2, 1e-2]
        )
        self._step(model, optimizer, 1)
        manager.save(step=1)

        _, _, manager2 = self._grouped(
            1,
            tmp_path,
            lambda m: [list(m.used.parameters()), list(m.unused.parameters())],
            [1e-2, 1e-2],
        )
        with pytest.raises(
            RuntimeError,
            match=re.escape(
                "has no param group for 2 parameters its optimizer did not hold: "
                "['unused.weight', 'unused.bias']"
            ),
        ):
            manager2.load(path=str(tmp_path / "step_1"), fresh_if_unheld=self.UNUSED)

    @pytest.mark.parametrize(
        "mutate",
        [
            pytest.param(
                lambda state: state["optimizer"]["state"].pop("unused.weight"),
                id="whole_state_missing",
            ),
            pytest.param(
                lambda state: state["optimizer"]["state"].update(
                    renamed=state["optimizer"]["state"].pop("unused.weight")
                ),
                id="state_key_renamed",
            ),
        ],
    )
    def test_a_parameter_the_saved_optimizer_held_without_state_still_fails(self, tmp_path, mutate):
        """The saved groups list it, so its state went missing; naming it does not let it
        resume without state."""
        from torch.distributed.checkpoint.state_dict import (
            get_model_state_dict,
            get_optimizer_state_dict,
        )

        model, optimizer, _ = self._build(0, tmp_path)
        self._step(model, optimizer, 1, both=True)
        saved = {
            "model": get_model_state_dict(model),
            "optimizer": get_optimizer_state_dict(model, optimizer),
        }
        mutate(saved)
        dcp.save(saved, checkpoint_id=str(tmp_path / "step_1"))
        torch.save(build_train_state(step=1, tokens_seen=0), tmp_path / "step_1" / "train_state.pt")

        _, _, manager2 = self._build(1, tmp_path)
        with pytest.raises(
            RuntimeError,
            match=re.escape("for 1 parameters the saved optimizer held: ['unused.weight']"),
        ):
            manager2.load(path=str(tmp_path / "step_1"), fresh_if_unheld=["unused.weight"])

    def test_never_stepped_and_left_out_parameters_resume_together(self, tmp_path):
        """``extra`` was held but never stepped, ``unused`` was left out: both resume without
        state, ``used`` with its saved state."""
        model, optimizer, manager = self._build(
            0, tmp_path, model_cls=_WithExtra, freeze_unused=True
        )
        self._step(model, optimizer, 1)
        manager.save(step=1)

        model2, optimizer2, manager2 = self._build(1, tmp_path, model_cls=_WithExtra)
        manager2.load(path=str(tmp_path / "step_1"), fresh_if_unheld=self.UNUSED)
        self._assert_same_run(model, optimizer, model2, optimizer2)
        assert [len(g["params"]) for g in optimizer2.param_groups] == [6]


class TestMuonResume:
    """Muon is checkpointed together with its inner AdamW."""

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_CONFIG = ModelConfig(dim=64, n_layers=2, n_heads=2, vocab_size=4096, max_seq_len=64)
    PACKED_MOE = dataclasses.replace(
        MODEL_CONFIG, moe=MoEConfig(num_experts=4, packed_experts=True)
    )

    def _build(self, seed, **overrides):
        torch.manual_seed(seed)
        model = Transformer(self.MODEL_CONFIG).to(self.DEVICE)
        config = OptimizerConfig(name="muon", lr=1e-3, fused=False, **overrides)
        return model, build_optimizer(model, config)

    @staticmethod
    def _save_without(model, opt, keys, ckpt_dir):
        """Save ``opt`` as it was saved before its param groups had ``keys``."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        for group in opt.param_groups:
            for key in keys:
                del group[key]
        CheckpointManager(CheckpointConfig(dir=str(ckpt_dir)), model, opt).save(step=3)

    def _batches(self, n):
        g = torch.Generator().manual_seed(123)
        vocab = self.MODEL_CONFIG.vocab_size
        return [torch.randint(0, vocab, (2, 32), generator=g).to(self.DEVICE) for _ in range(n)]

    @staticmethod
    def _train(model, opt, batches):
        for tokens in batches:
            logits = model(tokens)
            torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens.flatten()).backward()
            opt.step()
            opt.zero_grad()

    @staticmethod
    def _state(opt):
        """(name, tensor) for every state entry of ``opt``, in param order."""
        return [
            (name, value.clone())
            for group in opt.param_groups
            for p in group["params"]
            for name, value in sorted(opt.state.get(p, {}).items())
        ]

    def _assert_same_state(self, opt, opt2, what):
        saved, loaded = self._state(opt), self._state(opt2)
        assert saved, f"fixture: {what} has no state to compare"
        assert [n for n, _ in loaded] == [n for n, _ in saved], f"{what} state not restored"
        for (name, s), (_, t) in zip(saved, loaded, strict=True):
            assert torch.equal(s, t), f"{what} {name} not restored bit-exactly"

    def test_checkpointed_optimizers_put_muon_first(self, tmp_path):
        """Muon comes before its inner AdamW; an optimizer without inner ones is alone."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build(seed=0)
        manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt)
        assert manager.checkpointed_optimizers == [opt, opt._adam]

        adamw = build_optimizer(model, OptimizerConfig(lr=1e-3, fused=False))
        manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, adamw)
        assert manager.checkpointed_optimizers == [adamw]

    def test_resume_matches_an_uninterrupted_run(self, tmp_path):
        """A resumed Muon run matches an uninterrupted one."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        batches = self._batches(6)
        ref_model, ref_opt = self._build(seed=0)
        self._train(ref_model, ref_opt, batches)

        model, opt = self._build(seed=0)
        inner_shapes = {tuple(p.shape) for g in opt._adam.param_groups for p in g["params"]}
        assert (4096, 64) in inner_shapes, "fixture: the embedding should be on the inner AdamW"
        self._train(model, opt, batches[:3])
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt).save(step=3)

        model2, opt2 = self._build(seed=1)
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2).load()
        self._assert_same_state(opt._adam, opt2._adam, "inner AdamW")

        self._train(model2, opt2, batches[3:])
        for (name, ref), p in zip(ref_model.named_parameters(), model2.parameters(), strict=True):
            assert torch.equal(ref, p), f"{name} diverged from the uninterrupted run"

    def test_saved_inner_groups_show_by_settings_only_the_inner_groups_have(self):
        """Muon's own settings do not mark an inner group, AdamW's do, whatever the count."""
        from kempnerforge.checkpoint.manager import _saved_inner_groups

        _, opt = self._build(seed=0)
        own = {f"optimizer.param_groups.{i}.ns_steps" for i in range(2)}
        assert not _saved_inner_groups(own, opt, [opt._adam])
        assert _saved_inner_groups(own | {"optimizer.param_groups.1.betas"}, opt, [opt._adam])
        assert not _saved_inner_groups({"optimizer.state.w.exp_avg"}, opt, [opt._adam])

    def test_checkpoint_without_inner_state_resumes_muon_and_warns(self, tmp_path):
        """A checkpoint without the inner AdamW resumes Muon alone and warns."""
        import logging

        from torch.distributed.checkpoint.state_dict import (
            get_model_state_dict,
            get_optimizer_state_dict,
        )

        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build(seed=0)
        self._train(model, opt, self._batches(3))
        step_dir = tmp_path / "step_3"
        state = {
            "model": get_model_state_dict(model),
            "optimizer": get_optimizer_state_dict(model, opt),
        }
        dcp.save(state, checkpoint_id=str(step_dir))
        torch.save(build_train_state(step=3, tokens_seen=0), step_dir / "train_state.pt")

        records: list[logging.LogRecord] = []

        class _CaptureHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        target = logging.getLogger("kempnerforge.checkpoint.manager")
        capture = _CaptureHandler(level=logging.WARNING)
        target.addHandler(capture)
        model2, opt2 = self._build(seed=1)
        try:
            CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2).load(
                path=str(step_dir)
            )
        finally:
            target.removeHandler(capture)

        assert any("holds only Muon's own optimizer state" in r.getMessage() for r in records)
        self._assert_same_state(opt, opt2, "Muon")
        assert not opt2._adam.state, "the inner AdamW should start fresh"
        self._train(model2, opt2, self._batches(1))

    def test_checkpoint_still_loads_into_muon_alone(self, tmp_path):
        """A reader that passes Muon alone still loads Muon's state."""
        from torch.distributed.checkpoint.state_dict import (
            get_optimizer_state_dict,
            set_optimizer_state_dict,
        )

        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build(seed=0)
        self._train(model, opt, self._batches(3))
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt).save(step=3)

        model2, opt2 = self._build(seed=1)
        state = {"optimizer": get_optimizer_state_dict(model2, opt2)}
        dcp.load(state, checkpoint_id=str(tmp_path / "step_3"))
        set_optimizer_state_dict(model2, opt2, optim_state_dict=state["optimizer"])
        self._assert_same_state(opt, opt2, "Muon")

    @staticmethod
    def _save_stepped(model, opt, ckpt_dir):
        """Step ``opt`` once on random gradients and save it."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        for p in model.parameters():
            p.grad = torch.randn_like(p)
        opt.step()
        CheckpointManager(CheckpointConfig(dir=str(ckpt_dir)), model, opt).save(step=1)

    def test_checkpoint_from_the_shape_split_fails_naming_what_moved(self, tmp_path):
        """A checkpoint with the embedding and head on Muon fails to resume, naming both."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        config = ModelConfig(dim=64, n_layers=1, n_heads=2, vocab_size=256, max_seq_len=64)
        model = Transformer(config).to(self.DEVICE)
        matrices = [p for p in model.parameters() if p.ndim == 2]
        rest = [p for p in model.parameters() if p.ndim != 2]
        old = Muon([{"params": matrices}], [{"params": rest, "weight_decay": 0.0}], lr=1e-3)
        self._save_stepped(model, old, tmp_path)

        model2 = Transformer(config).to(self.DEVICE)
        opt2 = build_optimizer(model2, OptimizerConfig(name="muon", lr=1e-3, fused=False))
        manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2)
        moved = "2 parameters: ['output_head.proj.weight', 'token_embedding.embedding.weight']"
        with pytest.raises(RuntimeError, match=re.escape(moved)) as raised:
            manager.load()
        assert "exclude_from_loading" in str(raised.value)

    def test_resume_with_muon_router_flipped_fails_naming_the_gate(self, tmp_path):
        """Flipping muon_router across a resume fails, naming the router gate."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        config = ModelConfig(
            dim=64,
            n_layers=1,
            n_heads=2,
            vocab_size=256,
            max_seq_len=64,
            moe=MoEConfig(num_experts=4),
        )
        model = Transformer(config).to(self.DEVICE)
        opt = build_optimizer(model, OptimizerConfig(name="muon", lr=1e-3, fused=False))
        self._save_stepped(model, opt, tmp_path)

        model2 = Transformer(config).to(self.DEVICE)
        options = OptimizerConfig(name="muon", lr=1e-3, fused=False, muon_router=True)
        manager = CheckpointManager(
            CheckpointConfig(dir=str(tmp_path)), model2, build_optimizer(model2, options)
        )
        with pytest.raises(RuntimeError, match=re.escape("['layers.0.mlp.router.gate.weight']")):
            manager.load()

    @pytest.mark.parametrize(
        ("saved_with", "resumed_with"),
        [(False, None), (True, False)],
        ids=["off_then_default", "on_then_off"],
    )
    def test_resume_with_muon_packed_experts_flipped_fails_naming_them(
        self, tmp_path, saved_with, resumed_with
    ):
        """Flipping muon_packed_experts across a resume, as the default does for a checkpoint
        saved with the packed experts on AdamW, fails naming them, the setting that resumes
        such a checkpoint, and the warm start."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        def build(flag: bool | None) -> tuple[Transformer, torch.optim.Optimizer]:
            model = Transformer(self.PACKED_MOE).to(self.DEVICE)
            options = {} if flag is None else {"muon_packed_experts": flag}
            config = OptimizerConfig(name="muon", lr=1e-3, fused=False, **options)
            return model, build_optimizer(model, config)

        self._save_stepped(*build(saved_with), tmp_path)
        model, optimizer = build(resumed_with)
        manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, optimizer)
        weights = ("up_w", "down_w", "gate_w")
        packed = sorted(f"layers.{i}.mlp.{w}" for i in range(2) for w in weights)
        moved = f"holds another optimizer's state for 6 parameters: {packed}"
        with pytest.raises(RuntimeError, match=re.escape(moved)) as raised:
            manager.load()
        assert "set optimizer.muon_packed_experts = false to resume it" in str(raised.value)
        assert 'checkpoint.exclude_from_loading = ["optimizer"]' in str(raised.value)

    @pytest.mark.parametrize("muon_packed_experts", [True, False])
    def test_resume_with_packed_experts_matches_an_uninterrupted_run(
        self, tmp_path, muon_packed_experts
    ):
        """The packed experts resume on the optimizer they were saved on, Muon's batched groups
        or, with muon_packed_experts off, the inner AdamW, and the run continues bit for bit."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        def build(seed: int) -> tuple[Transformer, Muon]:
            torch.manual_seed(seed)
            model = Transformer(self.PACKED_MOE).to(self.DEVICE)
            options = OptimizerConfig(
                name="muon", lr=1e-3, fused=False, muon_packed_experts=muon_packed_experts
            )
            optimizer = build_optimizer(model, options)
            assert isinstance(optimizer, Muon)
            return model, optimizer

        batches = self._batches(5)
        ref_model, ref_opt = build(seed=0)
        self._train(ref_model, ref_opt, batches)

        model, opt = build(seed=0)
        self._train(model, opt, batches[:2])
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt).save(step=2)

        model2, opt2 = build(seed=1)
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2).load()
        groups = [group.get("batched", False) for group in opt2.param_groups]
        assert groups == [group.get("batched", False) for group in opt.param_groups]
        assert (True in groups) is muon_packed_experts
        self._assert_same_state(opt, opt2, "Muon")
        self._assert_same_state(opt._adam, opt2._adam, "inner AdamW")

        self._train(model2, opt2, batches[2:])
        for (name, ref), p in zip(ref_model.named_parameters(), model2.parameters(), strict=True):
            assert torch.equal(ref, p), f"{name} diverged from the uninterrupted run"

    def test_checkpoint_saved_before_orthogonalize_resumes_as_local(self, tmp_path):
        """A checkpoint saved before ``orthogonalize`` existed resumes with "local" and matches."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        batches = self._batches(6)
        ref_model, ref_opt = self._build(seed=0)
        self._train(ref_model, ref_opt, batches)

        model, opt = self._build(seed=0)
        self._train(model, opt, batches[:3])
        self._save_without(model, opt, ["orthogonalize"], tmp_path)

        model2, opt2 = self._build(seed=1)
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2).load()
        assert {g["orthogonalize"] for g in opt2.param_groups} == {"local"}

        self._train(model2, opt2, batches[3:])
        for (name, ref), p in zip(ref_model.named_parameters(), model2.parameters(), strict=True):
            assert torch.equal(ref, p), f"{name} diverged from the uninterrupted run"

    def test_checkpoint_saved_before_orthogonalize_warns(self, tmp_path):
        """Filling in a missing key logs one warning naming it; a complete checkpoint logs none."""
        import logging

        from kempnerforge.checkpoint.manager import CheckpointManager

        records: list[logging.LogRecord] = []

        class _CaptureHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        def warnings_on_load(ckpt_dir) -> list[str]:
            records.clear()
            target = logging.getLogger("kempnerforge.checkpoint.manager")
            capture = _CaptureHandler(level=logging.WARNING)
            target.addHandler(capture)
            model2, opt2 = self._build(seed=1)
            try:
                CheckpointManager(CheckpointConfig(dir=str(ckpt_dir)), model2, opt2).load()
            finally:
                target.removeHandler(capture)
            return [r.getMessage() for r in records if "orthogonalize" in r.getMessage()]

        model, opt = self._build(seed=0)
        self._train(model, opt, self._batches(3))
        CheckpointManager(CheckpointConfig(dir=str(tmp_path / "complete")), model, opt).save(step=3)
        self._save_without(model, opt, ["orthogonalize"], tmp_path / "legacy")

        assert warnings_on_load(tmp_path / "complete") == []
        assert len(warnings_on_load(tmp_path / "legacy")) == 1

    def test_checkpoint_saved_before_orthogonalize_ignores_the_configured_mode(self, tmp_path):
        """It resumes with the mode it was trained with, as a newer checkpoint does."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build(seed=0)
        self._train(model, opt, self._batches(3))
        self._save_without(model, opt, ["orthogonalize"], tmp_path)

        model2, opt2 = self._build(seed=1, muon_orthogonalize="exact")
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2).load()
        assert {g["orthogonalize"] for g in opt2.param_groups} == {"local"}

    def test_checkpoint_resumes_with_the_mode_it_was_saved_with(self, tmp_path):
        """A checkpoint that has ``orthogonalize`` keeps it over the configured mode."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build(seed=0, muon_orthogonalize="exact")
        self._train(model, opt, self._batches(3))
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt).save(step=3)

        model2, opt2 = self._build(seed=1)
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2).load()
        assert {g["orthogonalize"] for g in opt2.param_groups} == {"exact"}

    @pytest.mark.parametrize(
        "missing", [["nesterov", "adjust_lr"], ["orthogonalize", "nesterov", "adjust_lr"]]
    )
    def test_checkpoint_saved_before_nesterov_and_adjust_lr_resumes_with_the_old_update(
        self, tmp_path, missing
    ):
        """A checkpoint without ``nesterov`` and ``adjust_lr`` resumes with the update it had."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        batches = self._batches(6)
        ref_model, ref_opt = self._build(seed=0)
        self._train(ref_model, ref_opt, batches)

        model, opt = self._build(seed=0)
        self._train(model, opt, batches[:3])
        self._save_without(model, opt, missing, tmp_path)

        model2, opt2 = self._build(seed=1, muon_nesterov=True, muon_adjust_lr="match_rms_adamw")
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2).load()
        groups = {(g["orthogonalize"], g["nesterov"], g["adjust_lr"]) for g in opt2.param_groups}
        assert groups == {("local", False, "original")}

        self._train(model2, opt2, batches[3:])
        for (name, ref), p in zip(ref_model.named_parameters(), model2.parameters(), strict=True):
            assert torch.equal(ref, p), f"{name} diverged from the uninterrupted run"

    def test_checkpoint_resumes_with_the_nesterov_and_adjust_lr_it_was_saved_with(self, tmp_path):
        """A checkpoint keeps its ``nesterov`` and ``adjust_lr`` over the configured ones."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        options = {"muon_nesterov": True, "muon_adjust_lr": "match_rms_adamw"}
        batches = self._batches(6)
        ref_model, ref_opt = self._build(seed=0, **options)
        self._train(ref_model, ref_opt, batches)

        model, opt = self._build(seed=0, **options)
        self._train(model, opt, batches[:3])
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt).save(step=3)

        model2, opt2 = self._build(seed=1)
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2).load()
        groups = {(g["nesterov"], g["adjust_lr"]) for g in opt2.param_groups}
        assert groups == {(True, "match_rms_adamw")}

        self._train(model2, opt2, batches[3:])
        for (name, ref), p in zip(ref_model.named_parameters(), model2.parameters(), strict=True):
            assert torch.equal(ref, p), f"{name} diverged from the uninterrupted run"

    def test_checkpoint_without_another_group_key_still_fails(self, tmp_path):
        """Only the listed keys may be missing; a checkpoint without any other fails to load."""
        from torch.distributed.checkpoint.api import CheckpointException

        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build(seed=0)
        self._train(model, opt, self._batches(3))
        self._save_without(model, opt, ["ns_steps"], tmp_path)

        model2, opt2 = self._build(seed=1)
        missing = r"Missing key in checkpoint state_dict: optimizer\.param_groups\.\d+\.ns_steps"
        with pytest.raises(CheckpointException, match=missing):
            CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2).load()

    def test_checkpoint_without_inner_state_or_orthogonalize_resumes_muon(self, tmp_path):
        """The oldest Muon checkpoints lack the inner AdamW and every legacy group key."""
        from torch.distributed.checkpoint.state_dict import (
            get_model_state_dict,
            get_optimizer_state_dict,
        )

        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build(seed=0)
        self._train(model, opt, self._batches(3))
        for group in opt.param_groups:
            del group["orthogonalize"], group["nesterov"], group["adjust_lr"]
        step_dir = tmp_path / "step_3"
        state = {
            "model": get_model_state_dict(model),
            "optimizer": get_optimizer_state_dict(model, opt),
        }
        dcp.save(state, checkpoint_id=str(step_dir))
        torch.save(build_train_state(step=3, tokens_seen=0), step_dir / "train_state.pt")

        model2, opt2 = self._build(seed=1)
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2).load(
            path=str(step_dir)
        )
        groups = {(g["orthogonalize"], g["nesterov"], g["adjust_lr"]) for g in opt2.param_groups}
        assert groups == {("local", False, "original")}
        self._assert_same_state(opt, opt2, "Muon")

    LEFT_OUT = ("token_embedding.embedding.weight", "output_head.proj.weight")

    def _build_without_the_embeddings(self, seed):
        """A model whose token embedding and output head do not train, and its Muon."""
        torch.manual_seed(seed)
        model = Transformer(self.MODEL_CONFIG).to(self.DEVICE)
        for name, param in model.named_parameters():
            param.requires_grad_(name not in self.LEFT_OUT)
        return model, build_optimizer(model, OptimizerConfig(name="muon", lr=1e-3, fused=False))

    def test_a_checkpoint_without_the_inner_group_of_an_unfrozen_module_resumes(self, tmp_path):
        """A checkpoint whose inner AdamW kept no group for left-out parameters resumes.

        The save left out the embedding and head, so the checkpoint holds one group fewer.
        They resume in their group as built, without state, and every other parameter with
        its saved state.
        """
        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build_without_the_embeddings(seed=0)
        self._train(model, opt, self._batches(2))
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt).save(step=2)
        assert [len(g["params"]) for g in opt._adam.param_groups] == [5]

        model2, opt2 = self._build(seed=1)
        built = [
            {k: v for k, v in g.items() if k not in ("params", "lr")}
            for g in opt2._adam.param_groups
        ]
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2).load(
            path=str(tmp_path / "step_2"), fresh_if_unheld=self.LEFT_OUT
        )
        self._assert_same_state(opt, opt2, "Muon")
        self._assert_same_state(opt._adam, opt2._adam, "inner AdamW")
        assert [len(g["params"]) for g in opt2._adam.param_groups] == [2, 5]
        kept = {k: v for k, v in opt2._adam.param_groups[0].items() if k not in ("params", "lr")}
        assert kept == built[0]
        left_out = dict(model2.named_parameters())
        assert not any(opt2._adam.state.get(left_out[name]) for name in self.LEFT_OUT)

        before = {name: left_out[name].detach().clone() for name in self.LEFT_OUT}
        self._train(model2, opt2, self._batches(1))
        assert [g["lr"] for g in opt2._adam.param_groups] == [1e-3, 1e-3]
        for name in self.LEFT_OUT:
            assert opt2._adam.state[left_out[name]]["step"].item() == 1
            assert not torch.equal(before[name], left_out[name]), f"{name} did not train"

    def test_a_checkpoint_with_fewer_groups_for_other_parameters_names_the_way_out(self, tmp_path):
        """A group mismatch the left-out names do not explain names the way out.

        The missing group holds parameters the load was not told to resume fresh, so the
        groups cannot be matched; the error says how to continue from the weights.
        """
        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build_without_the_embeddings(seed=0)
        self._train(model, opt, self._batches(2))
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt).save(step=2)

        model2, opt2 = self._build(seed=1)
        manager2 = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2)
        way_out = (
            r'holds 2 optimizer param groups and the optimizer being loaded has 3.*\["optimizer"\]'
        )
        with pytest.raises(RuntimeError, match=way_out):
            manager2.load(path=str(tmp_path / "step_2"))

    def test_a_checkpoint_that_lists_left_out_names_without_their_state_still_fails(self, tmp_path):
        """Fewer saved groups do not excuse missing state for names a saved group lists.

        The saved inner groups are merged into one that still lists the embedding and head,
        whose state is gone, so the save held them and their state went missing.
        """
        from torch.distributed.checkpoint.state_dict import (
            get_model_state_dict,
            get_optimizer_state_dict,
        )

        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build(seed=0)
        self._train(model, opt, self._batches(2))
        optim_state = get_optimizer_state_dict(model, [opt, opt._adam])
        muon_group, embeddings, norms = optim_state["param_groups"]
        optim_state["param_groups"] = [
            muon_group,
            {**norms, "params": [*embeddings["params"], *norms["params"]]},
        ]
        for name in self.LEFT_OUT:
            del optim_state["state"][name]
        step_dir = tmp_path / "step_2"
        dcp.save(
            {"model": get_model_state_dict(model), "optimizer": optim_state},
            checkpoint_id=str(step_dir),
        )
        torch.save(build_train_state(step=2, tokens_seen=0), step_dir / "train_state.pt")

        model2, opt2 = self._build(seed=1)
        manager2 = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2)
        held = re.escape(f"for 2 parameters the saved optimizer held: {sorted(self.LEFT_OUT)}")
        with pytest.raises(RuntimeError, match=held):
            manager2.load(path=str(step_dir), fresh_if_unheld=self.LEFT_OUT)

    def test_a_group_of_the_fixed_optimizer_is_never_taken(self):
        """A scheduler other than a LambdaLR restores its rates by position, so the optimizer
        it drives keeps every group; nothing is taken when its group would be."""
        from kempnerforge.checkpoint.manager import _take_groups_the_save_lacks

        outer, inner = object(), object()
        state = {"param_groups": [{"params": ["a"]}, {"params": ["b"]}]}
        owners = [outer, inner]
        assert _take_groups_the_save_lacks(state, owners, outer, {"a"}, 1) is None
        assert state["param_groups"] == [{"params": ["a"]}, {"params": ["b"]}]
        assert owners == [outer, inner]

        taken = _take_groups_the_save_lacks(state, owners, outer, {"b"}, 1)
        assert taken == [(1, {"params": ["b"]})]
        assert state["param_groups"] == [{"params": ["a"]}]
        assert owners == [outer]

    def test_with_no_fixed_optimizer_any_left_out_group_is_taken(self):
        """A LambdaLR's state is laid out for the groups the optimizer has, so the group of
        the optimizer it drives is taken like any other."""
        from kempnerforge.checkpoint.manager import _take_groups_the_save_lacks

        outer, inner = object(), object()
        state = {"param_groups": [{"params": ["a"]}, {"params": ["b"]}]}
        owners = [outer, inner]
        taken = _take_groups_the_save_lacks(state, owners, None, {"a"}, 1)
        assert taken == [(0, {"params": ["a"]})]
        assert state["param_groups"] == [{"params": ["b"]}]
        assert owners == [inner]

    def test_groups_the_left_out_names_do_not_explain_are_not_taken(self):
        from kempnerforge.checkpoint.manager import _take_groups_the_save_lacks

        outer = object()
        state = {"param_groups": [{"params": ["a"]}, {"params": ["b"]}, {"params": ["c"]}]}
        owners = [outer, outer, outer]
        assert _take_groups_the_save_lacks(state, owners, None, {"a"}, 1) is None
        assert len(state["param_groups"]) == 3
        assert owners == [outer, outer, outer]

    @staticmethod
    def _three_groups(lambda_fn=None):
        params = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
        rates = (1e-3, 1e-4, 1e-3)
        optimizer = torch.optim.SGD(
            [{"params": [p], "lr": lr} for p, lr in zip(params, rates, strict=True)]
        )
        if lambda_fn is None:
            return optimizer, torch.optim.lr_scheduler.StepLR(optimizer, step_size=2)
        return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda_fn)

    def test_a_taken_group_runs_at_its_scheduled_rate_scaled_as_the_saved_ones(self):
        """It gets its base rate times the lambda at the restored step, times the phase scale
        the saved groups carry."""
        from kempnerforge.checkpoint.manager import _rate_taken_groups

        optimizer, scheduler = self._three_groups(lambda step: 0.5 + step / 10)
        for _ in range(4):
            optimizer.step()
            scheduler.step()
        for group in optimizer.param_groups:
            group["lr"] *= 0.5
        expected = [g["lr"] for g in optimizer.param_groups]
        optimizer.param_groups[1]["lr"] = 123.0
        _rate_taken_groups(optimizer, scheduler, [1])
        assert [g["lr"] for g in optimizer.param_groups] == expected

    def test_a_taken_group_rests_while_the_schedule_is_at_zero(self):
        from kempnerforge.checkpoint.manager import _rate_taken_groups

        optimizer, scheduler = self._three_groups(lambda step: 0.0 if step == 0 else 1.0)
        optimizer.param_groups[1]["lr"] = 123.0
        _rate_taken_groups(optimizer, scheduler, [1])
        assert optimizer.param_groups[1]["lr"] == 0.0

    def test_a_scheduler_that_does_not_cover_every_group_is_refused(self):
        """A group added after the scheduler was built has no base rate or lambda of its own."""
        from kempnerforge.checkpoint.manager import _rate_taken_groups

        optimizer, scheduler = self._three_groups(lambda step: 1.0)
        optimizer.add_param_group({"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 1e-3})
        before = [g["lr"] for g in optimizer.param_groups]
        with pytest.raises(ValueError, match="zip"):
            _rate_taken_groups(optimizer, scheduler, [3])
        assert [g["lr"] for g in optimizer.param_groups] == before

    def test_a_scheduler_without_lambdas_leaves_the_taken_rates(self):
        from kempnerforge.checkpoint.manager import _rate_taken_groups

        optimizer, scheduler = self._three_groups()
        optimizer.param_groups[1]["lr"] = 123.0
        _rate_taken_groups(optimizer, scheduler, [1])
        assert optimizer.param_groups[1]["lr"] == 123.0


REGISTERED_OPTIMIZERS = sorted(registry.list("optimizer"))


class TestOptimizerTypeChangeOnResume:
    """A checkpoint saved with another optimizer fails to load, whichever has more state (#239)."""

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CONFIG = ModelConfig(dim=64, n_layers=1, n_heads=2, vocab_size=256, max_seq_len=64)

    def _resume(self, saved_with: str, resumed_with: str, tmp_path):
        from kempnerforge.checkpoint.manager import CheckpointManager

        model = Transformer(self.CONFIG).to(self.DEVICE)
        saver = build_optimizer(model, OptimizerConfig(name=saved_with, lr=1e-3, fused=False))
        TestMuonResume._save_stepped(model, saver, tmp_path)
        model2 = Transformer(self.CONFIG).to(self.DEVICE)
        optimizer = build_optimizer(
            model2, OptimizerConfig(name=resumed_with, lr=1e-4, fused=False)
        )
        return CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, optimizer)

    def test_an_adamw_checkpoint_fails_to_load_into_a_lion_run(self, tmp_path):
        manager = self._resume("adamw", "lion", tmp_path)
        entries = "saved with ['exp_avg', 'exp_avg_sq', 'step'] and is now kept with ['exp_avg']"
        with pytest.raises(RuntimeError, match="holds another optimizer's state") as raised:
            manager.load()
        assert entries in str(raised.value)
        assert "exclude_from_loading" in str(raised.value)

    def test_a_lion_checkpoint_fails_to_load_into_an_adamw_run(self, tmp_path):
        """Lion keeps less state than AdamW, so its checkpoint is refused as partial state,
        with the optimizer.name change named as a cause."""
        manager = self._resume("lion", "adamw", tmp_path)
        with pytest.raises(RuntimeError, match="holds partial optimizer state") as raised:
            manager.load()
        assert "optimizer.name changed since the save" in str(raised.value)
        assert "exclude_from_loading" in str(raised.value)

    def test_the_same_optimizer_resumes(self, tmp_path):
        assert self._resume("adamw", "adamw", tmp_path).load()[0] == 1

    @staticmethod
    def _expert_rank(
        rank: int | None, optimizer: str, amsgrad: tuple[int, ...] = (), lr: float = 1e-3
    ):
        """A one-layer MoE model of four experts, or EP rank ``rank`` of two holding two of them.

        Only the experts train, under ``build_optimizer``'s ``optimizer``, or with ``amsgrad`` under
        an AdamW of two groups at ``lr``: the experts of those global indices with amsgrad, the rest
        without.
        """
        torch.manual_seed(4)
        config = ModelConfig(
            dim=16,
            n_layers=1,
            n_heads=2,
            vocab_size=32,
            max_seq_len=16,
            moe=MoEConfig(num_experts=4),
        )
        model = Transformer(config)
        start = 0 if rank is None else 2 * rank
        if rank is not None:
            moe = model.layers["0"].mlp
            moe.experts = torch.nn.ModuleList(list(moe.experts)[start : start + 2])
            moe.ep_world_size, moe.local_expert_start, moe.num_local_experts = 2, start, 2
        for name, param in model.named_parameters():
            param.requires_grad_(".experts." in name)
        if not amsgrad:
            options = OptimizerConfig(name=optimizer, lr=1e-3, fused=False)
            return model, build_optimizer(model, options)
        groups: tuple[list, list] = ([], [])
        for name, param in model.named_parameters():
            if param.requires_grad:
                index = start + int(name.split(".experts.")[1].split(".")[0])
                groups[index not in amsgrad].append(param)
        return model, torch.optim.AdamW(
            [{"params": groups[0], "amsgrad": True}, {"params": groups[1]}], lr=lr
        )

    def test_each_expert_is_compared_with_its_own_saved_state_under_ep(self, tmp_path):
        """Rank 1's local experts 0 and 1 resume the saved experts 2 and 3.

        Their state, their groups' settings, and the update the next step makes all match the
        saving run's, although the resumed optimizer was built with another learning rate.
        """
        from kempnerforge.checkpoint.manager import CheckpointManager

        source, saver = self._expert_rank(None, "adamw", amsgrad=(0, 3))
        TestMuonResume._save_stepped(source, saver, tmp_path)
        model, optimizer = self._expert_rank(1, "adamw", amsgrad=(0, 3), lr=5e-2)
        assert (
            CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, optimizer).load()[0] == 1
        )

        def settings(opt: torch.optim.Optimizer) -> list[dict]:
            return [{k: v for k, v in group.items() if k != "params"} for group in opt.param_groups]

        assert settings(optimizer) == settings(saver)
        saved = dict(source.named_parameters())
        held = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                local = int(name.split(".experts.")[1].split(".")[0])
                held[name] = saved[name.replace(f".experts.{local}.", f".experts.{local + 2}.")]
                _assert_same_state_dict(saver.state[held[name]], optimizer.state[param], name)
                assert torch.equal(param, held[name]), name
                param.grad = torch.randn_like(param)
                held[name].grad = param.grad.clone()
        optimizer.step()
        saver.step()
        for name, param in model.named_parameters():
            if name in held:
                assert torch.equal(param, held[name]), f"{name} took another update"

    def test_an_adamw_expert_state_fails_to_load_into_a_lion_ep_rank(self, tmp_path):
        """Only experts 2 and 3 were stepped, so only rank 1's experts hold the AdamW state."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        source, saver = self._expert_rank(None, "adamw")
        for name, param in source.named_parameters():
            if ".experts.2." in name or ".experts.3." in name:
                param.grad = torch.randn_like(param)
        saver.step()
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), source, saver).save(step=1)
        model, optimizer = self._expert_rank(1, "lion")
        manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, optimizer)
        with pytest.raises(RuntimeError, match=r"holds another optimizer's state.*experts\.2\."):
            manager.load()

    def test_another_or_a_partial_state_is_refused(self):
        """A frozen parameter keeps no state, so it is not compared; a state with entries the
        optimizer does not keep is refused as another optimizer's, and one short of entries
        as partial."""
        from kempnerforge.checkpoint.manager import _check_saved_state_matches

        adamw, lion = ("exp_avg", "exp_avg_sq", "step"), ("exp_avg",)

        def check(kept: tuple, saved: tuple) -> None:
            optim_state = {"state": {"frozen": {}, "w": dict.fromkeys(kept, 0)}}
            keys = [f"optimizer.state.{fqn}.{entry}" for fqn in ("frozen", "w") for entry in saved]
            _check_saved_state_matches(optim_state, keys, Path("ckpt"))

        check(kept=adamw, saved=adamw)
        with pytest.raises(
            RuntimeError, match=re.escape("holds partial optimizer state for 1 parameters: ['w']")
        ):
            check(kept=adamw, saved=lion)
        with pytest.raises(
            RuntimeError, match=re.escape("holds another optimizer's state for 1 parameters: ['w']")
        ):
            check(kept=lion, saved=adamw)


class TestSaveBeforeFirstStep:
    """The step-0 save and a load without an optimizer, for every registered optimizer."""

    MODEL_CONFIG = ModelConfig(dim=64, n_layers=2, n_heads=2, vocab_size=256, max_seq_len=64)

    def _build(self, name):
        torch.manual_seed(0)
        model = Transformer(self.MODEL_CONFIG)
        return model, build_optimizer(model, OptimizerConfig(name=name, lr=1e-3, fused=False))

    @staticmethod
    def _train(model, opt):
        g = torch.Generator().manual_seed(1)
        for _ in range(4):
            tokens = torch.randint(0, 256, (2, 32), generator=g)
            logits = model(tokens)
            torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens.flatten()).backward()
            opt.step()
            opt.zero_grad()
        return [p.detach().clone() for p in model.parameters()]

    @pytest.mark.parametrize("name", REGISTERED_OPTIMIZERS)
    def test_save_and_resume_leave_the_run_unchanged(self, tmp_path, name):
        """A step-0 save and its resume leave the run as if it never saved."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        reference = self._train(*self._build(name))

        model, opt = self._build(name)
        manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt)
        manager.save(step=0)
        assert not any(o.state for o in manager.checkpointed_optimizers), (
            "the save left the getter's dummy state in an optimizer"
        )
        saved = self._train(model, opt)

        model2, opt2 = self._build(name)
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2).load()
        resumed = self._train(model2, opt2)

        for ref, a, b in zip(reference, saved, resumed, strict=True):
            assert torch.equal(ref, a), "saving at step 0 changed the run"
            assert torch.equal(ref, b), "resuming from the step-0 checkpoint changed the run"

    @pytest.mark.parametrize("name", REGISTERED_OPTIMIZERS)
    def test_the_checkpoint_holds_no_optimizer_state(self, tmp_path, name):
        """The step-0 checkpoint has no optimizer entry."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build(name)
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt).save(step=0)
        keys = dcp.FileSystemReader(str(tmp_path / "step_0")).read_metadata().state_dict_metadata
        assert keys, "fixture: the checkpoint should hold the model"
        assert not [k for k in keys if k.startswith("optimizer")], "the save wrote the optimizer"

    def test_inner_optimizer_state_alone_is_saved(self, tmp_path):
        """A save writes the optimizer when only Muon's inner AdamW holds state."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build("muon")
        tokens = torch.randint(0, 256, (2, 32), generator=torch.Generator().manual_seed(1))
        logits = model(tokens)
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens.flatten()).backward()
        opt._adam.step()
        assert opt._adam.state and not opt.state, "fixture: only the inner AdamW should hold state"

        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt).save(step=1)
        keys = dcp.FileSystemReader(str(tmp_path / "step_1")).read_metadata().state_dict_metadata
        assert [k for k in keys if k.startswith("optimizer.state.")], "no optimizer state saved"

    def _load_model_only(self, tmp_path, name, train_step=None):
        """Load a weights-only checkpoint, plus a train state at ``train_step`` if given."""
        import logging

        from torch.distributed.checkpoint.state_dict import get_model_state_dict

        from kempnerforge.checkpoint.manager import CheckpointManager

        source, _ = self._build(name)
        step_dir = tmp_path / "pretrained"
        dcp.save({"model": get_model_state_dict(source)}, checkpoint_id=str(step_dir))
        if train_step is not None:
            torch.save(
                build_train_state(step=train_step, tokens_seen=0), step_dir / "train_state.pt"
            )

        torch.manual_seed(1)
        model = Transformer(self.MODEL_CONFIG)
        opt = build_optimizer(model, OptimizerConfig(name=name, lr=1e-3, fused=False))
        manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt)
        records: list[logging.LogRecord] = []

        class _CaptureHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        target = logging.getLogger("kempnerforge.checkpoint.manager")
        capture = _CaptureHandler(level=logging.WARNING)
        target.addHandler(capture)
        try:
            loaded = manager.load(path=str(step_dir))
        finally:
            target.removeHandler(capture)
        warnings = [r.getMessage() for r in records]
        return source, model, manager.checkpointed_optimizers, loaded, warnings

    @pytest.mark.parametrize("name", REGISTERED_OPTIMIZERS)
    def test_a_checkpoint_without_an_optimizer_loads_like_a_pretrained_model(self, tmp_path, name):
        """A weights-only checkpoint loads with a fresh optimizer and no warning."""
        source, model, optimizers, loaded, warnings = self._load_model_only(tmp_path, name)
        assert loaded == (0, 0, {})
        for want, got in zip(source.parameters(), model.parameters(), strict=True):
            assert torch.equal(want, got), "the load did not restore the weights"
        assert not any(o.state for o in optimizers), "the optimizer should start fresh"
        assert not warnings, f"nothing was lost at step 0, yet: {warnings}"

    @pytest.mark.parametrize("name", REGISTERED_OPTIMIZERS)
    def test_past_step_zero_a_missing_optimizer_is_warned_about(self, tmp_path, name):
        """Past step 0, a checkpoint without an optimizer loads with a warning."""
        _, _, optimizers, loaded, warnings = self._load_model_only(tmp_path, name, train_step=5)
        assert loaded[0] == 5
        assert not any(o.state for o in optimizers), "the optimizer should start fresh"
        assert len(warnings) == 1 and "no optimizer state at step 5" in warnings[0], warnings

    @pytest.mark.parametrize("name", REGISTERED_OPTIMIZERS)
    def test_loading_it_empties_an_optimizer_that_has_stepped(self, tmp_path, name):
        """Loading the step-0 checkpoint returns a stepped optimizer to its freshly built state."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build(name)
        manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt)
        manager.save(step=0)
        initial = [p.detach().clone() for p in model.parameters()]
        self._train(model, opt)
        assert all(o.state for o in manager.checkpointed_optimizers), "fixture: no state to empty"

        manager.load(path=str(tmp_path / "step_0"))
        _, fresh = self._build(name)
        assert opt.state_dict() == fresh.state_dict(), "the load left the optimizer partly stepped"
        for before, p in zip(initial, model.parameters(), strict=True):
            assert torch.equal(before, p), "the load did not restore the initial weights"


class TestResumeWithoutTrainState:
    """A checkpoint that holds optimizer state resumes only together with its ``train_state.pt``."""

    @staticmethod
    def _build(seed, ckpt_dir, load_path=None):
        from kempnerforge.checkpoint.manager import CheckpointManager

        torch.manual_seed(seed)
        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        config = CheckpointConfig(dir=str(ckpt_dir), load_path=load_path)
        return model, optimizer, CheckpointManager(config, model, optimizer)

    def _saved_without_train_state(self, tmp_path, lost=("train_state.pt",)):
        """A step-500 checkpoint of a stepped run whose files in ``lost`` are gone."""
        model, optimizer, manager = self._build(0, tmp_path / "run")
        model(torch.ones(2, 4)).sum().backward()
        optimizer.step()
        manager.save(step=500, tokens_seen=1_000_000)
        step_dir = tmp_path / "run" / "step_500"
        for name in lost:
            (step_dir / name).unlink()
        return model, step_dir

    @staticmethod
    def _logged(call):
        """Run ``call`` and return its result and the manager's records as (level, message)."""
        import logging

        records: list[logging.LogRecord] = []

        class _Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        target = logging.getLogger("kempnerforge.checkpoint.manager")
        handler, prior_level = _Capture(level=logging.INFO), target.level
        target.addHandler(handler)
        target.setLevel(logging.INFO)
        try:
            result = call()
        finally:
            target.removeHandler(handler)
            target.setLevel(prior_level)
        return result, [(r.levelname, r.getMessage()) for r in records]

    @staticmethod
    def _fresh_start(ckpt_dir):
        """The record of a load that found no ``train_state.pt`` in ``ckpt_dir``."""
        return (
            "INFO",
            f"{ckpt_dir} has no train_state.pt; the step counter, token count, LR schedule, "
            f"data position and RNG state start fresh at step 0",
        )

    @pytest.mark.parametrize(
        "lost",
        [("train_state.pt",), ("train_state.pt", "metadata.json")],
        ids=["train_state_lost", "cut_short_before_both"],
    )
    @pytest.mark.parametrize(
        ("via", "exclude"),
        [("latest", None), ("resolved_path", None), ("load_path", None), ("load_path", ["model"])],
    )
    def test_loading_its_optimizer_state_is_refused_before_anything_loads(
        self, tmp_path, via, exclude, lost
    ):
        """Auto-resume (``latest`` or the path it resolved) and ``load_path`` all refuse it.

        A save cut short after its shards has written neither ``train_state.pt`` nor
        ``metadata.json``, so a missing ``metadata.json`` does not make it an import.
        """
        _, step_dir = self._saved_without_train_state(tmp_path, lost)
        if via == "load_path":
            model, optimizer, manager = self._build(1, tmp_path / "fresh", str(step_dir))
        else:
            model, optimizer, manager = self._build(1, tmp_path / "run")
        before = [p.detach().clone() for p in model.parameters()]

        refused = f"Cannot resume {step_dir}: it holds optimizer state but no train_state.pt"
        path = str(step_dir) if via == "resolved_path" else None
        with pytest.raises(FileNotFoundError, match=re.escape(refused)):
            manager.load(path=path, exclude_keys=exclude)

        for want, got in zip(before, model.parameters(), strict=True):
            assert torch.equal(want, got), "the refused load changed the weights"
        assert not optimizer.state, "the refused load filled the optimizer"

    def test_its_weights_alone_load_at_step_zero_and_say_what_starts_fresh(self, tmp_path):
        """Excluding the optimizer loads the weights, as a warm start from them does."""
        source, step_dir = self._saved_without_train_state(tmp_path)
        model, optimizer, manager = self._build(1, tmp_path / "fresh", str(step_dir))

        loaded, records = self._logged(lambda: manager.load(exclude_keys=["optimizer"]))

        assert loaded == (0, 0, {})
        for want, got in zip(source.parameters(), model.parameters(), strict=True):
            assert torch.equal(want, got), "the weights were not loaded"
        assert not optimizer.state, "the optimizer should start fresh"
        assert self._fresh_start(step_dir) in records, records

    def test_a_checkpoint_without_an_optimizer_says_what_starts_fresh(self, tmp_path):
        """A weights-only checkpoint, like an ``hf-to-dcp`` import, loads at step 0 and says so."""
        from torch.distributed.checkpoint.state_dict import get_model_state_dict

        source, _, _ = self._build(0, tmp_path / "unused")
        imported = tmp_path / "pretrained"
        dcp.save({"model": get_model_state_dict(source)}, checkpoint_id=str(imported))
        model, optimizer, manager = self._build(1, tmp_path / "fresh", str(imported))

        loaded, records = self._logged(manager.load)

        assert loaded == (0, 0, {})
        for want, got in zip(source.parameters(), model.parameters(), strict=True):
            assert torch.equal(want, got), "the weights were not loaded"
        assert not optimizer.state, "the optimizer should start fresh"
        assert [message for level, message in records if level != "INFO"] == []
        assert self._fresh_start(imported) in records, records


def _load_with_a_stale_view(rank: int, world: int, port: int, ckpt_dir: str, stale: int) -> None:
    """Save on every rank, then load while rank ``stale`` cannot see ``train_state.pt``."""
    from datetime import timedelta
    from unittest.mock import patch

    from kempnerforge.checkpoint.manager import CheckpointManager

    with gloo_group(rank, world, port, timeout=timedelta(seconds=30)):
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model(torch.ones(2, 4)).sum().backward()
        optimizer.step()
        manager = CheckpointManager(CheckpointConfig(dir=ckpt_dir), model, optimizer)
        manager.save(step=3, tokens_seen=30)
        exists = Path.exists

        def stale_exists(path: Path) -> bool:
            return False if rank == stale and path.name == "train_state.pt" else exists(path)

        with patch.object(Path, "exists", stale_exists):
            if stale == 0:
                refused = "holds optimizer state but no train_state.pt"
                with pytest.raises(FileNotFoundError, match=refused):
                    manager.load()
            else:
                assert manager.load() == (3, 30, {})


class TestResumeWithoutTrainStateAcrossRanks:
    """Every rank takes rank 0's view of ``train_state.pt``, so they refuse or load together."""

    @pytest.mark.parametrize("stale", [0, 1], ids=["rank_0_sees_none", "rank_1_sees_none"])
    def test_every_rank_follows_rank_zero(self, tmp_path, stale):
        """No rank raises alone and leaves the others waiting in a collective."""
        spawn(_load_with_a_stale_view, 2, str(tmp_path), stale)


class _Unprintable(Exception):
    """An error whose message cannot be formatted."""

    def __str__(self) -> str:
        raise RuntimeError("no message")


def _load_an_unreadable_train_state(
    rank: int, world: int, port: int, ckpt_dir: str, how: str
) -> None:
    """Save on every rank, then load while rank 0 cannot read ``train_state.pt``."""
    import time
    from contextlib import nullcontext
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from kempnerforge.checkpoint import manager as mgr_mod
    from kempnerforge.checkpoint.manager import CheckpointManager

    with gloo_group(rank, world, port, timeout=timedelta(seconds=60)):
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model(torch.ones(2, 4)).sum().backward()
        optimizer.step()
        manager = CheckpointManager(CheckpointConfig(dir=ckpt_dir), model, optimizer)
        manager.save(step=3, tokens_seen=30)
        dist.barrier()
        path = Path(ckpt_dir) / "step_3" / "train_state.pt"
        if rank == 0 and how == "torn":
            path.write_bytes(path.read_bytes()[:100])
        dist.barrier()
        error, reason = {
            "torn": (RuntimeError, "PytorchStreamReader"),
            "foreign": (PermissionError, "Refusing to load"),
            "unprintable": (_Unprintable, ""),
        }[how]
        if rank != 0:
            if how == "unprintable":
                reason = "<unprintable _Unprintable>"
            reason = f"Rank 0 could not read {path}: {error.__name__}: {reason}"
            error = RuntimeError
        uid = os.getuid() + (1 if rank == 0 and how == "foreign" else 0)
        raising = (
            patch.object(mgr_mod, "_load_train_state", side_effect=_Unprintable())
            if rank == 0 and how == "unprintable"
            else nullcontext()
        )
        start = time.monotonic()
        with (
            patch("os.getuid", return_value=uid),
            raising,
            pytest.raises(error, match=re.escape(reason) if reason else None),
        ):
            manager.load()
        assert time.monotonic() - start < 20


class TestUnreadableTrainStateAcrossRanks:
    """A ``train_state.pt`` rank 0 cannot read fails every rank at once (#546)."""

    @pytest.mark.parametrize("how", ["torn", "foreign", "unprintable"])
    def test_every_rank_raises_rank_zeros_error(self, tmp_path, how):
        """Rank 0 raises its own error; rank 1 names it, instead of waiting for the timeout."""
        spawn(_load_an_unreadable_train_state, 2, str(tmp_path), how)


def _refuse_on_one_stage(
    rank: int, world: int, port: int, ckpt_dir: str, refusing: int, scope: str | None
) -> None:
    """Save one pipeline stage per rank, then load with stage ``refusing`` under SGD."""
    from datetime import timedelta

    import torch.distributed as dist

    from kempnerforge.checkpoint.manager import CheckpointManager

    with gloo_group(rank, world, port, timeout=timedelta(seconds=30)):
        stages = [dist.new_group([r]) for r in range(world)]

        def manager(optimizer_name: str) -> tuple[torch.nn.Module, CheckpointManager]:
            torch.manual_seed(rank)
            model = torch.nn.Linear(4, 4)
            optimizer = (
                torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
                if optimizer_name == "sgd"
                else torch.optim.AdamW(model.parameters(), lr=1e-3)
            )
            model(torch.ones(2, 4)).sum().backward()
            optimizer.step()
            optimizer.zero_grad()
            config = CheckpointConfig(dir=ckpt_dir)
            return model, CheckpointManager(
                config,
                model,
                optimizer,
                process_group=stages[rank],
                pp_rank=rank,
                weight_decay_scope=scope,
            )

        manager("adamw")[1].save(step=3)
        model, loader = manager("sgd" if rank == refusing else "adamw")
        before = model.weight.detach().clone()
        expected = (
            "holds another optimizer's state"
            if rank == refusing
            else rf"Checkpoint load failed on ranks \[{refusing}\]"
        )
        with pytest.raises(RuntimeError, match=expected):
            loader.load()
        assert torch.equal(model.weight, before), "a refused load changed the model"


def _resume_with_a_torn_stage(rank: int, world: int, port: int, ckpt_dir: str, case: str) -> None:
    """Save steps 10 and 20 one stage per rank, then resume step 20 in ``case``.

    ``stage_0_torn`` and ``stage_1_torn`` drop that stage's step-20 shards, so every rank must
    resume step 10; with ``rank_1_skewed`` nothing is dropped but rank 1 cannot see stage 1's
    step-20 ``.metadata``, so every rank must resume step 20, as rank 0 sees it; with
    ``rank_1_cannot_see_dir`` rank 1 cannot see step 20 at all, and every rank resumes it. With
    ``rank_0_cannot_list`` stage 1's shards are dropped and rank 0 cannot list the checkpoint
    directory, so rank 0 raises its error and rank 1 an error naming it. ``dcp_excluded`` drops
    stage 1's shards, hides step 20 from rank 1 and loads the train state alone, so every rank
    resumes step 20's train state with its weights untouched.
    """
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from kempnerforge.checkpoint.manager import CheckpointManager

    with gloo_group(rank, world, port, timeout=timedelta(seconds=30)):
        stages = [dist.new_group([r]) for r in range(world)]

        def manager() -> tuple[torch.nn.Module, CheckpointManager]:
            torch.manual_seed(rank)
            model = torch.nn.Linear(4, 4)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            config = CheckpointConfig(dir=ckpt_dir)
            return model, CheckpointManager(
                config, model, optimizer, process_group=stages[rank], pp_rank=rank
            )

        model, saver = manager()
        saver.save(step=10, tokens_seen=100)
        at_10 = model.weight.detach().clone()
        with torch.no_grad():
            model.weight.add_(1.0)
        saver.save(step=20, tokens_seen=200)
        at_20 = model.weight.detach().clone()
        hidden = Path(ckpt_dir) / "step_20" / "pp1" / ".metadata"
        dist.barrier()
        torn = {"stage_0_torn": 0, "stage_1_torn": 1, "rank_0_cannot_list": 1, "dcp_excluded": 1}
        torn = torn.get(case)
        if rank == torn:
            (Path(ckpt_dir) / "step_20" / f"pp{rank}" / ".metadata").unlink()
        dist.barrier()

        model, loader = manager()
        with torch.no_grad():
            model.weight.zero_()
        exists, iterdir = Path.exists, Path.iterdir
        skewed = case == "rank_1_skewed" and rank == 1
        blind = case in ("rank_1_cannot_see_dir", "dcp_excluded") and rank == 1
        unlisted = case == "rank_0_cannot_list" and rank == 0
        step_20 = Path(ckpt_dir) / "step_20"

        def view(path: Path) -> bool:
            if (skewed and path == hidden) or (blind and path == step_20):
                return False
            return exists(path)

        def listing(path: Path):
            if unlisted and path == Path(ckpt_dir):
                raise PermissionError(13, "Permission denied", str(path))
            return iterdir(path)

        resume = str(step_20)
        exclude = ["model", "optimizer"] if case == "dcp_excluded" else None
        with patch.object(Path, "exists", view), patch.object(Path, "iterdir", listing):
            if case == "rank_0_cannot_list":
                expected_error = PermissionError if rank == 0 else RuntimeError
                reason = "Permission denied" if rank == 0 else "Rank 0 could not pick"
                with pytest.raises(expected_error, match=reason):
                    loader.load(path=resume, exact_resume=True)
                return
            step, tokens, _ = loader.load(path=resume, exclude_keys=exclude, exact_resume=True)
        expected = {
            "rank_1_skewed": (20, 200, at_20),
            "rank_1_cannot_see_dir": (20, 200, at_20),
            "dcp_excluded": (20, 200, torch.zeros_like(at_20)),
        }.get(case, (10, 100, at_10))
        assert (step, tokens) == expected[:2], f"rank {rank} resumed step {step}"
        assert torch.equal(model.weight, expected[2]), f"rank {rank} loaded another step's weights"


class TestTornStageAcrossRanks:
    """Rank 0 picks the step an exact resume loads, so every stage resumes the same one."""

    @pytest.mark.parametrize(
        "case",
        [
            "stage_0_torn",
            "stage_1_torn",
            "rank_1_skewed",
            "rank_1_cannot_see_dir",
            "rank_0_cannot_list",
            "dcp_excluded",
        ],
    )
    def test_every_stage_resumes_the_same_step(self, tmp_path, case):
        """No stage loads a step another stage does not, whatever its own view."""
        spawn(_resume_with_a_torn_stage, 2, str(tmp_path), case)


def _load_with_a_blind_rank(rank: int, world: int, port: int, ckpt_dir: str, case: str) -> None:
    """Save step 5, then load it in ``case`` while rank 1 cannot see the checkpoint it names."""
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from kempnerforge.checkpoint.manager import CheckpointManager

    with gloo_group(rank, world, port, timeout=timedelta(seconds=30)):
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model(torch.ones(2, 4)).sum().backward()
        optimizer.step()
        CheckpointManager(CheckpointConfig(dir=ckpt_dir), model, optimizer).save(5, 50)
        saved = model.weight.detach().clone()
        dist.barrier()

        step_5 = Path(ckpt_dir) / "step_5"
        if case == "bare_latest":
            config, hidden, kwargs = CheckpointConfig(dir=ckpt_dir), Path(ckpt_dir) / "latest", {}
        elif case == "named_path":
            config, hidden, kwargs = CheckpointConfig(dir=ckpt_dir), step_5, {"path": str(step_5)}
        else:
            config = CheckpointConfig(dir=str(Path(ckpt_dir) / "new_run"), load_path=str(step_5))
            hidden = step_5
            weights_only = {"exclude_keys": ["optimizer", "train_state"]}
            kwargs = weights_only if case == "weights_only" else {}
        with torch.no_grad():
            model.weight.zero_()
        loader = CheckpointManager(config, model, torch.optim.AdamW(model.parameters(), lr=1e-3))
        exists = Path.exists

        def view(path: Path) -> bool:
            return False if rank == 1 and path == hidden else exists(path)

        with patch.object(Path, "exists", view):
            step, tokens, _ = loader.load(**kwargs)
        expected = (0, 0) if case == "weights_only" else (5, 50)
        assert (step, tokens) == expected, f"rank {rank} loaded step {step}"
        assert torch.equal(model.weight, saved), f"rank {rank} did not load the saved weights"


class TestBlindRankLoadsWhatRankZeroResolves:
    """Every load takes the checkpoint rank 0 resolves, so a rank that cannot see it does not
    fail alone or start from scratch while the others load."""

    @pytest.mark.parametrize("case", ["warm_start", "weights_only", "named_path", "bare_latest"])
    def test_every_rank_loads_the_checkpoint(self, tmp_path, case):
        spawn(_load_with_a_blind_rank, 2, str(tmp_path), case)


class TestOptimizerChecksAcrossStages:
    """Under pipeline parallelism each stage checks its own optimizer state, so they agree."""

    @pytest.mark.parametrize("scope", [None, "exclude_norms_and_biases"], ids=["plain", "scope"])
    @pytest.mark.parametrize("refusing", [0, 1], ids=["stage_0_refuses", "stage_1_refuses"])
    def test_every_rank_refuses_when_one_stage_does(self, tmp_path, refusing, scope):
        """No rank goes on to load while another has refused, whatever the manager records."""
        spawn(_refuse_on_one_stage, 2, str(tmp_path), refusing, scope)

    def test_a_stage_without_saved_optimizer_state_resumes_with_the_others(self, tmp_path):
        """A stage whose checkpoint holds no optimizer state still meets the other stages."""
        spawn(_resume_with_one_stage_unstepped, 2, str(tmp_path))


def _resume_with_one_stage_unstepped(rank: int, world: int, port: int, ckpt_dir: str) -> None:
    """Save stage 0 after a step and stage 1 before any, then resume both stages.

    Stage 1's checkpoint holds no optimizer state, so only stage 0 restores any; both stages
    must still meet in the load's agreements and return the saved step and state.
    """
    from datetime import timedelta

    import torch.distributed as dist

    from kempnerforge.checkpoint.manager import CheckpointManager

    with gloo_group(rank, world, port, timeout=timedelta(seconds=30)):
        stages = [dist.new_group([r]) for r in range(world)]

        def manager(seed: int, step: bool):
            torch.manual_seed(seed)
            model = torch.nn.Linear(4, 4)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            if step:
                model(torch.ones(2, 4)).sum().backward()
                optimizer.step()
                optimizer.zero_grad()
            config = CheckpointConfig(dir=ckpt_dir)
            return (
                model,
                optimizer,
                CheckpointManager(
                    config, model, optimizer, process_group=stages[rank], pp_rank=rank
                ),
            )

        model, optimizer, saver = manager(seed=rank, step=rank == 0)
        saver.save(step=3)
        resumed, resumed_optimizer, loader = manager(seed=rank + 2, step=False)
        step, _, _ = loader.load()
        assert step == 3
        assert torch.equal(resumed.weight, model.weight)
        if rank == 0:
            _assert_same_state_dict(
                optimizer.state_dict()["state"], resumed_optimizer.state_dict()["state"]
            )
        else:
            assert not resumed_optimizer.state


def _assert_same_state_dict(expected, actual, where="state_dict"):
    """Assert two optimizer ``state_dict()``s hold the same values, tensors bit for bit."""
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor) and torch.equal(expected, actual), where
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys(), f"{where}: keys {set(expected) ^ set(actual)}"
        for key in expected:
            _assert_same_state_dict(expected[key], actual[key], f"{where}[{key!r}]")
    elif isinstance(expected, list | tuple):
        assert len(expected) == len(actual), f"{where}: lengths differ"
        for i, (e, a) in enumerate(zip(expected, actual, strict=True)):
            _assert_same_state_dict(e, a, f"{where}[{i}]")
    else:
        assert expected == actual, f"{where}: {expected!r} != {actual!r}"


class TestCheckpointEveryOptimizer:
    """Saving and resuming keep every registered optimizer's state exactly."""

    MODEL_CONFIG = ModelConfig(dim=64, n_layers=2, n_heads=2, vocab_size=256, max_seq_len=64)

    def _build(self, name, seed):
        torch.manual_seed(seed)
        model = Transformer(self.MODEL_CONFIG)
        return model, build_optimizer(model, OptimizerConfig(name=name, lr=1e-3, fused=False))

    @staticmethod
    def _batches(n):
        g = torch.Generator().manual_seed(1)
        return [torch.randint(0, 256, (2, 32), generator=g) for _ in range(n)]

    @staticmethod
    def _train(model, opt, batches):
        for tokens in batches:
            logits = model(tokens)
            torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens.flatten()).backward()
            opt.step()
            opt.zero_grad()

    @pytest.mark.parametrize("name", REGISTERED_OPTIMIZERS)
    def test_saving_leaves_the_optimizer_unchanged(self, tmp_path, name):
        """Saves at step 0 and mid-run change neither the optimizer's state nor the run."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        batches = self._batches(4)
        reference, ref_opt = self._build(name, seed=0)
        self._train(reference, ref_opt, batches)

        model, opt = self._build(name, seed=0)
        manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt)
        for step, segment in ((0, batches[:2]), (2, batches[2:])):
            before = copy.deepcopy(opt.state_dict())
            manager.save(step=step)
            _assert_same_state_dict(before, opt.state_dict(), f"after save(step={step})")
            self._train(model, opt, segment)

        _assert_same_state_dict(ref_opt.state_dict(), opt.state_dict())
        for (n, ref), p in zip(reference.named_parameters(), model.parameters(), strict=True):
            assert torch.equal(ref, p), f"{n} differs from the run that never saved"

    @pytest.mark.parametrize("name", REGISTERED_OPTIMIZERS)
    def test_resume_restores_the_optimizer_exactly(self, tmp_path, name):
        """A resume restores the saved optimizer state bit for bit and continues the run exactly."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        batches = self._batches(4)
        reference, ref_opt = self._build(name, seed=0)
        self._train(reference, ref_opt, batches)

        model, opt = self._build(name, seed=0)
        self._train(model, opt, batches[:2])
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt).save(step=2)

        model2, opt2 = self._build(name, seed=1)
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2).load()
        _assert_same_state_dict(opt.state_dict(), opt2.state_dict(), "after the load")
        self._train(model2, opt2, batches[2:])

        _assert_same_state_dict(ref_opt.state_dict(), opt2.state_dict())
        for (n, ref), p in zip(reference.named_parameters(), model2.parameters(), strict=True):
            assert torch.equal(ref, p), f"{n} differs from the uninterrupted run"


class TestScheduleFreeCheckpoint:
    """What a schedule-free checkpoint holds, and what a resume from one restores."""

    MODEL_CONFIG = ModelConfig(dim=64, n_layers=2, n_heads=2, vocab_size=256, max_seq_len=64)

    def _build(self, seed):
        torch.manual_seed(seed)
        model = Transformer(self.MODEL_CONFIG)
        config = OptimizerConfig(name="schedule_free_adamw", lr=1e-2, fused=False)
        return model, build_optimizer(model, config)

    @staticmethod
    def _train(model, opt, steps):
        g = torch.Generator().manual_seed(1)
        for _ in range(steps):
            tokens = torch.randint(0, 256, (2, 32), generator=g)
            logits = model(tokens)
            torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens.flatten()).backward()
            opt.step()
            opt.zero_grad()

    @staticmethod
    def _points(model, opt):
        y = [p.detach().clone() for p in model.parameters()]
        x = [opt.state[p]["x"].clone() for p in model.parameters()]
        assert not all(torch.equal(a, b) for a, b in zip(x, y, strict=True)), "fixture: x == y"
        return x, y

    @pytest.mark.parametrize("mode", [AsyncCheckpointMode.disabled, AsyncCheckpointMode.async_])
    def test_the_model_entry_is_x_and_the_run_stays_at_y(self, tmp_path, mode):
        """``save`` writes x as the model and returns with the parameters at y, bit for bit."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build(0)
        self._train(model, opt, 4)
        x, y = self._points(model, opt)
        config = CheckpointConfig(dir=str(tmp_path), async_mode=mode)
        manager = CheckpointManager(config, model, opt)
        manager.save(step=4)
        assert all(torch.equal(a, p) for a, p in zip(y, model.parameters(), strict=True))
        manager.wait()

        torch.manual_seed(5)
        fresh = Transformer(self.MODEL_CONFIG)
        dummy = torch.optim.SGD(fresh.parameters(), lr=0.0)
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), fresh, dummy).load(
            exclude_keys=["optimizer"]
        )
        assert all(torch.equal(a, p) for a, p in zip(x, fresh.parameters(), strict=True))

    def test_a_resume_puts_the_parameters_back_at_y(self, tmp_path):
        """Loading the optimizer rebuilds y from z and x, the exact point the run trained at."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build(0)
        self._train(model, opt, 4)
        _, y = self._points(model, opt)
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt).save(step=4)

        model2, opt2 = self._build(1)
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2).load()
        assert all(torch.equal(a, p) for a, p in zip(y, model2.parameters(), strict=True))

    def test_a_save_that_fails_inside_the_swap_leaves_the_run_at_y(self, tmp_path, monkeypatch):
        """An error while the parameters hold x still puts every one back at y."""
        from kempnerforge.checkpoint import manager as mgr_mod
        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build(0)
        self._train(model, opt, 4)
        _, y = self._points(model, opt)

        def fail(*args, **kwargs):
            raise RuntimeError("state dict failed")

        monkeypatch.setattr(mgr_mod, "get_optimizer_state_dict", fail)
        manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt)
        with pytest.raises(RuntimeError, match="state dict failed"):
            manager.save(step=4)
        assert all(torch.equal(a, p) for a, p in zip(y, model.parameters(), strict=True))

    def test_a_save_whose_swap_in_fails_partway_leaves_the_run_at_y(self, tmp_path):
        """A swap to x that raises after moving some parameters leaves every one at y."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build(0)
        self._train(model, opt, 4)
        _, y = self._points(model, opt)
        params = list(model.parameters())

        def swap_half_then_fail():
            for p in params[: len(params) // 2]:
                p.data.copy_(opt.state[p]["x"])
            raise RuntimeError("swap failed")

        opt.eval_params = swap_half_then_fail
        manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt)
        with pytest.raises(RuntimeError, match="swap failed"):
            manager.save(step=4)
        assert all(torch.equal(a, p) for a, p in zip(y, params, strict=True))

    def test_a_checkpoint_from_before_the_per_parameter_step_is_refused(self, tmp_path):
        """A checkpoint saved without each parameter's ``step`` cannot continue the run."""
        from kempnerforge.checkpoint.manager import CheckpointManager

        model, opt = self._build(0)
        self._train(model, opt, 2)
        for state in opt.state.values():
            del state["step"]
        CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, opt).save(step=2)

        model2, opt2 = self._build(1)
        with pytest.raises(RuntimeError, match=r"saved without \['step'\]"):
            CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model2, opt2).load()


class TestComponentSwapOnResume:
    def test_resume_into_a_different_component_is_rejected(self, tmp_path):
        """A resume that builds a component with other parameter names is refused before
        any tensor is read, rather than training a mismatched model."""
        import pytest

        from kempnerforge.checkpoint.manager import CheckpointManager
        from kempnerforge.config.schema import AdapterConfig
        from kempnerforge.model.adapter import build_adapter

        ckpt_dir = str(tmp_path / "ckpt")
        saved = build_adapter(AdapterConfig(type="linear"), in_dim=8, out_dim=4)
        opt = build_optimizer(saved, OptimizerConfig(lr=1e-3, fused=False))
        CheckpointManager(CheckpointConfig(dir=ckpt_dir), saved, opt).save(step=1)

        resumed = build_adapter(AdapterConfig(type="mlp_2layer"), in_dim=8, out_dim=4)
        opt2 = build_optimizer(resumed, OptimizerConfig(lr=1e-3, fused=False))
        with pytest.raises(ValueError, match="model tensors this run's model does not have"):
            CheckpointManager(CheckpointConfig(dir=ckpt_dir), resumed, opt2).load()

    def test_resume_into_a_subset_component_is_refused(self, tmp_path):
        """A component whose parameter names are a subset of the saved ones used to load
        silently, caught only when the plugins list differed. The model check refuses it
        whatever the list; another list is refused first, by the plugins check."""
        import pytest

        import kempnerforge.training.entry as entry
        from kempnerforge.checkpoint.manager import CheckpointManager
        from kempnerforge.config.schema import JobConfig

        class Big(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj1 = torch.nn.Linear(8, 8)
                self.proj2 = torch.nn.Linear(8, 4)

        class Small(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj1 = torch.nn.Linear(8, 8)

        config = JobConfig(checkpoint=CheckpointConfig(dir=str(tmp_path / "ckpt")))
        big = Big()
        manager = CheckpointManager(config.checkpoint, big, torch.optim.AdamW(big.parameters()))
        manager.save(step=7, extra={"plugins": ["pkg.big_components"]})
        manager.wait()

        small = Small()
        resumed = CheckpointManager(config.checkpoint, small, torch.optim.AdamW(small.parameters()))
        extra = r"holds 2 model tensors this run's model does not have, such as \['model\.proj2\."
        with pytest.raises(ValueError, match=extra):
            resumed.load()
        with pytest.raises(ValueError, match="saved with plugins"):
            entry.restore_checkpoint(config, small, None, resumed)
        config.plugins = ["pkg.big_components"]
        with pytest.raises(ValueError, match=extra):
            entry.restore_checkpoint(config, small, None, resumed)

    def test_resume_into_a_superset_component_is_refused_before_dcp_reads_it(self, tmp_path):
        """The model check refuses a parameter the checkpoint lacks, but the plugins list is
        compared first, so the refusal names the lists instead of the missing tensors."""
        import kempnerforge.training.entry as entry
        from kempnerforge.checkpoint.manager import CheckpointManager
        from kempnerforge.config.schema import JobConfig

        class Big(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj1 = torch.nn.Linear(8, 8)
                self.proj2 = torch.nn.Linear(8, 4)

        class Small(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj1 = torch.nn.Linear(8, 8)

        config = JobConfig(checkpoint=CheckpointConfig(dir=str(tmp_path / "ckpt")))
        small = Small()
        manager = CheckpointManager(config.checkpoint, small, torch.optim.AdamW(small.parameters()))
        manager.save(step=7, extra={"plugins": []})
        manager.wait()

        big = Big()
        resumed = CheckpointManager(config.checkpoint, big, torch.optim.AdamW(big.parameters()))
        config.plugins = ["pkg.big_components"]
        with pytest.raises(ValueError, match=r"saved with plugins = \[\], but this run sets"):
            entry.restore_checkpoint(config, big, None, resumed)


WEIGHT_DECAY = 0.5
DEFAULT_SCOPE, ALL_SCOPE = "exclude_norms_and_biases", "all"


class _ReachedTheModel(Exception):
    """Raised in place of the model load, to observe that a load got past every check."""


class TestWeightDecayScopeOnResume:
    """A resume that restores optimizer state refuses one saved under another scope."""

    MODEL_CONFIG = ModelConfig(dim=64, n_layers=2, n_heads=2, vocab_size=256, max_seq_len=64)

    def _build(self, name, scope, seed):
        torch.manual_seed(seed)
        model = Transformer(self.MODEL_CONFIG)
        config = OptimizerConfig(
            name=name, lr=1e-3, weight_decay=WEIGHT_DECAY, weight_decay_scope=scope, fused=False
        )
        return model, build_optimizer(model, config)

    @staticmethod
    def _train(model, opt, steps):
        g = torch.Generator().manual_seed(1)
        for _ in range(steps):
            tokens = torch.randint(0, 256, (2, 32), generator=g)
            logits = model(tokens)
            torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens.flatten()).backward()
            opt.step()
            opt.zero_grad()

    @staticmethod
    def _manager(tmp_path, model, opt, scope):
        from kempnerforge.checkpoint.manager import CheckpointManager

        return CheckpointManager(
            CheckpointConfig(dir=str(tmp_path)), model, opt, weight_decay_scope=scope
        )

    def _save(self, tmp_path, name, scope, steps=3, record=True):
        model, opt = self._build(name, scope, seed=0)
        self._train(model, opt, steps)
        self._manager(tmp_path, model, opt, scope if record else None).save(step=steps)
        return tmp_path / f"step_{steps}"

    def _resume(self, tmp_path, name, scope):
        model, opt = self._build(name, scope, seed=1)
        return model, opt, self._manager(tmp_path, model, opt, scope)

    @staticmethod
    def _by_name(model, manager):
        names = {id(p): n for n, p in model.named_parameters()}
        decay, state = {}, {}
        for optimizer in manager.checkpointed_optimizers:
            for group in optimizer.param_groups:
                for p in group["params"]:
                    decay[names[id(p)]] = group["weight_decay"]
            for p, entries in optimizer.state.items():
                for key, value in entries.items():
                    copy_ = value.detach().clone() if torch.is_tensor(value) else value
                    state[(names[id(p)], key)] = copy_
        return decay, state

    def test_the_save_records_the_scope(self, tmp_path):
        """``metadata.json`` carries the scope the manager was built with."""
        step_dir = self._save(tmp_path, "adamw", ALL_SCOPE)
        assert json.loads((step_dir / "metadata.json").read_text())["weight_decay_scope"] == "all"

    @pytest.mark.parametrize(
        ("saved", "resumed"), [(DEFAULT_SCOPE, ALL_SCOPE), (ALL_SCOPE, DEFAULT_SCOPE)]
    )
    @pytest.mark.parametrize("name", REGISTERED_OPTIMIZERS)
    def test_a_different_scope_is_refused_before_anything_loads(
        self, tmp_path, name, saved, resumed
    ):
        """Every optimizer refuses a scope change both ways and leaves the live run untouched."""
        self._save(tmp_path, name, saved)
        model, _, manager = self._resume(tmp_path, name, resumed)
        before = [p.detach().clone() for p in model.parameters()]
        with pytest.raises(
            ValueError, match=f"weight_decay_scope='{saved}', but this run uses '{resumed}'"
        ):
            manager.load()
        for b, p in zip(before, model.parameters(), strict=True):
            assert torch.equal(b, p), "a refused load changed the model"
        assert not any(o.state for o in manager.checkpointed_optimizers)

    @pytest.mark.parametrize("scope", [DEFAULT_SCOPE, ALL_SCOPE])
    @pytest.mark.parametrize("name", REGISTERED_OPTIMIZERS)
    def test_the_same_scope_resumes_exactly(self, tmp_path, name, scope):
        """A resume under the saved scope restores all optimizer state and continues exactly."""
        model, opt = self._build(name, scope, seed=0)
        self._train(model, opt, 3)
        manager = self._manager(tmp_path, model, opt, scope)
        manager.save(step=3)
        decay, state = self._by_name(model, manager)
        self._train(model, opt, 2)
        reference = [p.detach().clone() for p in model.parameters()]

        model2, opt2, manager2 = self._resume(tmp_path, name, scope)
        manager2.load()
        decay2, state2 = self._by_name(model2, manager2)
        expected = {
            n: WEIGHT_DECAY if _should_decay(n, p, scope) else 0.0
            for n, p in model2.named_parameters()
        }
        assert decay == decay2 == expected
        assert state, "the saved optimizer held no state to compare"
        assert state2.keys() == state.keys()
        for key, value in state.items():
            if torch.is_tensor(value):
                assert torch.equal(state2[key], value), key
            else:
                assert state2[key] == value, key
        self._train(model2, opt2, 2)
        for a, b in zip(reference, model2.parameters(), strict=True):
            assert torch.equal(a, b), "the resumed run diverged from the uninterrupted one"

    def test_a_checkpoint_without_a_recorded_scope_counts_as_the_default(self, tmp_path):
        """A checkpoint written before the scope was recorded resumes only under the default."""
        self._save(tmp_path, "muon", DEFAULT_SCOPE, record=False)
        self._resume(tmp_path, "muon", DEFAULT_SCOPE)[2].load()
        with pytest.raises(ValueError, match=f"weight_decay_scope='{DEFAULT_SCOPE}'"):
            self._resume(tmp_path, "muon", ALL_SCOPE)[2].load()

    @pytest.mark.parametrize("resumed", [DEFAULT_SCOPE, ALL_SCOPE])
    @pytest.mark.parametrize("saved", [DEFAULT_SCOPE, ALL_SCOPE])
    @pytest.mark.parametrize("name", ["adamw", "muon"])
    def test_a_missing_metadata_file_is_refused_without_naming_a_scope(
        self, tmp_path, name, saved, resumed
    ):
        """A save stopped before ``metadata.json``, or a copy without it, records no scope.
        It used to count as the legacy scope, so a resume under the scope it was saved with
        was refused and the suggested one broke the optimizer: AdamW's first step raised
        KeyError 'betas', and Muon decayed the norms and biases."""
        (self._save(tmp_path, name, saved) / "metadata.json").unlink()
        model, _, manager = self._resume(tmp_path, name, resumed)
        before = [p.detach().clone() for p in model.parameters()]
        with pytest.raises(ValueError, match="has no metadata.json") as caught:
            manager.load()
        assert "was saved with" not in str(caught.value)
        assert 'exclude_from_loading=["optimizer"]' in str(caught.value)
        assert (
            "with checkpoint.resume_path unset, and a checkpoint.dir that holds no checkpoint"
            in str(caught.value)
        )
        for b, p in zip(before, model.parameters(), strict=True):
            assert torch.equal(b, p), "a refused load changed the model"
        assert not any(o.state for o in manager.checkpointed_optimizers)

    @pytest.mark.parametrize("name", ["adamw", "muon"])
    def test_the_route_a_missing_metadata_file_names_keeps_the_runs_groups(self, tmp_path, name):
        """Its weights with a fresh optimizer: every group as this run builds it."""
        (self._save(tmp_path, name, ALL_SCOPE) / "metadata.json").unlink()
        model, opt, manager = self._resume(tmp_path, name, DEFAULT_SCOPE)
        assert manager.load(exclude_keys=["optimizer"])[0] == 3
        decay, _ = self._by_name(model, manager)
        assert decay == {
            n: WEIGHT_DECAY if _should_decay(n, p, DEFAULT_SCOPE) else 0.0
            for n, p in model.named_parameters()
        }
        self._train(model, opt, 1)

    @pytest.mark.parametrize(
        "content",
        [
            b"\xff\xfe",
            b"{not json",
            b"null",
            b"[]",
            b'{"step": 3, "weight_decay_scope": "x"}',
            b"[" * 100_000 + b"]" * 100_000,
        ],
        ids=["bad-encoding", "bad-json", "null", "list", "unknown-scope", "too-deep"],
    )
    def test_a_metadata_file_without_a_valid_scope_record_is_refused(self, tmp_path, content):
        """Anything but a JSON object with a known scope fails the load with a clear error."""
        (self._save(tmp_path, "adamw", ALL_SCOPE) / "metadata.json").write_bytes(content)
        with pytest.raises(ValueError, match="Cannot check the weight_decay_scope"):
            self._resume(tmp_path, "adamw", ALL_SCOPE)[2].load()

    def test_an_unknown_recorded_scope_names_the_valid_ones(self, tmp_path):
        """The error for an unknown recorded scope lists the scopes that exist."""
        (self._save(tmp_path, "adamw", ALL_SCOPE) / "metadata.json").write_text(
            json.dumps({"step": 3, "weight_decay_scope": "norms"})
        )
        with pytest.raises(ValueError, match="'norms', which is not one of"):
            self._resume(tmp_path, "adamw", ALL_SCOPE)[2].load()

    def test_excluding_the_optimizer_skips_the_check(self, tmp_path):
        """A load that leaves out the optimizer state loads the model under any scope."""
        self._save(tmp_path, "muon", DEFAULT_SCOPE)
        model, _, manager = self._resume(tmp_path, "muon", ALL_SCOPE)
        before = [p.detach().clone() for p in model.parameters()]
        manager.load(exclude_keys=["optimizer"])
        assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters(), strict=True))
        assert not any(o.state for o in manager.checkpointed_optimizers)

    @pytest.mark.parametrize(
        ("saved", "resumed"), [(DEFAULT_SCOPE, ALL_SCOPE), (ALL_SCOPE, DEFAULT_SCOPE)]
    )
    def test_a_checkpoint_without_optimizer_state_loads_under_the_other_scope(
        self, tmp_path, saved, resumed
    ):
        """A step-0 checkpoint holds no optimizer state, so it loads with a fresh optimizer."""
        self._save(tmp_path, "adamw", saved, steps=0)
        model, opt, manager = self._resume(tmp_path, "adamw", resumed)
        step, _, _ = manager.load()
        assert step == 0
        saved_model, _ = self._build("adamw", saved, seed=0)
        for a, b in zip(saved_model.parameters(), model.parameters(), strict=True):
            assert torch.equal(a, b), "the model was not loaded"
        assert not any(o.state for o in manager.checkpointed_optimizers)
        decay, _ = self._by_name(model, manager)
        assert decay == {
            n: WEIGHT_DECAY if _should_decay(n, p, resumed) else 0.0
            for n, p in model.named_parameters()
        }
        self._train(model, opt, 1)
        assert opt.state, "the fresh optimizer did not step"

    @staticmethod
    def _as_rank(monkeypatch, manager, rank, holding=(), failing=(), sent=None):
        """Run ``manager`` as ``rank`` of two, with what the other rank reports scripted.

        ``holding`` and ``failing`` list the other ranks whose DCP index holds optimizer state
        or could not be read; ``sent`` is what rank 0's other broadcasts deliver to any other rank,
        and its broadcast of the checkpoint it resolved delivers the one the manager resolves.
        Returns the collectives issued, in order.
        """
        import kempnerforge.checkpoint.manager as mgr_mod

        calls: list[tuple] = []
        resolved = manager._resolve_load_path(None)

        def all_reduce(flags, group=None):
            calls.append(("all_reduce", group, flags.tolist()))
            for r in failing:
                flags[0, r] = 1
            for r in holding:
                flags[1, r] = 1

        def broadcast_object_list(objects, src):
            calls.append(("broadcast", src, list(objects)))
            if (
                rank != 0
                and isinstance(objects[0], dict)
                and objects[0].keys() == {"dir", "layout", "error"}
            ):
                objects[0] = {"dir": str(resolved), "layout": None, "error": None}
            elif rank != 0:
                objects[0] = sent

        monkeypatch.setattr(mgr_mod.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(mgr_mod.dist, "get_rank", lambda group=None: rank)
        monkeypatch.setattr(mgr_mod.dist, "get_world_size", lambda group=None: 2)
        monkeypatch.setattr(mgr_mod.dist, "all_reduce", all_reduce)
        monkeypatch.setattr(mgr_mod.dist, "broadcast_object_list", broadcast_object_list)
        manager._rank = rank
        manager._sync_group = "GLOO_GROUP"
        return calls

    @staticmethod
    def _past_the_path(calls: list[tuple]) -> list[tuple]:
        """The collectives after the first, rank 0's broadcast of the checkpoint it resolved."""
        kind, src, objects = calls[0]
        assert (kind, src) == ("broadcast", 0), calls[0]
        assert objects[0].keys() == {"dir", "layout", "error"}, calls[0]
        return calls[1:]

    @staticmethod
    def _stop_at_the_model_load(monkeypatch):
        """Make the load stop, with ``_ReachedTheModel``, once it starts loading the model."""
        import kempnerforge.checkpoint.manager as mgr_mod

        def reached(_model):
            raise _ReachedTheModel

        monkeypatch.setattr(mgr_mod, "get_model_state_dict", reached)

    @pytest.mark.parametrize("rank", [0, 1])
    @pytest.mark.parametrize(
        ("holds_here", "holds_elsewhere"),
        [(False, False), (True, False), (False, True), (True, True)],
        ids=["none", "here", "elsewhere", "both"],
    )
    def test_ranks_that_disagree_take_the_same_path(
        self, tmp_path, monkeypatch, rank, holds_here, holds_elsewhere
    ):
        """Every rank checks the scope when any rank restores optimizer state, and none otherwise.

        Each rank reports through one all-reduce on the manager's gloo group whether its DCP
        index holds optimizer state, so a rank whose own part holds none still refuses a
        scope mismatch when another rank's part holds some. Rank 0 broadcasts its read of
        ``metadata.json`` as a ``(record, error)`` tuple, which tells it apart from the
        train-state check's broadcast.
        """
        self._save(tmp_path, "adamw", DEFAULT_SCOPE, steps=3 if holds_here else 0)
        _, _, manager = self._resume(tmp_path, "adamw", ALL_SCOPE)
        calls = self._as_rank(
            monkeypatch,
            manager,
            rank,
            holding=[1 - rank] if holds_elsewhere else [],
            sent=({"weight_decay_scope": DEFAULT_SCOPE}, None),
        )
        self._stop_at_the_model_load(monkeypatch)
        if holds_here or holds_elsewhere:
            with pytest.raises(ValueError, match="but this run uses 'all'"):
                manager.load()
        else:
            with pytest.raises(_ReachedTheModel):
                manager.load()
        own = [[0, 0], [0, 0]]
        own[1][rank] = int(holds_here)
        assert self._past_the_path(calls)[0] == ("all_reduce", "GLOO_GROUP", own)
        scope_broadcasts = [c for c in calls if c[0] == "broadcast" and isinstance(c[2][0], tuple)]
        assert len(scope_broadcasts) == int(holds_here or holds_elsewhere)

    def test_a_rank_that_cannot_read_its_index_still_reports_before_raising(
        self, tmp_path, monkeypatch
    ):
        """A failed read still reaches the all-reduce, so the other ranks do not wait on it."""
        step_dir = self._save(tmp_path, "adamw", DEFAULT_SCOPE)
        (step_dir / ".metadata").unlink()
        _, _, manager = self._resume(tmp_path, "adamw", DEFAULT_SCOPE)
        calls = self._as_rank(monkeypatch, manager, 1)
        with pytest.raises(FileNotFoundError):
            manager.load(path=str(step_dir))
        assert self._past_the_path(calls) == [("all_reduce", "GLOO_GROUP", [[0, 1], [0, 0]])]

    @staticmethod
    def _all_reduce_fails(monkeypatch) -> RuntimeError:
        """Make every all-reduce raise the returned error, as on a rank that waited in it past
        the group's timeout."""
        import kempnerforge.checkpoint.manager as mgr_mod

        failure = RuntimeError(TIMED_OUT)

        def all_reduce(flags, group=None):
            raise failure

        monkeypatch.setattr(mgr_mod.dist, "all_reduce", all_reduce)
        return failure

    def test_a_rank_that_cannot_read_its_index_keeps_its_error_when_the_all_reduce_fails(
        self, tmp_path, monkeypatch
    ):
        """The all-reduce itself raises: the rank still raises its read's error, with the
        all-reduce's failure in a note."""
        step_dir = self._save(tmp_path, "adamw", DEFAULT_SCOPE)
        (step_dir / ".metadata").unlink()
        _, _, manager = self._resume(tmp_path, "adamw", DEFAULT_SCOPE)
        self._as_rank(monkeypatch, manager, 1)
        self._all_reduce_fails(monkeypatch)
        with pytest.raises(FileNotFoundError) as raised:
            manager.load(path=str(step_dir))
        assert raised.value.__notes__ == [
            f"Checkpoint load could not be agreed across ranks: RuntimeError: {TIMED_OUT}"
        ]

    def test_a_rank_that_read_its_index_names_the_load_when_the_all_reduce_fails(
        self, tmp_path, monkeypatch
    ):
        """The all-reduce itself raises on a rank whose read succeeded: it raises that failure,
        with a note naming the load."""
        self._save(tmp_path, "adamw", DEFAULT_SCOPE)
        _, _, manager = self._resume(tmp_path, "adamw", DEFAULT_SCOPE)
        self._as_rank(monkeypatch, manager, 0)
        failure = self._all_reduce_fails(monkeypatch)
        with pytest.raises(RuntimeError) as raised:
            manager.load()
        assert raised.value is failure
        assert failure.__notes__ == [
            "Checkpoint load succeeded on this rank but could not be agreed across ranks"
        ]

    def test_a_single_process_raises_its_own_read_failure(self, tmp_path):
        """Without a process group a failed read of the DCP index raises as it is."""
        step_dir = self._save(tmp_path, "adamw", DEFAULT_SCOPE)
        (step_dir / ".metadata").unlink()
        with pytest.raises(FileNotFoundError):
            self._resume(tmp_path, "adamw", DEFAULT_SCOPE)[2].load(path=str(step_dir))

    def test_every_other_rank_raises_when_one_cannot_read_its_index(self, tmp_path, monkeypatch):
        """A rank that read its index raises too, naming the rank that could not."""
        self._save(tmp_path, "adamw", DEFAULT_SCOPE)
        _, _, manager = self._resume(tmp_path, "adamw", DEFAULT_SCOPE)
        calls = self._as_rank(monkeypatch, manager, 0, failing=[1])
        self._stop_at_the_model_load(monkeypatch)
        with pytest.raises(RuntimeError, match=r"on ranks \[1\]"):
            manager.load()
        assert [c[0] for c in self._past_the_path(calls)] == ["all_reduce"]

    def test_a_manager_without_a_scope_neither_records_nor_checks(self, tmp_path):
        """Callers that do not pass a scope keep the previous behavior."""
        step_dir = self._save(tmp_path, "adamw", ALL_SCOPE, record=False)
        assert "weight_decay_scope" not in json.loads((step_dir / "metadata.json").read_text())
        model, opt = self._build("adamw", ALL_SCOPE, seed=1)
        step, _, _ = self._manager(tmp_path, model, opt, None).load()
        assert step == 3

    def test_rank_zero_broadcasts_what_it_reads(self, tmp_path, monkeypatch):
        """Once the ranks agree that optimizer state is restored, rank 0 sends what it read."""
        step_dir = self._save(tmp_path, "adamw", ALL_SCOPE)
        meta = json.loads((step_dir / "metadata.json").read_text())
        _, _, manager = self._resume(tmp_path, "adamw", DEFAULT_SCOPE)
        calls = self._as_rank(monkeypatch, manager, 0)
        with pytest.raises(ValueError, match="but this run uses"):
            manager.load()
        assert self._past_the_path(calls) == [
            ("all_reduce", "GLOO_GROUP", [[0, 0], [1, 0]]),
            ("broadcast", 0, [(meta, None)]),
        ]

    def test_other_ranks_act_on_what_rank_zero_sends(self, tmp_path, monkeypatch):
        """A rank other than 0 never reads ``metadata.json``, so it cannot disagree with rank 0."""
        step_dir = self._save(tmp_path, "adamw", DEFAULT_SCOPE)
        (step_dir / "metadata.json").write_text("{not json")
        _, _, manager = self._resume(tmp_path, "adamw", DEFAULT_SCOPE)
        self._as_rank(monkeypatch, manager, 1, sent=({"weight_decay_scope": ALL_SCOPE}, None))
        with pytest.raises(ValueError, match="weight_decay_scope='all', but this run uses"):
            manager.load()

    @pytest.mark.parametrize(
        "error", [OSError("disk gone"), RecursionError("too deep")], ids=["oserror", "recursion"]
    )
    def test_any_failure_on_rank_zero_is_broadcast(self, tmp_path, monkeypatch, error):
        """Whatever stops rank 0 reading still reaches the broadcast, so no rank waits forever."""
        self._save(tmp_path, "adamw", DEFAULT_SCOPE)
        _, _, manager = self._resume(tmp_path, "adamw", DEFAULT_SCOPE)

        def fail(_ckpt_dir):
            raise error

        monkeypatch.setattr("kempnerforge.checkpoint.manager._read_metadata", fail)
        calls = self._as_rank(monkeypatch, manager, 0)
        with pytest.raises(ValueError, match="Cannot check the weight_decay_scope"):
            manager.load()
        assert calls[-1] == ("broadcast", 0, [(None, f"{type(error).__name__}: {error}")])

    def test_other_ranks_raise_what_rank_zero_could_not_read(self, tmp_path, monkeypatch):
        """A rank other than 0 raises the reason rank 0 sent, without reading anything itself."""
        self._save(tmp_path, "adamw", DEFAULT_SCOPE)
        _, _, manager = self._resume(tmp_path, "adamw", DEFAULT_SCOPE)
        self._as_rank(monkeypatch, manager, 1, sent=(None, "rank 0 could not read it"))
        with pytest.raises(ValueError, match="rank 0 could not read it"):
            manager.load()


class TestRestoredExtra:
    """The manager records the extra keys its last load restored, for the caller to read."""

    def test_a_load_records_the_extra_keys_it_restored(self, tmp_path):
        from kempnerforge.checkpoint.manager import CheckpointManager

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        saver = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, optimizer)
        assert saver.restored_extra == {}
        saver.save(step=2, tokens_seen=8, extra={"documents_seen": 5})
        loader = CheckpointManager(CheckpointConfig(dir=str(tmp_path)), model, optimizer)
        assert loader.load()[2]["documents_seen"] == 5
        assert loader.restored_extra["documents_seen"] == 5
        loader.restored_extra["documents_seen"] = 0
        assert loader.restored_extra["documents_seen"] == 5

    def test_a_load_that_finds_nothing_restores_no_extra(self, tmp_path):
        from kempnerforge.checkpoint.manager import CheckpointManager

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        manager = CheckpointManager(CheckpointConfig(dir=str(tmp_path / "none")), model, optimizer)
        manager._restored_extra = {"documents_seen": 3}
        assert manager.load() == (0, 0, {})
        assert manager.restored_extra == {}


class TestResumedStep:
    """The manager records the step an exact resume restored, for the loop to read (#319)."""

    @staticmethod
    def _manager(ckpt_dir: Path):
        from kempnerforge.checkpoint.manager import CheckpointManager

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        return CheckpointManager(CheckpointConfig(dir=str(ckpt_dir)), model, optimizer)

    def _run(self, run_dir: Path) -> None:
        """Save step 0 before the first update, as a ``dyn_ckpt_window`` from 0 does, then
        step 5 after one."""
        saver = self._manager(run_dir)
        saver.save(step=0)
        saver.model(torch.ones(2, 4)).sum().backward()
        saver.optimizer.step()
        saver.save(step=5, tokens_seen=500)

    @pytest.mark.parametrize("step", [0, 5])
    def test_an_exact_resume_records_the_step_it_restored(self, tmp_path, step):
        self._run(tmp_path)
        manager = self._manager(tmp_path)
        assert manager.resumed_step is None
        assert manager.load(path=str(tmp_path / f"step_{step}"), exact_resume=True)[0] == step
        assert manager.resumed_step == step

    @pytest.mark.parametrize(
        "second", ["warm_start", "weights_only", "no_train_state", "none", "raises"]
    )
    def test_a_load_that_resumes_no_step_records_none(self, tmp_path, second):
        """Each load starts with no step recorded, so a load after an exact resume that
        resumes no step leaves none: a warm start, the weights alone, a step_0 that lost its
        train_state.pt, no checkpoint at all, or a load that raises. The step directories are
        moved aside rather than removed, since NFS can refuse to remove a directory whose
        files were written a moment before."""
        self._run(tmp_path)
        manager = self._manager(tmp_path)
        assert manager.load(exact_resume=True)[0] == 5
        assert manager.resumed_step == 5
        step_0, step_5 = tmp_path / "step_0", tmp_path / "step_5"
        if second == "warm_start":
            assert manager.load(path=str(step_5), warm_start=True)[0] == 5
        elif second == "weights_only":
            weights_only = ["optimizer", "train_state"]
            assert manager.load(path=str(step_5), exclude_keys=weights_only)[0] == 0
        elif second == "no_train_state":
            (step_0 / "train_state.pt").unlink()
            assert manager.load(path=str(step_0), exact_resume=True)[0] == 0
        elif second == "raises":
            with pytest.raises(FileNotFoundError):
                manager.load(path=str(tmp_path / "step_9"), exact_resume=True)
        else:
            (tmp_path / "latest").unlink()
            step_0.rename(tmp_path / "moved_step_0")
            step_5.rename(tmp_path / "moved_step_5")
            assert manager.load(exact_resume=True) == (0, 0, {})
        assert manager.resumed_step is None
