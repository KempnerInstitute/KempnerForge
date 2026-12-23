"""Unit tests for KempnerForge resilience modules (signals, health, elastic)."""

from __future__ import annotations

import gc
import json
import os
import signal
import socket
import subprocess
import sys
import threading
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.constants import default_pg_timeout
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from kempnerforge.resilience.elastic import (
    SLURMInfo,
    get_slurm_info,
    is_slurm_job,
    is_slurm_requeue,
    log_job_info,
    resolve_resume_path,
)
from kempnerforge.resilience.health import (
    NaNDetector,
    check_gpu_health,
    params_are_finite,
)
from kempnerforge.resilience.signal_handler import (
    ShutdownHandler,
    ignore_shutdown_signals_in_worker,
)
from tests.gloo_ranks import HOST, gloo_group, mark, run_to_outcomes, spawn, write_outcome

VOTE_TIMEOUT_S = 10
SAVE_ROUNDS = 10
CHECKS_PER_SAVE = 100
DEADLINE_S = 45


class _FakeGroup:
    """A stand-in for a process group, which like one takes a weak reference."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return self.name


OWN_GROUP = _FakeGroup("own group")
DEFAULT_GROUP = _FakeGroup("default group")


def _check_ranks_agree(rank: int, world: int, port: int, nan_rank: int | None) -> None:
    """Only ``nan_rank`` holds a NaN, in its shard of a row-sharded weight."""
    with gloo_group(rank, world, port):
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp_shard",))
        weight = torch.zeros(2 * world, 3)
        if nan_rank is not None:
            weight[2 * nan_rank] = float("nan")
        model = torch.nn.Linear(3, 2 * world)
        model.weight = torch.nn.Parameter(distribute_tensor(weight, mesh, [Shard(0)]))
        assert params_are_finite(model, "cpu") is (nan_rank is None)


def _check_loss_across_ranks(rank: int, world: int, port: int) -> None:
    """Only rank 1 has a NaN loss, then a non-finite gradient norm; every rank fails both."""
    with gloo_group(rank, world, port):
        det = NaNDetector(action="warn")
        assert det.check_loss(1.0, step=1) is True
        assert det.check_loss(float("nan") if rank == 1 else 1.0, step=2) is False
        assert det.check_loss(1.0, step=3, grad_norm=float("inf") if rank == 1 else 0.5) is False
        assert det.state.consecutive_nans == 2
        assert det.state.nan_steps == [2, 3]


def _check_gradients_across_ranks(rank: int, world: int, port: int) -> None:
    """Only rank 1 holds a NaN gradient, then in its shard of a sharded one; every rank fails."""
    with gloo_group(rank, world, port):
        det = NaNDetector(action="warn")
        model = torch.nn.Linear(3, 2)
        model.weight.grad = torch.zeros(2, 3)
        assert det.check_gradients(model, step=1) is True
        if rank == 1:
            model.weight.grad[0, 0] = float("nan")
        assert det.check_gradients(model, step=2) is False
        with pytest.raises(RuntimeError, match="NaN/Inf gradient"):
            NaNDetector(action="raise").check_gradients(model, step=3)

        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp_shard",))
        sharded = torch.nn.Linear(3, 2 * world)
        sharded.weight = torch.nn.Parameter(
            distribute_tensor(torch.zeros(2 * world, 3), mesh, [Shard(0)])
        )
        grad = torch.zeros(2 * world, 3)
        grad[2] = float("nan")
        sharded.weight.grad = distribute_tensor(grad, mesh, [Shard(0)])
        assert det.check_gradients(sharded, step=4) is False


def _check_loss_beside_async_saves(
    rank: int, world: int, port: int, root: str, out_dir: str
) -> None:
    """Make NaN checks while each of a run of async saves is in flight; write how many were wrong.

    ``dcp.async_save`` runs gloo collectives on the default group from a background thread,
    so a check that voted on that group too could pair with one of them on another rank and
    deadlock. The default group times out a collective after ``VOTE_TIMEOUT_S``, so such a
    check fails fast. Rank 1's loss is NaN in the last check of each round, which must fail on
    every rank; every other check must pass.
    """
    import torch.distributed.checkpoint as dcp

    with gloo_group(rank, world, port, timeout=timedelta(seconds=VOTE_TIMEOUT_S)):
        try:
            det = NaNDetector(action="warn")
            state = {f"w{k}": torch.full((256, 256), float(k)) for k in range(64)}
            mark(out_dir, rank)
            wrong = 0
            for i in range(SAVE_ROUNDS):
                future = dcp.async_save(state, checkpoint_id=f"{root}/save_{i}")
                for j in range(CHECKS_PER_SAVE):
                    bad = j == CHECKS_PER_SAVE - 1
                    loss = float("nan") if bad and rank == 1 else 1.0
                    wrong += det.check_loss(loss, step=i * CHECKS_PER_SAVE + j) is bad
                future.result()
            outcome = f"rounds={SAVE_ROUNDS} wrong={wrong} nans={det.state.total_nans}"
        except BaseException as e:
            outcome = f"{type(e).__name__}: {e}"
        write_outcome(out_dir, rank, outcome)


def _check_again_in_a_new_world(rank: int, world: int, port: int, first: str) -> None:
    """Check, destroy the process group, start a new one and check again with one detector.

    The first world holds both ranks, or each rank alone. In the new one rank 1's loss is NaN,
    which must fail the check on both ranks, voted over a group of the new world that the next
    check reuses.
    """
    voted: list = []
    reduce = dist.all_reduce

    def recording_reduce(flag, group=None):
        voted.append(group)
        return reduce(flag, group=group)

    dist.all_reduce = recording_reduce
    if first == "both ranks":
        with gloo_group(rank, world, port):
            det = NaNDetector(action="warn")
            assert det.check_loss(1.0, step=1) is True
    else:
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
        det = NaNDetector(action="warn")
        assert det.check_loss(1.0, step=1) is True
        dist.destroy_process_group()
    with gloo_group(rank, world, port):
        assert det.check_loss(float("nan") if rank == 1 else 1.0, step=2) is False
        assert det.check_loss(1.0, step=3) is True
        assert voted[-1] is voted[-2]
        assert voted[-1] in dist.distributed_c10d._world.pg_map


def _outlive_a_world_whose_store_this_rank_hosts(rank: int, world: int, port: int) -> None:
    """Check in a one-rank world whose store this rank hosts, then destroy the world.

    The detector outlives the world and must not keep the store's server listening: a new
    world started through ``env://`` on the same port would reuse that server, with the old
    world's keys still in it.
    """
    store = dist.TCPStore(HOST, 0, is_master=True, wait_for_workers=False)
    store_port = store.port
    dist.init_process_group("gloo", store=store, rank=0, world_size=1)
    del store
    det = NaNDetector(action="warn")
    assert det.check_loss(1.0, step=1) is True
    dist.destroy_process_group()
    gc.collect()
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection((HOST, store_port), timeout=10).close()


_TRITON_COMPILE_CHILD = """
import importlib.util
import os
import signal
import sys

try:
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import get_ptxas

    if not os.access(get_ptxas(90).path, os.X_OK):
        raise RuntimeError("no executable ptxas")
except Exception as e:
    print(f"skip: {type(e).__name__}: {e}")
    sys.exit(0)

spec = importlib.util.spec_from_file_location("signal_handler", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@triton.jit
def add_one(x_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask=mask) + 1, mask=mask)


handler = module.ShutdownHandler(timeout_sec=0)
handler.register()
source = triton.compiler.ASTSource(
    fn=add_one,
    signature={"x_ptr": "*fp32", "n": "i32", "BLOCK": "constexpr"},
    constexprs={"BLOCK": 128},
)
triton.compile(source, target=GPUTarget("cuda", 90, 32))
os.kill(os.getpid(), signal.SIGUSR1)
swallowed = not handler.should_shutdown()
handler.reinstall()
os.kill(os.getpid(), signal.SIGUSR1)
print(f"swallowed={swallowed} delivered={handler.should_shutdown()}")
"""


class TestShutdownHandler:
    def test_initial_state(self):
        handler = ShutdownHandler()
        assert not handler.should_shutdown()
        assert handler.signal_received is None

    def test_register_and_unregister(self):
        handler = ShutdownHandler()
        handler.register()
        assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
        handler.unregister()

    def test_sigterm_sets_flag(self):
        handler = ShutdownHandler(timeout_sec=0)
        handler.register()
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            assert handler.should_shutdown()
            assert handler.signal_received == signal.SIGTERM
        finally:
            handler.unregister()

    def test_sigusr1_sets_flag(self):
        handler = ShutdownHandler(timeout_sec=0)
        handler.register()
        try:
            os.kill(os.getpid(), signal.SIGUSR1)
            assert handler.should_shutdown()
            assert handler.signal_received == signal.SIGUSR1
        finally:
            handler.unregister()

    def test_finish_cancels_timer(self):
        handler = ShutdownHandler(timeout_sec=60)
        handler.register()
        os.kill(os.getpid(), signal.SIGTERM)
        assert handler._timer is not None
        handler.finish()
        assert handler._timer is None

    def test_no_timeout_when_zero(self):
        handler = ShutdownHandler(timeout_sec=0)
        handler.register()
        os.kill(os.getpid(), signal.SIGTERM)
        assert handler._timer is None
        handler.unregister()

    def test_timeout_timer_is_daemon(self):
        handler = ShutdownHandler(timeout_sec=300)
        handler.register()
        os.kill(os.getpid(), signal.SIGTERM)
        assert handler._timer is not None
        assert handler._timer.daemon
        handler.finish()

    def test_multiple_signals_idempotent(self, monkeypatch):
        """A second SIGTERM changes nothing: same request, same armed timer, no forced exit."""
        started = []
        forced = []

        class RecordingTimer(threading.Timer):
            def start(self):
                started.append(self)
                super().start()

        monkeypatch.setattr(threading, "Timer", RecordingTimer)
        handler = ShutdownHandler(timeout_sec=60)
        monkeypatch.setattr(handler, "_force_exit", lambda: forced.append(True))
        handler.register()
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            os.kill(os.getpid(), signal.SIGTERM)
            assert handler.should_shutdown()
            assert handler.signal_received == signal.SIGTERM
            assert len(started) == 1
            assert handler._timer is started[0]
            assert not started[0].finished.is_set()
            assert not forced
        finally:
            for timer in started:
                timer.cancel()
            handler.finish()

    def test_unregister_leaves_the_forced_exit_timer_armed(self, monkeypatch):
        """Restoring the handlers does not retire the watchdog (#313)."""
        original = signal.getsignal(signal.SIGTERM)
        handler = ShutdownHandler(timeout_sec=300)
        monkeypatch.setattr(handler, "_force_exit", lambda: None)
        handler.register()
        os.kill(os.getpid(), signal.SIGTERM)
        try:
            handler.unregister()
            assert signal.getsignal(signal.SIGTERM) is original
            assert handler._timer is not None
        finally:
            handler.cancel_watchdog()
        assert handler._timer is None

    def test_cancel_watchdog_leaves_the_handlers_installed(self, monkeypatch):
        handler = ShutdownHandler(timeout_sec=300)
        monkeypatch.setattr(handler, "_force_exit", lambda: None)
        handler.register()
        os.kill(os.getpid(), signal.SIGTERM)
        try:
            handler.cancel_watchdog()
            assert handler._timer is None
            assert signal.getsignal(signal.SIGTERM) == handler._handle_signal
        finally:
            handler.finish()

    def test_reinstall_restores_a_handler_replaced_below_python(self):
        """Native code can swap the C handler while ``signal.getsignal`` names ours (#448)."""
        import ctypes

        libc = ctypes.CDLL(None)
        libc.signal.restype = ctypes.c_void_p
        libc.signal.argtypes = [ctypes.c_int, ctypes.c_void_p]
        handler = ShutdownHandler(timeout_sec=0)
        handler.register()
        try:
            libc.signal(signal.SIGUSR1, 1)
            assert signal.getsignal(signal.SIGUSR1) == handler._handle_signal
            os.kill(os.getpid(), signal.SIGUSR1)
            assert not handler.should_shutdown()
            handler.reinstall()
            os.kill(os.getpid(), signal.SIGUSR1)
            assert handler.should_shutdown()
        finally:
            handler.unregister()

    def test_reinstall_restores_the_handlers_after_a_real_triton_compile(self, tmp_path):
        """A Triton compile that misses the cache installs LLVM's handlers below Python (#448).

        The compile runs in a child process, so LLVM's handlers never reach this
        one, with a cache of its own, since a kernel served from the cache skips
        LLVM. The child loads the module by path, without torch, to stay quick.
        """
        child = tmp_path / "compile_child.py"
        child.write_text(_TRITON_COMPILE_CHILD)
        module_path = sys.modules[ShutdownHandler.__module__].__file__
        env = {**os.environ, "TRITON_CACHE_DIR": str(tmp_path / "triton-cache")}
        result = subprocess.run(
            [sys.executable, str(child), str(module_path)],
            capture_output=True,
            text=True,
            env=env,
            timeout=50,
        )
        assert result.returncode == 0, result.stderr[-2000:]
        if result.stdout.startswith("skip:"):
            pytest.skip(result.stdout.strip())
        assert result.stdout.split() == ["swallowed=True", "delivered=True"]

    def test_reinstall_is_a_noop_unless_registered(self):
        before = signal.getsignal(signal.SIGUSR1)
        handler = ShutdownHandler(timeout_sec=0)
        handler.reinstall()
        assert signal.getsignal(signal.SIGUSR1) is before
        handler.register()
        handler.finish()
        handler.reinstall()
        assert signal.getsignal(signal.SIGUSR1) is before

    def test_reinstall_does_nothing_off_the_main_thread(self):
        """A training loop run on another thread must not raise at its first step."""
        handler = ShutdownHandler(timeout_sec=0)
        handler.register()
        errors: list[BaseException] = []

        def reinstall() -> None:
            try:
                handler.reinstall()
            except BaseException as e:
                errors.append(e)

        try:
            thread = threading.Thread(target=reinstall)
            thread.start()
            thread.join()
            assert errors == []
            assert signal.getsignal(signal.SIGUSR1) == handler._handle_signal
        finally:
            handler.unregister()

    def test_request_arms_the_forced_exit_timer_without_a_signal(self, monkeypatch):
        """A rank stopped by another rank's signal is bounded by a timer of its own."""
        handler = ShutdownHandler(timeout_sec=300)
        monkeypatch.setattr(handler, "_force_exit", lambda: None)
        try:
            handler.request()
            timer = handler._timer
            handler.request()
            assert handler.should_shutdown()
            assert handler.signal_received is None
            assert timer is not None
            assert handler._timer is timer
        finally:
            handler.cancel_watchdog()

    def test_finish_logs_completion_only_after_a_shutdown(self, caplog, monkeypatch):
        import logging

        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        with caplog.at_level(logging.INFO, logger="kempnerforge"):
            ShutdownHandler(timeout_sec=0).finish()
            stopped = ShutdownHandler(timeout_sec=0)
            stopped.request()
            stopped.finish()
        done = [r for r in caplog.records if r.getMessage() == "Graceful shutdown complete"]
        assert len(done) == 1


class TestNaNDetector:
    def test_finite_loss_returns_true(self):
        det = NaNDetector()
        assert det.check_loss(2.5, step=1) is True
        assert det.state.consecutive_nans == 0
        assert det.state.last_good_loss == 2.5

    def test_nan_loss_returns_false(self):
        det = NaNDetector(action="warn")
        assert det.check_loss(float("nan"), step=1) is False
        assert det.state.consecutive_nans == 1
        assert det.state.total_nans == 1

    def test_inf_loss_returns_false(self):
        det = NaNDetector(action="warn")
        assert det.check_loss(float("inf"), step=1) is False
        assert det.state.consecutive_nans == 1

    def test_neg_inf_loss_returns_false(self):
        det = NaNDetector(action="warn")
        assert det.check_loss(float("-inf"), step=1) is False

    def test_consecutive_nans_tracked(self):
        det = NaNDetector(action="warn")
        det.check_loss(float("nan"), step=1)
        det.check_loss(float("nan"), step=2)
        det.check_loss(float("nan"), step=3)
        assert det.state.consecutive_nans == 3
        assert det.state.total_nans == 3

    def test_consecutive_nans_reset_on_good_step(self):
        det = NaNDetector(action="warn")
        det.check_loss(float("nan"), step=1)
        det.check_loss(float("nan"), step=2)
        det.check_loss(1.5, step=3)
        assert det.state.consecutive_nans == 0
        assert det.state.total_nans == 2

    def test_rollback_recommended(self):
        det = NaNDetector(action="warn", max_consecutive=3)
        det.check_loss(float("nan"), step=1)
        det.check_loss(float("nan"), step=2)
        assert not det.rollback_recommended
        det.check_loss(float("nan"), step=3)
        assert det.rollback_recommended

    def test_should_rollback_is_a_deprecated_alias(self):
        det = NaNDetector(action="warn", max_consecutive=1)
        with pytest.warns(DeprecationWarning, match="use rollback_recommended"):
            assert det.should_rollback is False
        det.check_loss(float("nan"), step=1)
        with pytest.warns(DeprecationWarning, match="use rollback_recommended"):
            assert det.should_rollback is True

    def test_raise_action(self):
        det = NaNDetector(action="raise")
        import pytest

        with pytest.raises(RuntimeError, match="NaN/Inf loss"):
            det.check_loss(float("nan"), step=1)

    def test_skip_action(self):
        det = NaNDetector(action="skip")
        assert det.check_loss(float("nan"), step=1) is False

    def test_invalid_action_raises(self):
        import pytest

        with pytest.raises(ValueError, match="Invalid NaN action"):
            NaNDetector(action="invalid")

    def test_nan_steps_recorded(self):
        det = NaNDetector(action="warn", max_history=5)
        for i in range(3):
            det.check_loss(float("nan"), step=i + 10)
        assert det.state.nan_steps == [10, 11, 12]

    def test_nan_history_capped(self):
        det = NaNDetector(action="warn", max_history=2)
        for i in range(5):
            det.check_loss(float("nan"), step=i)
        assert len(det.state.nan_steps) == 2

    def test_nan_grad_norm_with_a_finite_loss_returns_false(self):
        det = NaNDetector(action="warn")
        assert det.check_loss(0.0, step=1, grad_norm=float("nan")) is False
        assert det.state.consecutive_nans == 1
        assert det.state.nan_steps == [1]

    def test_inf_grad_norm_returns_false(self):
        det = NaNDetector(action="warn")
        assert det.check_loss(1.5, step=1, grad_norm=float("inf")) is False

    def test_finite_grad_norm_returns_true(self):
        det = NaNDetector(action="warn")
        assert det.check_loss(1.5, step=1, grad_norm=0.7) is True
        assert det.state.last_good_loss == 1.5

    def test_bad_grad_norms_count_toward_rollback(self):
        det = NaNDetector(action="warn", max_consecutive=2)
        det.check_loss(1.0, step=1, grad_norm=float("nan"))
        det.check_loss(1.0, step=2, grad_norm=float("nan"))
        assert det.rollback_recommended

    def test_bad_grad_norm_raises_with_action_raise(self):
        det = NaNDetector(action="raise")
        import pytest

        with pytest.raises(RuntimeError, match="NaN/Inf gradient norm at step 1"):
            det.check_loss(1.0, step=1, grad_norm=float("nan"))

    @staticmethod
    def _fake_world(monkeypatch, remote_bad: bool) -> list[float]:
        """Run check_loss as one rank of a world whose other rank is bad or not.

        all_reduce adds the other rank's flag; returns the local flag seen by each
        all_reduce call. The default group, and the gloo group a detector makes without
        CUDA, are stand-ins.
        """
        import kempnerforge.resilience.health as health

        seen: list[float] = []

        def all_reduce(flag, *args, **kwargs):
            seen.append(flag.item())
            flag.add_(1.0 if remote_bad else 0.0)

        monkeypatch.setattr(health.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(health.dist, "all_reduce", all_reduce)
        monkeypatch.setattr(health.dist, "group", SimpleNamespace(WORLD=DEFAULT_GROUP))
        monkeypatch.setattr(health.dist, "new_group", lambda **kwargs: OWN_GROUP)
        return seen

    def test_a_bad_grad_norm_on_another_rank_fails_the_check_here(self, monkeypatch):
        seen = self._fake_world(monkeypatch, remote_bad=True)
        det = NaNDetector(action="warn")
        assert det.check_loss(0.0, step=1, grad_norm=1.0) is False
        assert det.state.consecutive_nans == 1
        assert seen == [0.0]

    def test_a_bad_local_grad_norm_still_reduces_once(self, monkeypatch):
        seen = self._fake_world(monkeypatch, remote_bad=False)
        det = NaNDetector(action="warn")
        assert det.check_loss(0.0, step=1, grad_norm=float("nan")) is False
        assert det.check_loss(0.0, step=2, grad_norm=1.0) is True
        assert seen == [1.0, 0.0]

    def test_raise_comes_after_the_reduction(self, monkeypatch):
        import pytest

        seen = self._fake_world(monkeypatch, remote_bad=False)
        det = NaNDetector(action="raise")
        with pytest.raises(RuntimeError, match="NaN/Inf gradient norm at step 1"):
            det.check_loss(1.0, step=1, grad_norm=float("inf"))
        assert seen == [1.0]

    @pytest.mark.parametrize(
        ("cuda", "device", "group"), [(True, "cuda", None), (False, "cpu", OWN_GROUP)]
    )
    def test_the_flag_goes_on_cuda_only_when_cuda_is_available(
        self, monkeypatch, cuda, device, group
    ):
        """The flag is asked for on the device NCCL or gloo reduces, then made on the CPU.

        On CUDA it is reduced over the default group, and on the CPU over the detector's own.
        """
        import kempnerforge.resilience.health as health

        devices: list[str] = []
        groups: list = []

        class _RecordingTorch:
            def __getattr__(self, name):
                return getattr(torch, name)

            @staticmethod
            def tensor(data, device=None, **kwargs):
                devices.append(device)
                return torch.tensor(data, **kwargs)

        self._fake_world(monkeypatch, remote_bad=False)
        monkeypatch.setattr(
            health.dist, "all_reduce", lambda flag, group=None: groups.append(group)
        )
        monkeypatch.setattr(health, "torch", _RecordingTorch())
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        assert NaNDetector(action="warn").check_loss(1.0, step=1) is True
        assert devices == [device]
        assert groups == [group]

    @pytest.mark.parametrize("started", ["before", "after"])
    def test_without_cuda_every_check_votes_over_one_group_of_its_own(self, monkeypatch, started):
        """The detector makes one gloo group, when it is constructed or, if the process group
        starts after that, at its first check, and both checks vote over it."""
        import kempnerforge.resilience.health as health

        made: list[dict] = []
        groups: list = []
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(health.dist, "is_initialized", lambda: started == "before")
        monkeypatch.setattr(health.dist, "group", SimpleNamespace(WORLD=DEFAULT_GROUP))
        monkeypatch.setattr(health.dist, "new_group", lambda **kw: made.append(kw) or OWN_GROUP)
        monkeypatch.setattr(
            health.dist, "all_reduce", lambda flag, group=None: groups.append(group)
        )
        det = NaNDetector(action="warn")
        assert len(made) == (1 if started == "before" else 0)
        monkeypatch.setattr(health.dist, "is_initialized", lambda: True)
        assert det.check_loss(1.0, step=1) is True
        assert det.check_gradients(torch.nn.Linear(2, 2), step=1) is True
        assert det.check_loss(1.0, step=2) is True
        assert made == [{"backend": "gloo", "timeout": default_pg_timeout}]
        assert groups == [OWN_GROUP] * 3

    def test_without_cuda_a_new_default_group_gets_a_new_group_of_its_own(self, monkeypatch):
        """A detector that outlives its process group makes a group under the next one.

        Its first check under the new default group makes the group, and every later check
        votes over it. With no process group in between, a check reduces nothing.
        """
        import kempnerforge.resilience.health as health

        worlds = [_FakeGroup("first world"), _FakeGroup("second world")]
        made: list[tuple[_FakeGroup, _FakeGroup]] = []
        groups: list = []
        default = SimpleNamespace(WORLD=worlds[0])

        def new_group(**kwargs):
            made.append((default.WORLD, _FakeGroup(f"group {len(made) + 1}")))
            return made[-1][1]

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(health.dist, "group", default)
        monkeypatch.setattr(health.dist, "is_initialized", lambda: default.WORLD is not None)
        monkeypatch.setattr(health.dist, "new_group", new_group)
        monkeypatch.setattr(
            health.dist, "all_reduce", lambda flag, group=None: groups.append(group)
        )
        det = NaNDetector(action="warn")
        assert det.check_loss(1.0, step=1) is True
        default.WORLD = None
        assert det.check_loss(float("nan"), step=2) is False
        default.WORLD = worlds[1]
        assert det.check_loss(1.0, step=3) is True
        assert det.check_gradients(torch.nn.Linear(2, 2), step=3) is True
        assert [world for world, _ in made] == worlds
        assert groups == [made[0][1], made[1][1], made[1][1]]

    def test_last_good_loss_tracked(self):
        det = NaNDetector(action="warn")
        det.check_loss(3.0, step=1)
        det.check_loss(2.5, step=2)
        det.check_loss(float("nan"), step=3)
        assert det.state.last_good_loss == 2.5
        assert det.state.last_good_step == 2

    def test_reset(self):
        det = NaNDetector(action="warn")
        det.check_loss(float("nan"), step=1)
        det.check_loss(float("nan"), step=2)
        det.reset()
        assert det.state.consecutive_nans == 0
        assert det.state.total_nans == 0
        assert det.state.nan_steps == []

    def test_check_gradients_clean(self):
        model = torch.nn.Linear(4, 4)
        x = torch.randn(2, 4)
        loss = model(x).sum()
        loss.backward()

        det = NaNDetector(action="warn")
        assert det.check_gradients(model, step=1) is True

    def test_check_gradients_nan(self):
        model = torch.nn.Linear(4, 4)
        x = torch.randn(2, 4)
        loss = model(x).sum()
        loss.backward()
        model.weight.grad[0, 0] = float("nan")

        det = NaNDetector(action="warn")
        assert det.check_gradients(model, step=1) is False

    def test_check_gradients_raise(self):
        model = torch.nn.Linear(4, 4)
        x = torch.randn(2, 4)
        loss = model(x).sum()
        loss.backward()
        model.weight.grad[0, 0] = float("nan")

        import pytest

        det = NaNDetector(action="raise")
        with pytest.raises(RuntimeError, match="NaN/Inf gradient"):
            det.check_gradients(model, step=1)


class TestNaNDetectorAcrossRanks:
    """Two gloo ranks started with CUDA hidden, as on a CPU-only host."""

    @pytest.fixture(autouse=True)
    def _hide_cuda(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def test_check_loss_reduces_its_flag_over_gloo(self):
        """Rank 0's own values are finite, so only the all-reduce can fail its check."""
        spawn(_check_loss_across_ranks, 2)

    def test_check_gradients_gives_every_rank_the_same_verdict(self):
        """Rank 0's own gradients are finite, so only the all-reduce can fail its check."""
        spawn(_check_gradients_across_ranks, 2)

    @pytest.mark.timeout(360)
    def test_checks_stay_right_while_async_saves_run(self, tmp_path):
        """The checks do not vote on the default group that ``dcp.async_save`` also uses.

        The ranks get 240 s to start, ``DEADLINE_S`` for the checks and 60 s to exit, so a
        deadlock fails the test rather than hanging it; the 360 s timeout covers all three.
        """
        outcomes = run_to_outcomes(
            _check_loss_beside_async_saves,
            2,
            (str(tmp_path / "ckpt"),),
            tmp_path / "outcomes",
            part="the NaN checks beside async saves",
            part_s=DEADLINE_S,
        )
        expected = f"rounds={SAVE_ROUNDS} wrong=0 nans={SAVE_ROUNDS}"
        assert outcomes == {rank: expected for rank in range(2)}

    @pytest.mark.parametrize("first", ["both ranks", "each rank alone"])
    def test_a_detector_that_outlives_its_process_group_votes_over_the_next(self, first):
        """A NaN in the next world reaches every rank, over a group of that world.

        A destroyed world's gloo group still reduces between the same two processes, so with
        both ranks in the first world only the group shows which world the vote spanned.
        """
        spawn(_check_again_in_a_new_world, 2, first)

    def test_a_detector_does_not_keep_its_destroyed_world_listening(self):
        """A destroyed world's store closes even while a detector that voted in it lives on.

        Otherwise a new world started through ``env://`` on the same port reuses the old
        server, and its ranks can pick up the old world's addresses and fail to connect.
        """
        spawn(_outlive_a_world_whose_store_this_rank_hosts, 1)


class TestParamsAreFinite:
    def test_finite_parameters_pass(self):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
        assert params_are_finite(model, "cpu") is True

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_one_non_finite_value_in_any_parameter_fails(self, bad):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
        with torch.no_grad():
            model[1].bias[1] = bad
        assert params_are_finite(model, "cpu") is False

    @pytest.mark.parametrize("nan_rank", [None, 1], ids=["finite", "nan-on-rank-1"])
    def test_every_rank_gets_the_same_answer(self, nan_rank):
        """Rank 0's own shard is finite, so only the all-reduce can fail its check."""
        spawn(_check_ranks_agree, 2, nan_rank)


class TestGPUHealth:
    def test_check_gpu_health_keys(self):
        health = check_gpu_health()
        assert "cuda_available" in health
        assert "device_accessible" in health
        assert "compute_ok" in health
        assert "memory_ok" in health
        assert "error" in health

    def test_health_on_available_gpu(self):
        if not torch.cuda.is_available():
            return
        health = check_gpu_health()
        assert health["cuda_available"] is True
        assert health["device_accessible"] is True
        assert health["compute_ok"] is True
        assert health["memory_ok"] is True
        assert health["error"] == ""


class TestSLURM:
    def test_not_slurm_returns_none(self):
        old = os.environ.pop("SLURM_JOB_ID", None)
        try:
            assert get_slurm_info() is None
            assert not is_slurm_job()
        finally:
            if old is not None:
                os.environ["SLURM_JOB_ID"] = old

    def test_is_slurm_job_with_env(self):
        os.environ["SLURM_JOB_ID"] = "12345"
        try:
            assert is_slurm_job()
        finally:
            del os.environ["SLURM_JOB_ID"]

    def test_get_slurm_info(self):
        env = {
            "SLURM_JOB_ID": "99999",
            "SLURM_JOB_NAME": "train_llama",
            "SLURM_JOB_NODELIST": "node[001-004]",
            "SLURM_NNODES": "4",
            "SLURM_NTASKS_PER_NODE": "8",
            "SLURM_RESTART_COUNT": "0",
            "SLURM_JOB_PARTITION": "gpu",
        }
        old_vals = {}
        for k, v in env.items():
            old_vals[k] = os.environ.get(k)
            os.environ[k] = v
        try:
            info = get_slurm_info()
            assert info is not None
            assert info.job_id == "99999"
            assert info.job_name == "train_llama"
            assert info.num_nodes == 4
            assert info.ntasks_per_node == 8
            assert not info.is_requeued
        finally:
            for k in env:
                if old_vals[k] is not None:
                    os.environ[k] = old_vals[k]
                else:
                    os.environ.pop(k, None)

    def test_is_requeued(self):
        os.environ["SLURM_RESTART_COUNT"] = "2"
        try:
            assert is_slurm_requeue()
        finally:
            del os.environ["SLURM_RESTART_COUNT"]

    def test_not_requeued(self):
        old = os.environ.pop("SLURM_RESTART_COUNT", None)
        try:
            assert not is_slurm_requeue()
        finally:
            if old is not None:
                os.environ["SLURM_RESTART_COUNT"] = old

    def test_slurm_info_is_requeued_property(self):
        info = SLURMInfo(
            job_id="1",
            job_name="test",
            node_list="node01",
            num_nodes=1,
            ntasks_per_node=4,
            restart_count=3,
            partition="gpu",
            array_task_id=None,
        )
        assert info.is_requeued

    def test_slurm_info_not_requeued_when_zero(self):
        info = SLURMInfo(
            job_id="1",
            job_name="test",
            node_list="node01",
            num_nodes=1,
            ntasks_per_node=4,
            restart_count=0,
            partition="gpu",
            array_task_id=None,
        )
        assert not info.is_requeued

    def test_get_slurm_info_minimal_env(self):
        """Only SLURM_JOB_ID set — all other fields use defaults."""
        old = os.environ.pop("SLURM_JOB_ID", None)
        slurm_keys = [
            "SLURM_JOB_NAME",
            "SLURM_JOB_NODELIST",
            "SLURM_NNODES",
            "SLURM_NTASKS_PER_NODE",
            "SLURM_RESTART_COUNT",
            "SLURM_JOB_PARTITION",
            "SLURM_ARRAY_TASK_ID",
        ]
        saved = {k: os.environ.pop(k, None) for k in slurm_keys}
        os.environ["SLURM_JOB_ID"] = "55555"
        try:
            info = get_slurm_info()
            assert info is not None
            assert info.job_id == "55555"
            assert info.job_name == ""
            assert info.node_list == ""
            assert info.num_nodes == 1
            assert info.ntasks_per_node == 1
            assert info.restart_count == 0
            assert info.partition == ""
            assert info.array_task_id is None
            assert not info.is_requeued
        finally:
            os.environ.pop("SLURM_JOB_ID", None)
            if old is not None:
                os.environ["SLURM_JOB_ID"] = old
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v

    def test_get_slurm_info_array_job(self):
        """SLURM_ARRAY_TASK_ID is captured for array jobs."""
        env = {
            "SLURM_JOB_ID": "77777",
            "SLURM_ARRAY_TASK_ID": "42",
        }
        saved = {k: os.environ.get(k) for k in env}
        for k, v in env.items():
            os.environ[k] = v
        try:
            info = get_slurm_info()
            assert info is not None
            assert info.array_task_id == "42"
        finally:
            for k in env:
                if saved[k] is not None:
                    os.environ[k] = saved[k]
                else:
                    os.environ.pop(k, None)

    def test_is_slurm_requeue_explicit_zero(self):
        """SLURM_RESTART_COUNT=0 is not a requeue."""
        os.environ["SLURM_RESTART_COUNT"] = "0"
        try:
            assert not is_slurm_requeue()
        finally:
            del os.environ["SLURM_RESTART_COUNT"]

    def test_log_job_info_outside_slurm(self):
        """log_job_info() logs 'Not running under SLURM' when no SLURM env."""
        import io
        import logging

        old = os.environ.pop("SLURM_JOB_ID", None)
        buf = io.StringIO()
        handler = logging.StreamHandler(buf)
        handler.setLevel(logging.DEBUG)
        logger = logging.getLogger("kempnerforge.resilience.elastic")
        logger.addHandler(handler)
        old_level = logger.level
        logger.setLevel(logging.INFO)
        try:
            log_job_info()
            assert "Not running under SLURM" in buf.getvalue()
        finally:
            logger.setLevel(old_level)
            logger.removeHandler(handler)
            if old is not None:
                os.environ["SLURM_JOB_ID"] = old

    def test_log_job_info_under_slurm(self):
        """log_job_info() logs job details when SLURM env is set."""
        import io
        import logging

        env = {
            "SLURM_JOB_ID": "88888",
            "SLURM_JOB_NAME": "test_run",
            "SLURM_NNODES": "2",
            "SLURM_NTASKS_PER_NODE": "4",
            "SLURM_JOB_PARTITION": "gpu_test",
            "SLURM_RESTART_COUNT": "0",
        }
        saved = {k: os.environ.get(k) for k in env}
        for k, v in env.items():
            os.environ[k] = v

        buf = io.StringIO()
        handler = logging.StreamHandler(buf)
        handler.setLevel(logging.DEBUG)
        logger = logging.getLogger("kempnerforge.resilience.elastic")
        logger.addHandler(handler)
        old_level = logger.level
        logger.setLevel(logging.INFO)
        try:
            log_job_info()
            output = buf.getvalue()
            assert "88888" in output
            assert "test_run" in output
            assert "gpu_test" in output
        finally:
            logger.setLevel(old_level)
            logger.removeHandler(handler)
            for k in env:
                if saved[k] is not None:
                    os.environ[k] = saved[k]
                else:
                    os.environ.pop(k, None)

    def test_log_job_info_requeued(self):
        """log_job_info() notes when the job was requeued."""
        import io
        import logging

        env = {
            "SLURM_JOB_ID": "88888",
            "SLURM_RESTART_COUNT": "2",
        }
        saved = {k: os.environ.get(k) for k in env}
        for k, v in env.items():
            os.environ[k] = v

        buf = io.StringIO()
        handler = logging.StreamHandler(buf)
        handler.setLevel(logging.DEBUG)
        logger = logging.getLogger("kempnerforge.resilience.elastic")
        logger.addHandler(handler)
        old_level = logger.level
        logger.setLevel(logging.INFO)
        try:
            log_job_info()
            assert "requeued" in buf.getvalue().lower()
        finally:
            logger.setLevel(old_level)
            logger.removeHandler(handler)
            for k in env:
                if saved[k] is not None:
                    os.environ[k] = saved[k]
                else:
                    os.environ.pop(k, None)


def _durable_step_dir(base, step: int, pp_stages: int = 0):
    """Create a ``step_N`` directory that looks like a completed DCP save.

    ``resolve_resume_path`` treats DCP's ``.metadata`` as the durability marker,
    so a directory without one stands for an interrupted save.
    """
    d = base / f"step_{step}"
    d.mkdir()
    if pp_stages:
        for k in range(pp_stages):
            stage = d / f"pp{k}"
            stage.mkdir()
            (stage / ".metadata").write_text("")
    else:
        (d / ".metadata").write_text("")
    return d


def _saved_step_dir(
    base,
    step: int,
    *,
    optimizer: bool,
    train_state: bool,
    pp_stages: int = 0,
    record: bool | None = None,
):
    """Write a ``step_N`` with DCP, with or without optimizer state and ``train_state.pt``.

    ``metadata.json``, which a save writes after ``train_state.pt``, is written with it unless
    ``record`` says otherwise.
    """
    import torch.distributed.checkpoint as dcp

    d = base / f"step_{step}"
    state = {"model": {"w": torch.zeros(2)}}
    if optimizer:
        state["optimizer"] = {"state": {"w": {"exp_avg": torch.zeros(2)}}}
    for stage in [d / f"pp{k}" for k in range(pp_stages)] or [d]:
        dcp.save(state, checkpoint_id=str(stage))
    if train_state:
        torch.save({"step": step, "tokens_seen": 0}, d / "train_state.pt")
    if train_state if record is None else record:
        (d / "metadata.json").write_text(json.dumps({"step": step, "tokens_seen": 0}))
    return d


class TestResumePathResolution:
    def test_no_checkpoint_dir(self, tmp_path):
        assert resolve_resume_path(str(tmp_path / "nonexistent")) is None

    def test_empty_checkpoint_dir(self, tmp_path):
        assert resolve_resume_path(str(tmp_path)) is None

    def test_latest_symlink(self, tmp_path):
        step_dir = _durable_step_dir(tmp_path, 100)
        (step_dir / "metadata.json").write_text("{}")

        latest = tmp_path / "latest"
        latest.symlink_to(step_dir.name)

        result = resolve_resume_path(str(tmp_path))
        assert result is not None
        assert result.name == "step_100"

    def test_fallback_to_highest_step(self, tmp_path):
        for step in [10, 50, 30]:
            _durable_step_dir(tmp_path, step)

        result = resolve_resume_path(str(tmp_path))
        assert result is not None
        assert result.name == "step_50"

    def test_ignores_non_step_dirs(self, tmp_path):
        _durable_step_dir(tmp_path, 100)
        (tmp_path / "other_dir").mkdir()
        (tmp_path / "step_abc").mkdir()

        result = resolve_resume_path(str(tmp_path))
        assert result is not None

    def test_latest_broken_symlink_falls_back(self, tmp_path):
        _durable_step_dir(tmp_path, 50)

        latest = tmp_path / "latest"
        latest.symlink_to("step_999")

        result = resolve_resume_path(str(tmp_path))
        assert result is not None
        assert result.name == "step_50"

    def test_latest_symlink_takes_priority_over_higher_step(self, tmp_path):
        """latest symlink should be used even if higher step dirs exist."""
        for step in [10, 50, 100]:
            _durable_step_dir(tmp_path, step)

        latest = tmp_path / "latest"
        latest.symlink_to("step_50")

        result = resolve_resume_path(str(tmp_path))
        assert result is not None
        assert result.name == "step_50"

    def test_latest_that_lost_its_shards_is_skipped(self, tmp_path, caplog, monkeypatch):
        """``latest`` without DCP's ``.metadata`` falls back to the newest complete step."""
        import logging

        self._let_caplog_see_kempnerforge(monkeypatch)
        _durable_step_dir(tmp_path, 10)
        torn = _durable_step_dir(tmp_path, 20)
        (torn / ".metadata").unlink()
        (tmp_path / "latest").symlink_to("step_20")

        with caplog.at_level(logging.WARNING):
            result = resolve_resume_path(str(tmp_path))

        assert result is not None
        assert result.name == "step_10"
        skipped = f"Auto-resume: skipping latest -> {torn.resolve()}"
        assert any(skipped in r.getMessage() for r in caplog.records), caplog.text

    @pytest.mark.parametrize("stage_dir", [True, False], ids=["no_metadata", "no_stage_dir"])
    def test_latest_missing_a_stage_is_skipped(self, tmp_path, stage_dir):
        """Under PP every stage of ``latest`` must be durable, as for a ``step_N``."""
        _durable_step_dir(tmp_path, 10, pp_stages=2)
        torn = _durable_step_dir(tmp_path, 20, pp_stages=2)
        (torn / "pp1" / ".metadata").unlink()
        if not stage_dir:
            (torn / "pp1").rmdir()
        (tmp_path / "latest").symlink_to("step_20")

        result = resolve_resume_path(str(tmp_path), num_stages=2)
        assert result is not None
        assert result.name == "step_10"

    def test_single_step_dir(self, tmp_path):
        """Works with exactly one step directory."""
        _durable_step_dir(tmp_path, 1)

        result = resolve_resume_path(str(tmp_path))
        assert result is not None
        assert result.name == "step_1"

    def test_step_dirs_with_large_numbers(self, tmp_path):
        """Handles large step numbers correctly (sorts numerically, not lexically)."""
        for step in [9, 100, 1000, 20]:
            _durable_step_dir(tmp_path, step)

        result = resolve_resume_path(str(tmp_path))
        assert result is not None
        assert result.name == "step_1000"

    def test_skips_incomplete_newest_and_falls_back(self, tmp_path):
        """An interrupted save must not be selected over an older durable one.

        This is the #177 failure: the emergency save dies part-way, leaving a
        step dir with no DCP `.metadata`, and auto-resume picks it and fails in
        dcp.load with "metadata is None".
        """
        _durable_step_dir(tmp_path, 10)
        (tmp_path / "step_20").mkdir()

        result = resolve_resume_path(str(tmp_path))
        assert result is not None
        assert result.name == "step_10"

    def test_returns_none_when_no_step_dir_is_durable(self, tmp_path):
        """Better to start fresh than to resume into a directory that cannot load."""
        for step in [10, 20]:
            (tmp_path / f"step_{step}").mkdir()

        assert resolve_resume_path(str(tmp_path)) is None

    def test_accepts_pipeline_parallel_layout(self, tmp_path):
        """Under PP each stage writes its own pp{k}/.metadata, not a flat one."""
        _durable_step_dir(tmp_path, 30, pp_stages=2)

        result = resolve_resume_path(str(tmp_path))
        assert result is not None
        assert result.name == "step_30"

    def test_skips_incomplete_pipeline_parallel_dir(self, tmp_path):
        """A pp{k}/ subdir without .metadata is still an interrupted save."""
        _durable_step_dir(tmp_path, 10, pp_stages=2)
        partial = tmp_path / "step_20"
        (partial / "pp0").mkdir(parents=True)

        result = resolve_resume_path(str(tmp_path))
        assert result is not None
        assert result.name == "step_10"

    def test_skips_partly_saved_pipeline_parallel_dir(self, tmp_path):
        """Some stages durable and others not is still an interrupted save.

        Each stage saves through its own process group, so a save cut short
        leaves the earlier stages complete and the later ones empty. Resuming
        into that mix fails in ``dcp.load`` on the stages with no ``.metadata``,
        or resumes them from a different step than the ones that did finish.
        """
        _durable_step_dir(tmp_path, 10, pp_stages=2)
        partial = _durable_step_dir(tmp_path, 20, pp_stages=2)
        (partial / "pp1" / ".metadata").unlink()

        result = resolve_resume_path(str(tmp_path))
        assert result is not None
        assert result.name == "step_10"

    def test_skips_a_pipeline_parallel_dir_missing_a_stage(self, tmp_path):
        """A stage that died before its save started leaves no pp{k}/ at all.

        Given the run's stage count, the scan sees that pp1 is missing and
        resumes every stage from the newest step they all saved.
        """
        _durable_step_dir(tmp_path, 10, pp_stages=2)
        _durable_step_dir(tmp_path, 20, pp_stages=1)

        result = resolve_resume_path(str(tmp_path), num_stages=2)
        assert result is not None
        assert result.name == "step_10"

    def test_with_no_step_holding_every_stage_the_old_choice_is_kept(
        self, tmp_path, caplog, monkeypatch
    ):
        """A checkpoint saved with fewer stages fails to load instead of starting over.

        Saved before the degree was recorded, it looks like a save whose later
        stages never ran. With nothing better to resume, the scan returns it as
        it did before, and the load refuses it, naming both layouts.
        """
        import logging

        self._let_caplog_see_kempnerforge(monkeypatch)
        _durable_step_dir(tmp_path, 5, pp_stages=2)
        _durable_step_dir(tmp_path, 10, pp_stages=2)

        with caplog.at_level(logging.WARNING, logger="kempnerforge"):
            result = resolve_resume_path(str(tmp_path), num_stages=4)
        assert result is not None
        assert result.name == "step_10"
        assert "another pipeline degree" in caplog.text

    @staticmethod
    def _record_degree(step_dir, degree: int) -> None:
        (step_dir / "metadata.json").write_text(json.dumps({"step": 1, "pp": degree}))

    def test_a_checkpoint_of_another_recorded_degree_is_resumed_as_found(
        self, tmp_path, caplog, monkeypatch
    ):
        """It is complete, so no fallback picks an older step; the load refuses it."""
        import logging

        self._let_caplog_see_kempnerforge(monkeypatch)
        _durable_step_dir(tmp_path, 5, pp_stages=4)
        saved = _durable_step_dir(tmp_path, 10, pp_stages=2)
        self._record_degree(saved, 2)
        torch.save({"step": 10, "tokens_seen": 0}, saved / "train_state.pt")
        (tmp_path / "latest").symlink_to("step_10")

        with caplog.at_level(logging.INFO, logger="kempnerforge"):
            result = resolve_resume_path(str(tmp_path), num_stages=4)
        assert result is not None
        assert result.name == "step_10"
        assert "found latest checkpoint" in caplog.text
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    @staticmethod
    def _let_caplog_see_kempnerforge(monkeypatch):
        """``_configure_root`` sets ``propagate = False`` on the ``kempnerforge``
        logger, which blocks pytest's caplog at the python root. Same workaround
        as ``TestFlexSdpaBackendWarning`` in ``test_config.py``; without it these
        pass alone and fail once anything else has configured logging.
        """
        import logging

        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)

    def test_no_durable_checkpoint_is_reported_at_error(self, tmp_path, caplog, monkeypatch):
        """A run that plainly meant to resume, and cannot, must not whisper.

        Before the durability test this failed inside dcp.load, which was at
        least loud. Returning None is the better behaviour, but every saved step
        has to be re-trained, so it is reported at a level nobody filters out.
        """
        import logging

        self._let_caplog_see_kempnerforge(monkeypatch)
        partial = tmp_path / "step_20"
        (partial / "pp0").mkdir(parents=True)

        with caplog.at_level(logging.ERROR):
            assert resolve_resume_path(str(tmp_path)) is None

        errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert errors, "no ERROR record for a resume that found nothing durable"
        assert "else from step 0" in errors[0].getMessage()

    def test_an_empty_dir_does_not_report_an_error(self, tmp_path, caplog, monkeypatch):
        """Nothing to resume from is ordinary; only unusable checkpoints are not."""
        import logging

        self._let_caplog_see_kempnerforge(monkeypatch)
        with caplog.at_level(logging.ERROR):
            assert resolve_resume_path(str(tmp_path)) is None
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]

    def test_step_dir_without_stage_dirs_is_not_durable(self, tmp_path):
        """A directory holding no stage at all holds nothing to resume from."""
        _durable_step_dir(tmp_path, 10)
        empty = tmp_path / "step_20"
        (empty / "not_a_stage").mkdir(parents=True)

        result = resolve_resume_path(str(tmp_path))
        assert result is not None
        assert result.name == "step_10"

    def test_skips_a_save_that_stopped_before_its_train_state(self, tmp_path, caplog, monkeypatch):
        """DCP shards with optimizer state and no ``train_state.pt`` are a save cut short.

        A synchronous save writes the shards, then ``train_state.pt``. Cut short in between,
        the first save of a run leaves no ``latest``, and resuming the directory would continue
        its weights and optimizer moments from step 0.
        """
        import logging

        self._let_caplog_see_kempnerforge(monkeypatch)
        _saved_step_dir(tmp_path, 10, optimizer=True, train_state=True)
        stopped = _saved_step_dir(tmp_path, 20, optimizer=True, train_state=False)

        with caplog.at_level(logging.WARNING):
            result = resolve_resume_path(str(tmp_path))

        assert result is not None
        assert result.name == "step_10"
        skipped = f"skipping {stopped}: it holds optimizer state but no train_state.pt"
        assert any(skipped in r.getMessage() for r in caplog.records), caplog.text

    def test_keeps_a_weights_only_checkpoint_without_train_state(self, tmp_path):
        """A checkpoint without optimizer state, like an ``hf-to-dcp`` import, needs none."""
        _saved_step_dir(tmp_path, 10, optimizer=True, train_state=True)
        _saved_step_dir(tmp_path, 20, optimizer=False, train_state=False)

        result = resolve_resume_path(str(tmp_path))
        assert result is not None
        assert result.name == "step_20"

    def test_skips_a_pipeline_parallel_save_without_its_train_state(self, tmp_path):
        """Every ``pp{k}`` stage holds optimizer state, and the shared train state is missing."""
        _saved_step_dir(tmp_path, 10, optimizer=True, train_state=True, pp_stages=2)
        _saved_step_dir(tmp_path, 20, optimizer=True, train_state=False, pp_stages=2)

        result = resolve_resume_path(str(tmp_path))
        assert result is not None
        assert result.name == "step_10"

    def test_the_stage_fallback_skips_a_save_without_its_train_state(self, tmp_path):
        """A step short of a stage that also lost ``train_state.pt`` is not resumed either.

        With no step holding every stage, the fallback still applies the train state check, so
        it starts over rather than pick a save the load refuses, and takes an older step that
        lacks only a stage when there is one.
        """
        _saved_step_dir(tmp_path, 20, optimizer=True, train_state=False, pp_stages=1)
        assert resolve_resume_path(str(tmp_path), num_stages=2) is None

        _saved_step_dir(tmp_path, 10, optimizer=True, train_state=True, pp_stages=1)
        result = resolve_resume_path(str(tmp_path), num_stages=2)
        assert result is not None
        assert result.name == "step_10"

    def test_none_when_every_save_lacks_its_train_state(self, tmp_path, caplog, monkeypatch):
        """The first save of a run cut short: start from step 0, or from the checkpoint
        checkpoint.resume_path or checkpoint.load_path names, and say so at ERROR."""
        import logging

        self._let_caplog_see_kempnerforge(monkeypatch)
        _saved_step_dir(tmp_path, 20, optimizer=True, train_state=False)

        with caplog.at_level(logging.ERROR):
            assert resolve_resume_path(str(tmp_path)) is None

        errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
        assert errors, "no ERROR record for a resume that found no complete save"
        assert (
            "none holds a complete save; starting from checkpoint.resume_path or "
            "checkpoint.load_path if one is set, else from step 0" in errors[0]
        ), errors[0]

    @pytest.mark.parametrize("lost", ["train_state.pt", "metadata.json"])
    def test_latest_that_lost_a_file_gives_way_to_a_complete_step(
        self, tmp_path, caplog, monkeypatch, lost
    ):
        """``latest`` is checked like a ``step_N``, so the newest complete step is resumed."""
        import logging

        self._let_caplog_see_kempnerforge(monkeypatch)
        _saved_step_dir(tmp_path, 10, optimizer=True, train_state=True)
        torn = _saved_step_dir(tmp_path, 20, optimizer=True, train_state=True)
        (torn / lost).unlink()
        (tmp_path / "latest").symlink_to("step_20")

        with caplog.at_level(logging.WARNING):
            result = resolve_resume_path(str(tmp_path))

        assert result is not None
        assert result.name == "step_10"
        skipped = f"Auto-resume: skipping latest -> {torn.resolve()}"
        assert any(skipped in r.getMessage() for r in caplog.records), caplog.text

    @pytest.mark.parametrize("lost", ["train_state.pt", "metadata.json"])
    def test_latest_that_lost_a_file_is_still_followed_when_nothing_is_complete(
        self, tmp_path, caplog, monkeypatch, lost
    ):
        """``latest`` names a committed checkpoint whose weights are all there, so the load
        reports what it lost, instead of the run starting over."""
        import logging

        self._let_caplog_see_kempnerforge(monkeypatch)
        torn = _saved_step_dir(tmp_path, 20, optimizer=True, train_state=True)
        (torn / lost).unlink()
        (tmp_path / "latest").symlink_to("step_20")

        with caplog.at_level(logging.ERROR):
            result = resolve_resume_path(str(tmp_path))

        assert result is not None
        assert result.name == "step_20"
        errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
        assert any("is a complete save; resuming latest" in e and lost in e for e in errors)

    def test_skips_a_save_without_its_metadata_record(self, tmp_path, caplog, monkeypatch):
        """A save writes ``metadata.json`` after ``train_state.pt``, so without it the save did
        not finish, or the file was lost."""
        import logging

        self._let_caplog_see_kempnerforge(monkeypatch)
        _saved_step_dir(tmp_path, 10, optimizer=True, train_state=True)
        stopped = _saved_step_dir(tmp_path, 20, optimizer=True, train_state=True, record=False)

        with caplog.at_level(logging.WARNING):
            result = resolve_resume_path(str(tmp_path))

        assert result is not None
        assert result.name == "step_10"
        skipped = f"skipping {stopped}: it has train_state.pt but no metadata.json"
        assert any(skipped in r.getMessage() for r in caplog.records), caplog.text

    def test_unreadable_dcp_metadata_is_left_for_the_load(self, tmp_path, caplog, monkeypatch):
        """An empty ``.metadata`` does not count as optimizer state; the load reports it."""
        import logging

        self._let_caplog_see_kempnerforge(monkeypatch)
        _saved_step_dir(tmp_path, 10, optimizer=True, train_state=True)
        damaged = _durable_step_dir(tmp_path, 20)

        with caplog.at_level(logging.WARNING):
            result = resolve_resume_path(str(tmp_path))

        assert result is not None
        assert result.name == "step_20"
        unread = f"Could not read {damaged / '.metadata'} to tell whether it holds optimizer state"
        assert any(unread in r.getMessage() for r in caplog.records), caplog.text

    @pytest.mark.parametrize("train_state", [False, True], ids=["no_train_state", "no_record"])
    def test_a_weights_only_caller_keeps_a_save_without_its_train_state(
        self, tmp_path, train_state
    ):
        """Evaluation loads the weights alone, so the newest save with durable shards serves it."""
        _saved_step_dir(tmp_path, 10, optimizer=True, train_state=True)
        _saved_step_dir(tmp_path, 20, optimizer=True, train_state=train_state, record=False)
        (tmp_path / "step_30").mkdir()

        result = resolve_resume_path(str(tmp_path), require_train_state=False)
        assert result is not None
        assert result.name == "step_20"


class TestWorkerSignalShielding:
    """SIGTERM is delivered to the process group, so it reaches DataLoader
    workers too. Workers that die take the emergency checkpoint with them:
    the main process fails fetching its next batch and raises before the loop
    reaches its should_shutdown() check.
    """

    def _restoring(self, fn):
        """Run fn with the process's shutdown-signal handlers restored after."""
        saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGUSR1)}
        try:
            fn()
        finally:
            for s, h in saved.items():
                signal.signal(s, h)

    def test_ignores_both_shutdown_signals(self):
        def check():
            ignore_shutdown_signals_in_worker(0)
            assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
            assert signal.getsignal(signal.SIGUSR1) is signal.SIG_IGN

        self._restoring(check)

    def test_sigterm_does_not_kill_the_caller(self):
        """The point of the shield: the signal arrives and is survived."""

        def check():
            ignore_shutdown_signals_in_worker(0)
            os.kill(os.getpid(), signal.SIGTERM)

        self._restoring(check)

    def test_dataloader_installs_the_shield(self):
        """StatefulDataLoader must wire the shield, not just export it."""
        from torch.utils.data import TensorDataset

        from kempnerforge.config.schema import DataConfig
        from kempnerforge.data.dataloader import StatefulDataLoader

        dataset = TensorDataset(torch.arange(8).float().unsqueeze(1))
        loader = StatefulDataLoader(
            dataset, batch_size=2, config=DataConfig(num_workers=2, pin_memory=False)
        )
        assert loader._dataloader.worker_init_fn is ignore_shutdown_signals_in_worker


class TestResumeStepNames:
    """Auto-resume reads a step only from a whole ``step_<N>`` name (#426)."""

    def test_a_complete_copy_named_step_9_old_is_not_step_9(self, tmp_path):
        """With no ``latest``, the scan resumes step_5, not the copy beside it."""
        for name, step in (("step_5", 5), ("step_9_old", 9)):
            d = tmp_path / name
            d.mkdir()
            (d / ".metadata").write_text("")
            torch.save({"step": step, "tokens_seen": 0}, d / "train_state.pt")
            (d / "metadata.json").write_text(json.dumps({"step": step, "tokens_seen": 0}))

        assert resolve_resume_path(str(tmp_path)) == tmp_path / "step_5"
