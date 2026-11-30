"""Graceful shutdown via signal handling.

Handles SIGTERM (SLURM preemption / graceful shutdown) and SIGUSR1
(SLURM requeue) by setting a flag that the training loop checks after
each step. On signal, the loop saves an emergency checkpoint and exits.

Timeout protection ensures the process exits even if graceful shutdown
stalls (e.g., stuck in NCCL collective).
"""

from __future__ import annotations

import logging
import signal
import threading
from types import FrameType

logger = logging.getLogger(__name__)

_SHUTDOWN_SIGNALS = (signal.SIGTERM, signal.SIGUSR1)


def ignore_shutdown_signals_in_worker(worker_id: int) -> None:
    """``worker_init_fn`` that makes a DataLoader worker ignore shutdown signals.

    SLURM preemption and ``torchrun`` teardown signal the whole process group,
    not a single PID, so SIGTERM reaches every DataLoader worker as well as the
    rank's main process. Workers install no handler, take the default action and
    die at once. The main process — which handles the signal cooperatively, by
    setting a flag and finishing its step — then fails fetching its next
    micro-batch, and that failure escapes before the loop reaches its
    ``should_shutdown()`` check, so no emergency checkpoint is written.

    Ignoring the shutdown signals in the worker keeps it serving long enough for
    the step to finish, which puts the emergency save back on the loop's normal
    path rather than on an exception path.

    The cost: ``multiprocessing.Process.terminate()`` is itself SIGTERM, so a
    shielded worker cannot be reaped that way, and ``multiprocessing``'s exit
    hook, which terminates leftover workers and then joins them, would block
    on one forever. Workers are therefore shut down through the loader's
    sentinel path: ``StatefulDataLoader.close`` and ``StreamingDataLoader.close``,
    which the training loop calls on every exit path and a process calls at
    exit for every loader whose workers are still alive. Nothing closes a
    plain ``DataLoader`` at exit: its caller has to call ``shutdown_workers``
    itself.

    Args:
        worker_id: Worker index, supplied by ``DataLoader``. Unused.
    """
    for sig in _SHUTDOWN_SIGNALS:
        signal.signal(sig, signal.SIG_IGN)


class ShutdownHandler:
    """Cooperative shutdown handler for long-running training jobs.

    Register this handler before the training loop. The training loop
    checks ``should_shutdown()`` after each step and takes appropriate
    action (save checkpoint, clean up, exit).

    If the graceful shutdown exceeds ``timeout_sec``, a forced exit is
    triggered via ``os._exit`` to avoid hanging on stuck collectives.

    Usage::

        handler = ShutdownHandler(timeout_sec=120)
        handler.register()

        for step in range(max_steps):
            train_step()
            handler.reinstall()
            if handler.should_shutdown():
                save_checkpoint()
                break
        wait_for_checkpoint()
        handler.finish()

    Args:
        timeout_sec: Maximum seconds allowed for graceful shutdown before
            forced exit. Set to 0 to disable the timeout.
    """

    def __init__(self, timeout_sec: float = 600.0) -> None:
        self._shutdown_requested = False
        self._signal_received: signal.Signals | None = None
        self._timeout_sec = timeout_sec
        self._timer: threading.Timer | None = None
        self._original_handlers: dict[signal.Signals, signal._HANDLER] = {}

    @property
    def shutdown_requested(self) -> bool:
        """Whether a shutdown was requested, by a signal or by ``request()``."""
        return self._shutdown_requested

    @property
    def signal_received(self) -> signal.Signals | None:
        """The signal that triggered shutdown, or None."""
        return self._signal_received

    def should_shutdown(self) -> bool:
        """Check if the training loop should exit.

        Call this after each training step.
        """
        return self._shutdown_requested

    def request(self) -> None:
        """Request a shutdown without a signal, as when another rank received one.

        Sets the flag and starts the forced-exit timer as a signal does, so a
        rank that stops because another rank was signaled is bounded by its own
        timer too. Calling it again changes nothing.
        """
        self._shutdown_requested = True
        self._start_timer()

    def register(self) -> None:
        """Register signal handlers for SIGTERM and SIGUSR1.

        Must be called from the main thread.
        """
        for sig in _SHUTDOWN_SIGNALS:
            self._original_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, self._handle_signal)
        logger.info("Shutdown handler registered (SIGTERM, SIGUSR1)")

    def reinstall(self) -> None:
        """Install the handlers again; a no-op unless registered, or off the main thread.

        Native code can replace a handler below Python, where
        ``signal.getsignal`` cannot see it: the LLVM inside Triton does on its
        first in-process compile, after which SIGUSR1 does nothing. Only the
        main thread can install a handler, so on any other thread, such as a
        training loop run off the main thread, this does nothing.
        """
        if threading.current_thread() is not threading.main_thread():
            return
        for sig in self._original_handlers:
            signal.signal(sig, self._handle_signal)

    def unregister(self) -> None:
        """Restore the original signal handlers; the forced-exit timer stays armed."""
        for sig, handler in self._original_handlers.items():
            signal.signal(sig, handler)
        self._original_handlers.clear()

    def cancel_watchdog(self) -> None:
        """Cancel the forced-exit timer, leaving the signal handlers installed."""
        self._cancel_timer()

    def finish(self) -> None:
        """Call once the emergency checkpoint is durable and teardown is done.

        Restores the signal handlers and cancels the forced-exit timer, so it
        must come after the last step that a second signal or a hang could cut
        short: the checkpoint flush, and tearing down the process group.
        """
        self.unregister()
        self.cancel_watchdog()
        if self._shutdown_requested:
            logger.info("Graceful shutdown complete")

    def _handle_signal(self, signum: int, frame: FrameType | None) -> None:
        """Signal handler — sets the shutdown flag and starts the timeout."""
        sig = signal.Signals(signum)
        self._shutdown_requested = True
        self._signal_received = sig
        logger.warning(f"Received {sig.name}; requesting graceful shutdown")
        self._start_timer()

    def _start_timer(self) -> None:
        """Start the forced-exit timer, once, unless the timeout is 0."""
        if self._timeout_sec > 0 and self._timer is None:
            self._timer = threading.Timer(self._timeout_sec, self._force_exit)
            self._timer.daemon = True
            self._timer.start()
            logger.info(f"Forced exit in {self._timeout_sec}s if shutdown not complete")

    def _force_exit(self) -> None:
        """Force-exit the process if graceful shutdown takes too long."""
        import os

        logger.error(f"Graceful shutdown timed out after {self._timeout_sec}s; forcing exit")
        os._exit(1)

    def _cancel_timer(self) -> None:
        """Cancel the forced-exit timer if active."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
