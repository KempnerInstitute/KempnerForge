"""The forced-exit timer fits the launch script's signal lead, so it can fire first (#556).

The launch scripts export ``KEMPNERFORGE_SHUTDOWN_LEAD_SEC``. With ``train.shutdown_timeout_sec``
unset, a ``SIGTERM`` gets three quarters of it, or 600 s without it, while a ``SIGUSR1``, the
manual stop that no kill follows, keeps 600 s. The scripts themselves are checked in
``test_slurm_scripts.py``.
"""

from __future__ import annotations

import logging
import math
import os
import signal
import sys
import threading

import pytest

import kempnerforge.resilience.signal_handler as signal_handler
from kempnerforge.config.loader import load_config
from kempnerforge.config.training import TrainConfig
from kempnerforge.metrics.logger import _RankFilter
from kempnerforge.resilience.signal_handler import (
    DEFAULT_SHUTDOWN_TIMEOUT_SEC,
    SHUTDOWN_LEAD_ENV,
    ShutdownHandler,
    resolve_shutdown_timeouts,
)


@pytest.fixture
def lead(monkeypatch):
    """Set ``KEMPNERFORGE_SHUTDOWN_LEAD_SEC`` for the test, or unset it with None."""

    def set_lead(value: str | None) -> None:
        if value is None:
            monkeypatch.delenv(SHUTDOWN_LEAD_ENV, raising=False)
        else:
            monkeypatch.setenv(SHUTDOWN_LEAD_ENV, value)

    return set_lead


@pytest.fixture
def warnings(caplog, monkeypatch):
    """The messages of the warnings ``kempnerforge`` loggers emit during the test."""
    monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
    caplog.set_level(logging.WARNING, logger="kempnerforge")
    return lambda: [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.fixture
def registered(monkeypatch):
    """Register a handler for the test, with its forced exit replaced; finish it after."""
    handlers: list[ShutdownHandler] = []

    def register(handler: ShutdownHandler, force_exit=lambda: None) -> ShutdownHandler:
        monkeypatch.setattr(handler, "_force_exit", force_exit)
        handler.register()
        handlers.append(handler)
        return handler

    yield register
    for handler in handlers:
        handler.finish()


class TestResolveShutdownTimeouts:
    def test_without_a_lead_both_are_600_s(self, lead, warnings):
        lead(None)
        assert resolve_shutdown_timeouts(None) == (DEFAULT_SHUTDOWN_TIMEOUT_SEC,) * 2
        assert DEFAULT_SHUTDOWN_TIMEOUT_SEC == 600.0
        assert warnings() == []

    @pytest.mark.parametrize(("raw", "sigterm"), [("120", 90.0), ("30", 22.5), (" 200 ", 150.0)])
    def test_under_a_lead_a_sigterm_gets_three_quarters_of_it(self, lead, raw, sigterm):
        """A ``SIGUSR1``, which no kill follows, keeps 600 s."""
        lead(raw)
        assert resolve_shutdown_timeouts(None) == (600.0, sigterm)

    def test_an_empty_lead_counts_as_unset(self, lead):
        lead("")
        assert resolve_shutdown_timeouts(None) == (600.0, 600.0)

    @pytest.mark.parametrize("raw", ["abc", "0", "-5", "nan", "inf"])
    def test_a_lead_that_is_not_a_positive_number_of_seconds_is_refused(self, lead, raw):
        lead(raw)
        with pytest.raises(ValueError, match=f"{SHUTDOWN_LEAD_ENV} must be a positive number"):
            resolve_shutdown_timeouts(None)

    def test_a_timeout_below_the_lead_applies_to_both_signals(self, lead, warnings):
        lead("120")
        assert resolve_shutdown_timeouts(100.0) == (100.0, 100.0)
        assert warnings() == []

    @pytest.mark.parametrize("configured", [120.0, 600.0])
    def test_a_timeout_the_launcher_can_kill_first_is_kept_with_a_warning(
        self, lead, warnings, configured
    ):
        """At or past the lead the ranks can be killed before the timer fires."""
        lead("120")
        assert resolve_shutdown_timeouts(configured) == (configured, configured)
        (message,) = warnings()
        assert f"train.shutdown_timeout_sec={configured:g} is not below the 120 s" in message

    def test_zero_disables_the_timer_without_a_warning(self, lead, warnings):
        lead("120")
        assert resolve_shutdown_timeouts(0.0) == (0.0, 0.0)
        assert warnings() == []

    def test_without_a_lead_a_timeout_is_kept_without_a_warning(self, lead, warnings):
        lead(None)
        assert resolve_shutdown_timeouts(900.0) == (900.0, 900.0)
        assert warnings() == []

    def test_training_refuses_a_malformed_lead_before_the_process_group_starts(
        self, lead, monkeypatch
    ):
        import kempnerforge.training.entry as entry
        from kempnerforge.config.job import JobConfig

        started: list = []
        monkeypatch.setattr(entry, "setup_distributed", lambda config: started.append(config))
        lead("two minutes")
        with pytest.raises(ValueError, match=f"{SHUTDOWN_LEAD_ENV} must be a positive number"):
            entry.run_training(JobConfig())
        assert started == []


class TestEachSignalsTimeout:
    """``ShutdownHandler`` arms each signal's timeout, and a ``SIGTERM`` that comes once a
    longer timer is running brings the forced exit forward to its own."""

    def test_a_sigusr1_keeps_600_s_under_a_lead(self, lead, registered):
        lead("120")
        handler = registered(ShutdownHandler())
        os.kill(os.getpid(), signal.SIGUSR1)
        assert handler._armed_sec == 600.0

    def test_a_sigterm_gets_three_quarters_of_the_lead(self, lead, registered):
        lead("120")
        handler = registered(ShutdownHandler())
        os.kill(os.getpid(), signal.SIGTERM)
        assert handler._armed_sec == 90.0

    @pytest.mark.parametrize("first", ["SIGUSR1", "request"])
    def test_a_sigterm_after_a_longer_timer_brings_the_exit_forward(self, lead, registered, first):
        lead("120")
        handler = registered(ShutdownHandler())
        if first == "request":
            handler.request()
        else:
            os.kill(os.getpid(), signal.SIGUSR1)
        longer = handler._timer
        os.kill(os.getpid(), signal.SIGTERM)
        assert handler._armed_sec == 90.0
        assert handler._timer is not longer
        assert longer is not None and longer.finished.is_set()

    def test_a_sigusr1_after_a_sigterm_leaves_its_timer(self, lead, registered):
        lead("120")
        handler = registered(ShutdownHandler())
        os.kill(os.getpid(), signal.SIGTERM)
        timer = handler._timer
        os.kill(os.getpid(), signal.SIGUSR1)
        assert handler._timer is timer
        assert handler._armed_sec == 90.0

    def test_a_manual_stop_outlasts_the_sigterm_budget(self, lead, registered):
        """Under a 0.4 s lead a ``SIGUSR1`` stop runs on past 0.3 s; a ``SIGTERM`` then forces
        the exit 0.3 s later."""
        lead("0.4")
        forced = threading.Event()
        registered(ShutdownHandler(), force_exit=forced.set)
        os.kill(os.getpid(), signal.SIGUSR1)
        assert not forced.wait(0.6)
        os.kill(os.getpid(), signal.SIGTERM)
        assert forced.wait(5)

    def test_none_resolves_as_training_does(self, lead, registered):
        """A custom entry point may pass the raw ``train.shutdown_timeout_sec``."""
        lead("120")
        handler = registered(ShutdownHandler(timeout_sec=None))
        os.kill(os.getpid(), signal.SIGTERM)
        assert handler._armed_sec == 90.0
        assert (handler._timeout_sec, handler._sigterm_timeout_sec) == (600.0, 90.0)

    def test_a_number_applies_to_both_signals(self, lead):
        lead("120")
        handler = ShutdownHandler(timeout_sec=45)
        assert (handler._timeout_sec, handler._sigterm_timeout_sec) == (45, 45)

    def test_none_keeps_a_given_sigterm_timeout(self, lead):
        """Only the timeout left as ``None`` is resolved; a given SIGTERM timeout is kept."""
        lead("120")
        handler = ShutdownHandler(timeout_sec=None, sigterm_timeout_sec=30)
        assert (handler._timeout_sec, handler._sigterm_timeout_sec) == (600.0, 30)


class TestASignalWhileArming:
    """A signal whose handler runs in the middle of a call that arms the timer raises nothing,
    leaves exactly one timer running, and keeps the earliest deadline.

    A handler runs on the main thread between two bytecodes of the call it interrupts. A trace
    calls it before each line of this module that the first call runs, one line per run, which
    covers every point between building, configuring, publishing and starting a timer.
    """

    @staticmethod
    def _arm(handler: ShutdownHandler, first: str, nested: str, at: int) -> int:
        """Arm by ``first``, with ``nested``'s handler run before its ``at``-th line (0: never).

        Returns the number of lines the arming ran in this module.
        """
        ran = [0]

        def local(frame, event, arg):
            if event == "line":
                ran[0] += 1
                if ran[0] == at:
                    handler._handle_signal(getattr(signal, nested), None)
            return local

        def trace(frame, event, arg):
            return local if frame.f_code.co_filename == signal_handler.__file__ else None

        previous = sys.gettrace()
        sys.settrace(trace)
        try:
            if first == "request":
                handler.request()
            else:
                handler._handle_signal(getattr(signal, first), None)
        finally:
            sys.settrace(previous)
        return ran[0]

    @pytest.mark.parametrize(
        ("first", "nested"),
        [("request", "SIGTERM"), ("SIGUSR1", "SIGTERM"), ("SIGTERM", "SIGUSR1")],
    )
    def test_before_any_line_one_timer_runs_and_the_earliest_deadline_holds(
        self, monkeypatch, first, nested
    ):
        """The SIGTERM's 90 s beats the 600 s of a SIGUSR1 or a ``request()``, whichever
        call it interrupts or is interrupted by."""
        made: list[list[threading.Timer]] = [[]]

        class Recorded(threading.Timer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                made[0].append(self)

        monkeypatch.setattr(threading, "Timer", Recorded)

        def fresh() -> ShutdownHandler:
            made[0] = []
            handler = ShutdownHandler(timeout_sec=600, sigterm_timeout_sec=90)
            handler._force_exit = lambda: None
            return handler

        lines = self._arm(fresh(), first, nested, 0)
        for timer in made[0]:
            timer.cancel()
        assert lines >= 5, f"the trace saw {lines} lines of the arming"
        wrong: list[str] = []
        for at in range(1, lines + 1):
            handler = fresh()
            try:
                self._arm(handler, first, nested, at)
            except Exception as e:
                wrong.append(f"line {at}: {type(e).__name__}: {e}")
            else:
                running = [t for t in made[0] if t.ident is not None and not t.finished.is_set()]
                if running != [handler._timer] or handler._armed_sec != 90.0:
                    wrong.append(f"line {at}: {len(running)} running, {handler._armed_sec:g}s")
            for timer in made[0]:
                timer.cancel()
        assert wrong == [], f"{len(wrong)} of {lines} points go wrong, such as {wrong[:4]}"


class TestShutdownLinesOnEveryRank:
    def test_the_signal_and_forced_exit_lines_pass_the_rank_filter_off_rank_0(
        self, monkeypatch, caplog
    ):
        """Under ``srun --kill-on-bad-exit=1`` the first rank to exit ends the step, so the
        rank whose timer fires logs it itself, whatever its rank."""
        monkeypatch.setenv("RANK", "1")
        monkeypatch.setattr(logging.getLogger("kempnerforge"), "propagate", True)
        monkeypatch.setattr(os, "_exit", lambda code: None)
        caplog.set_level(logging.INFO, logger="kempnerforge")
        handler = ShutdownHandler(timeout_sec=300)
        handler.register()
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            handler._force_exit()
        finally:
            handler.finish()
        passes = {r.getMessage(): _RankFilter(rank=0).filter(r) for r in caplog.records}
        assert passes["Received SIGTERM; requesting graceful shutdown"]
        assert passes["Forced exit in 300s if shutdown not complete"]
        assert passes["Graceful shutdown timed out after 300s; forcing exit"]
        assert not passes["Graceful shutdown complete"]


class TestShutdownTimeoutConfig:
    def test_unset_by_default(self):
        assert TrainConfig().shutdown_timeout_sec is None

    def test_a_cli_value_loads_as_seconds(self):
        config = load_config(cli_args=["--train.shutdown_timeout_sec=45"])
        assert config.train.shutdown_timeout_sec == 45.0

    @pytest.mark.parametrize("value", [-1.0, math.nan, math.inf])
    def test_a_negative_or_non_finite_timeout_is_refused(self, value):
        with pytest.raises(ValueError, match="shutdown_timeout_sec must be a finite number"):
            TrainConfig(shutdown_timeout_sec=value)
