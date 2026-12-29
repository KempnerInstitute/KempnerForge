"""Unit tests for the MLflow backend, its bounded calls and its config, over a fake mlflow."""

from __future__ import annotations

import builtins
import importlib.abc
import importlib.machinery
import io
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import types
from dataclasses import asdict
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

import kempnerforge.metrics.mlflow.auth as auth_mod
import kempnerforge.metrics.mlflow.backend as backend_mod
import kempnerforge.metrics.mlflow.worker as worker_mod
from kempnerforge.config import load_config
from kempnerforge.config.schema import (
    DataConfig,
    DatasetSource,
    JobConfig,
    MetricsConfig,
    ModelConfig,
)
from kempnerforge.metrics.mlflow.backend import (
    MLflowBackend,
    _flatten_config_params,
    _git_state,
    _resolve_mlflow_experiment,
)
from kempnerforge.metrics.tracker import MetricsTracker


class _FakeMlflow:
    """Stand-in `mlflow` module for MLflowBackend tests (no real tracking server)."""

    def __init__(self):
        self._run = types.SimpleNamespace(
            info=types.SimpleNamespace(run_id="run-xyz", run_name="run-a")
        )
        self.log_steps: list = []
        self.logged_metrics: list = []
        self.start_run_ids: list = []
        self.end_run_calls = 0
        self.logged_params: list = []
        self.logged_tags: list = []
        self.last_set_tag_synchronous = None
        self.logged_dicts: list = []
        self.uploaded_files: list = []
        self.history_steps: list = []
        self.calls: list = []
        self.tracking_uris: list = []
        self.lifecycle_threads: dict = {}
        self.steps_at_end: list | None = None
        self.sampling_intervals: list = []
        self.ended: list = []
        self.monitor_alive = False
        self._active = threading.local()

    def set_tracking_uri(self, uri):
        self.tracking_uris.append(uri)

    def set_experiment(self, *a, **k):
        pass

    def set_system_metrics_sampling_interval(self, interval):
        self.sampling_intervals.append(interval)

    def start_run(self, run_id=None, run_name=None, log_system_metrics=False):
        self.start_run_ids.append(run_id)
        self.lifecycle_threads["start_run"] = threading.get_ident()
        self._active.run = self._run
        self.monitor_alive = log_system_metrics
        return self._run

    def log_metrics(self, metrics, step=None, run_id=None, synchronous=None):
        self.calls.append(("log_metrics", run_id, threading.get_ident()))
        self.log_steps.append(step)
        self.logged_metrics.append(metrics)
        self.last_log_metrics_synchronous = synchronous

    def log_params(self, params, run_id=None, synchronous=None):
        self.calls.append(("log_params", run_id, threading.get_ident()))
        self.logged_params.append(params)
        self.last_log_params_synchronous = synchronous

    def end_run(self):
        self.lifecycle_threads["end_run"] = threading.get_ident()
        self.steps_at_end = list(self.log_steps)
        self.end_run_calls += 1
        run = getattr(self._active, "run", None)
        if run is not None:
            self.ended.append(run.info.run_id)
            self.monitor_alive = False
            self._active.run = None

    def MlflowClient(self, *a, **k):
        steps = [types.SimpleNamespace(step=s) for s in self.history_steps]

        def set_tag(run_id, key, value, synchronous=None):
            self.calls.append(("set_tag", run_id, threading.get_ident()))
            self.logged_tags.append((key, value))
            self.last_set_tag_synchronous = synchronous

        def log_dict(run_id, dictionary, artifact_file):
            self.calls.append(("log_dict", run_id, threading.get_ident()))
            self.logged_dicts.append((artifact_file, dictionary))

        def log_artifact(run_id, local_path, artifact_path=None):
            self.calls.append(("log_artifact", run_id, threading.get_ident()))
            with open(local_path, "rb") as f:
                self.uploaded_files.append((os.path.basename(local_path), f.read()))

        return types.SimpleNamespace(
            get_metric_history=lambda run_id, key: steps,
            set_tag=set_tag,
            log_dict=log_dict,
            log_artifact=log_artifact,
        )


_MLFLOW_IMPORT_ENV = (
    "MLFLOW_HTTP_REQUEST_TIMEOUT",
    "MLFLOW_HTTP_REQUEST_MAX_RETRIES",
    "MLFLOW_DATABRICKS_ENDPOINT_HTTP_RETRY_TIMEOUT",
    "MLFLOW_DISABLE_TELEMETRY",
)


@pytest.fixture(autouse=True)
def _unset_mlflow_import_env(monkeypatch):
    """Start each test without the import defaults; the caller's values are restored afterwards."""
    for name in _MLFLOW_IMPORT_ENV:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


_TRACKING_ENV = (
    "MLFLOW_TRACKING_URI",
    "MLFLOW_EXPERIMENT",
    "MLFLOW_EXPERIMENT_ID",
    "DATABRICKS_HOST",
    "DATABRICKS_TOKEN",
    "DATABRICKS_API_TOKEN",
    "DATABRICKS_CONFIG_PROFILE",
)


@pytest.fixture(autouse=True)
def _unset_tracking_env(monkeypatch):
    """Start each test without the shell's MLflow tracking and Databricks auth variables."""
    for name in _TRACKING_ENV:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


@pytest.fixture(autouse=True)
def _no_profile_mismatch_warned_yet(monkeypatch):
    """Start each test before any Databricks profile mismatch was warned in this process."""
    monkeypatch.setattr(auth_mod, "_profile_mismatches_warned", set())


@pytest.fixture
def real_mlflow(monkeypatch):
    """The installed mlflow over local file stores, skipped when it is absent.

    ``set_tracking_uri`` and ``set_experiment`` keep the tracking URI and the active experiment
    in module globals for the rest of the process, and a file store draws from Python's global
    ``random`` to name a run or an experiment, so all three are put back after the test. The
    variables MLflow exports are in ``_TRACKING_ENV``.
    """
    mlflow = pytest.importorskip("mlflow")
    import mlflow.tracking._tracking_service.utils as tracking_utils
    import mlflow.tracking.fluent as fluent

    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setattr(tracking_utils, "_tracking_uri", tracking_utils._tracking_uri)
    monkeypatch.setattr(fluent, "_active_experiment_id", fluent._active_experiment_id)
    state = random.getstate()
    yield mlflow
    random.setstate(state)


@pytest.fixture(autouse=True)
def _no_git_and_no_launch_toml(monkeypatch):
    """Start each test outside any repository and with no config file on the command line."""
    monkeypatch.setattr(backend_mod, "_git_state", lambda: None)
    monkeypatch.setattr(sys, "argv", ["pytest"])


@pytest.fixture(autouse=True)
def _close_what_the_test_built(monkeypatch):
    """Close every MLflow backend and tracking worker a test builds, so no thread outlives it."""
    built: list = []
    for cls in (MLflowBackend, worker_mod._BestEffortWorker):

        def init(self, *args, _init=cls.__init__, **kwargs):
            _init(self, *args, **kwargs)
            built.append(self)

        monkeypatch.setattr(cls, "__init__", init)
    yield
    for obj in reversed(built):
        obj.close()
    for worker in built:
        if isinstance(worker, worker_mod._BestEffortWorker) and worker._thread.ident is not None:
            worker._thread.join(10)
            assert not worker._thread.is_alive()
    for t in threading.enumerate():
        if t is threading.current_thread() or not t.is_alive():
            continue
        if t.name.endswith(("-tracking", "-call", "-run")):
            t.join(15)
            assert not t.is_alive(), f"leaked tracking thread: {t.name}"


def _flush(backend, timeout=10.0):
    """Wait until the backend's worker has attempted every call queued so far."""
    assert backend._worker.flush(timeout)


def _park_log_metrics(fm):
    """Make fm.log_metrics wait at a gate, so calls queued behind it stay queued until it opens."""
    gate, entered = threading.Event(), threading.Event()
    deliver = fm.log_metrics

    def parked(metrics, step=None, run_id=None, synchronous=None):
        entered.set()
        gate.wait(timeout=10)
        deliver(metrics, step=step, run_id=run_id)

    fm.log_metrics = parked
    return gate, entered


def _capture_warnings(monkeypatch) -> list[str]:
    seen: list[str] = []
    for module in (backend_mod, worker_mod, auth_mod):
        monkeypatch.setattr(module.logger, "warning", lambda msg, *a, **k: seen.append(str(msg)))
    return seen


def _capture_debug(monkeypatch) -> list[str]:
    seen: list[str] = []
    monkeypatch.setattr(backend_mod.logger, "debug", lambda msg, *a, **k: seen.append(str(msg)))
    return seen


def _mlflow_cfg(**kw):
    base = dict(
        enable_mlflow=True,
        mlflow_tracking_uri="http://localhost:5000",
        mlflow_experiment="exp",
        mlflow_log_system_metrics=False,
    )
    base.update(kw)
    return MetricsConfig(**base)


class TestMLflowBackend:
    def test_init_no_crash(self):
        backend = MLflowBackend(MetricsConfig(enable_mlflow=True))
        assert backend._active is None

    def test_mlflow_handles_import_error(self, monkeypatch):
        """ImportError inside _ensure_init flips _active to False and warns to run uv sync."""
        warnings_seen = _capture_warnings(monkeypatch)
        monkeypatch.setitem(sys.modules, "mlflow", None)
        backend = MLflowBackend(
            MetricsConfig(enable_mlflow=True, mlflow_tracking_uri="http://localhost:5000")
        )
        backend.log({"train/loss": 1.0}, step=1)
        assert backend._active is False
        assert len(warnings_seen) == 1
        assert warnings_seen[0].startswith("MLflow backend disabled by a failed import (")
        assert "mlflow" in warnings_seen[0]
        assert warnings_seen[0].endswith("the environment is incomplete, run: uv sync")

    def test_an_import_error_from_another_package_names_it_in_the_warning(self, monkeypatch):
        """Every import init makes is covered, so the warning carries the one that failed."""
        warnings_seen = _capture_warnings(monkeypatch)

        def _no_sdk(*args, **kwargs):
            raise ImportError("No module named 'databricks.sdk'")

        fm = _FakeMlflow()
        fm.set_tracking_uri = _no_sdk
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        backend = MLflowBackend(_mlflow_cfg())
        backend.log({"train/loss": 1.0}, step=1)
        assert backend._active is False
        assert warnings_seen == [
            "MLflow backend disabled by a failed import (No module named 'databricks.sdk'); "
            "the environment is incomplete, run: uv sync"
        ]

    def test_mlflow_handles_init_exception(self, monkeypatch):
        """A non-ImportError from mlflow (e.g. tracking/auth) flips _active = False."""
        mlflow = pytest.importorskip("mlflow")

        def _boom(*args, **kwargs):
            raise RuntimeError("simulated tracking failure")

        monkeypatch.setattr(mlflow, "set_tracking_uri", _boom)
        backend = MLflowBackend(
            MetricsConfig(enable_mlflow=True, mlflow_tracking_uri="sqlite:///x.db")
        )
        backend.log({"train/loss": 1.0}, step=1)
        assert backend._active is False

    def test_resume_falls_back_to_new_run_when_id_missing(self, monkeypatch):
        """A stale saved run_id (run deleted) starts a fresh run, like wandb resume='allow'."""
        import types

        tried: list = []
        fake_run = types.SimpleNamespace(
            info=types.SimpleNamespace(run_id="new-run-123", run_name="new-run")
        )

        def fake_start_run(run_id=None, run_name=None, log_system_metrics=False):
            tried.append(run_id)
            if run_id is not None:
                raise RuntimeError("RESOURCE_DOES_NOT_EXIST")
            return fake_run

        fake_mlflow = types.SimpleNamespace(
            set_tracking_uri=lambda *a, **k: None,
            set_experiment=lambda *a, **k: None,
            set_system_metrics_sampling_interval=lambda *a, **k: None,
            start_run=fake_start_run,
            log_params=lambda *a, **k: None,
            MlflowClient=lambda *a, **k: types.SimpleNamespace(set_tag=lambda *a, **k: None),
            log_metrics=lambda *a, **k: None,
            end_run=lambda *a, **k: None,
        )
        monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
        cfg = MetricsConfig(
            enable_mlflow=True,
            mlflow_tracking_uri="http://localhost:5000",
            mlflow_run_id="stale-id",
            mlflow_log_system_metrics=False,
        )
        backend = MLflowBackend(cfg)
        backend.log({"train/loss": 1.0}, step=1)
        assert backend._active is True
        assert cfg.mlflow_run_id == "new-run-123"
        assert tried == ["stale-id", None]

    def test_log_retries_after_transient_failure(self, monkeypatch):
        """A transient log error is swallowed (warned) but does NOT disable the backend;
        the next step retries and succeeds. (Finding #1)"""
        fm = _FakeMlflow()
        state = {"n": 0}

        def flaky_log(metrics, step=None, run_id=None, synchronous=None):
            state["n"] += 1
            if state["n"] == 1:
                raise RuntimeError("transient network blip")
            fm.log_steps.append(step)

        fm.log_metrics = flaky_log
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        warnings_seen = _capture_warnings(monkeypatch)
        backend = MLflowBackend(_mlflow_cfg())
        backend.log({"train/loss": 2.0}, step=1)
        _flush(backend)
        backend.log({"train/loss": 1.5}, step=2)
        _flush(backend)
        assert backend._active is True
        assert state["n"] == 2
        assert fm.log_steps == [2]
        assert len(warnings_seen) == 1 and "transient network blip" in warnings_seen[0]

    def test_worker_calls_pin_synchronous_logging(self, monkeypatch):
        """synchronous=True on worker calls: MLFLOW_ENABLE_ASYNC_LOGGING must not divert
        work into mlflow's own unbounded queue, which would bypass the worker's bounds."""
        monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_LOGGING", "true")
        fm = _FakeMlflow()
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        job = JobConfig(model=ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=256))
        backend = MLflowBackend(_mlflow_cfg(), job_config=job)
        backend.log({"train/loss": 1.0}, step=1)
        _flush(backend)
        assert fm.last_log_metrics_synchronous is True
        assert fm.last_log_params_synchronous is True
        assert fm.last_set_tag_synchronous is True

    def test_resume_skips_already_logged_steps(self, monkeypatch):
        """On resume, steps already recorded in the run are not re-logged. (Finding #2)"""
        fm = _FakeMlflow()
        fm.history_steps = [1, 2, 3, 4]
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        backend = MLflowBackend(_mlflow_cfg(mlflow_run_id="existing-run"))
        backend.log({"train/loss": 1.2}, step=3)
        backend.log({"train/loss": 1.0}, step=4)
        backend.log({"train/loss": 0.8}, step=5)
        _flush(backend)
        assert fm.log_steps == [5]

    def test_bad_env_experiment_disables_with_clear_message(self, monkeypatch):
        """Non-absolute $MLFLOW_EXPERIMENT on Databricks disables with a specific message,
        not the generic 'MLflow init failed'. (Finding #3)"""
        monkeypatch.setenv("MLFLOW_EXPERIMENT", "bare-name")
        warnings_seen: list = []
        monkeypatch.setattr(
            backend_mod.logger, "warning", lambda msg, *a, **k: warnings_seen.append(str(msg))
        )
        fm = _FakeMlflow()
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        backend = MLflowBackend(MetricsConfig(enable_mlflow=True))
        backend.log({"train/loss": 1.0}, step=1)
        assert backend._active is False
        assert fm.start_run_ids == []
        text = " ".join(warnings_seen).lower()
        assert "absolute" in text and "disabled" in text
        assert "init failed" not in text

    def test_null_experiment_disables_on_databricks(self, monkeypatch):
        """On Databricks, an unresolvable experiment (None) disables the backend instead of
        logging into the default experiment. (Finding #7)"""
        monkeypatch.setattr(backend_mod, "_resolve_mlflow_experiment", lambda cfg, uri: None)
        fm = _FakeMlflow()
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        backend = MLflowBackend(MetricsConfig(enable_mlflow=True))
        backend.log({"train/loss": 1.0}, step=1)
        assert backend._active is False
        assert fm.start_run_ids == []

    def test_resume_transient_error_does_not_fork(self, monkeypatch):
        """A transient error resuming a still-valid run must NOT fork a new run; it disables
        instead so history isn't split. (Finding #8)"""
        fm = _FakeMlflow()

        def start_run(run_id=None, run_name=None, log_system_metrics=False):
            fm.start_run_ids.append(run_id)
            if run_id is not None:
                raise RuntimeError("503 Service Unavailable")
            return fm._run

        fm.start_run = start_run
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        backend = MLflowBackend(_mlflow_cfg(mlflow_run_id="live-run"))
        backend.log({"train/loss": 1.0}, step=1)
        assert backend._active is False
        assert fm.start_run_ids == ["live-run"]

    def test_close_ends_run_even_when_inactive(self, monkeypatch):
        """Once a run is started, close() ends it even if the backend was later marked
        inactive, so the run isn't left RUNNING. (Finding #11)"""
        fm = _FakeMlflow()
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        backend = MLflowBackend(_mlflow_cfg())
        backend.log({"train/loss": 1.0}, step=1)
        backend._active = False
        backend.close()
        assert fm.end_run_calls == 1

    def test_close_survives_end_run_error(self, monkeypatch):
        """A failing end_run at teardown warns but does not raise."""
        fm = _FakeMlflow()

        def boom_end():
            raise RuntimeError("server gone")

        fm.end_run = boom_end
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        backend = MLflowBackend(_mlflow_cfg())
        backend.log({"train/loss": 1.0}, step=1)
        backend.close()

    def test_databricks_token_mirror_and_metadata(self, monkeypatch):
        """DATABRICKS_API_TOKEN is mirrored to DATABRICKS_TOKEN, the system-metrics interval
        is set when enabled, and a fresh run logs flattened params + tags."""
        monkeypatch.setenv("DATABRICKS_HOST", "https://x.cloud.databricks.com")
        monkeypatch.setenv("DATABRICKS_API_TOKEN", "dapi-x")
        monkeypatch.delenv("DATABRICKS_TOKEN", raising=False)
        monkeypatch.setattr(backend_mod, "_resolve_mlflow_experiment", lambda c, u: "/Users/me/p")
        fm = _FakeMlflow()
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        cfg = MetricsConfig(enable_mlflow=True, mlflow_log_system_metrics=True)
        job = JobConfig(model=ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=256))
        backend = MLflowBackend(cfg, job_config=job)
        backend.log({"train/loss": 1.0}, step=1)
        _flush(backend)
        assert backend._active is True
        assert os.environ["DATABRICKS_TOKEN"] == "dapi-x"
        assert fm.logged_params and fm.logged_tags


def _fake_databricks_sdk(monkeypatch, workspace_client):
    """Serve `databricks.sdk.WorkspaceClient` from `workspace_client`, whatever is installed."""
    sdk = types.ModuleType("databricks.sdk")
    sdk.WorkspaceClient = workspace_client
    monkeypatch.setitem(sys.modules, "databricks", types.ModuleType("databricks"))
    monkeypatch.setitem(sys.modules, "databricks.sdk", sdk)


def _workspace_of(user):
    """The client WorkspaceClient() returns once credentials resolve."""
    me = types.SimpleNamespace(user_name=user)
    return types.SimpleNamespace(current_user=types.SimpleNamespace(me=lambda: me))


def _no_credentials(**kwargs):
    raise ValueError("default auth: cannot configure default credentials")


def _assert_names_auth_routes(message):
    for route in ("DATABRICKS_TOKEN", "~/.databrickscfg", "databricks://<profile>", "OAuth"):
        assert route in message


def _init_backend(monkeypatch, cfg, fm=None, job=None):
    """Run a backend's lazy init (the first log) over a fake mlflow; return both."""
    fm = fm or _FakeMlflow()
    monkeypatch.setitem(sys.modules, "mlflow", fm)
    backend = MLflowBackend(cfg, job_config=job)
    backend.log({"train/loss": 1.0}, step=1)
    return backend, fm


class TestMlflowTrackingUri:
    """The URI is the config field if set, else $MLFLOW_TRACKING_URI, else Databricks."""

    def test_default_is_databricks_and_needs_no_credentials_in_the_env(self, monkeypatch):
        cfg = MetricsConfig(enable_mlflow=True, mlflow_experiment="/Users/me/p")
        backend, fm = _init_backend(monkeypatch, cfg)
        assert backend._active is True
        assert fm.tracking_uris == ["databricks"]

    def test_env_uri_wins_over_the_default(self, monkeypatch):
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        cfg = MetricsConfig(enable_mlflow=True, mlflow_experiment="bare-name")
        backend, fm = _init_backend(monkeypatch, cfg)
        assert backend._active is True
        assert fm.tracking_uris == ["http://localhost:5000"]

    def test_explicit_config_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "databricks://profile-a")
        cfg = _mlflow_cfg(mlflow_tracking_uri="http://localhost:5001")
        backend, fm = _init_backend(monkeypatch, cfg)
        assert backend._active is True
        assert fm.tracking_uris == ["http://localhost:5001"]
        assert "DATABRICKS_CONFIG_PROFILE" not in os.environ


class TestMlflowDatabricksAuth:
    @staticmethod
    def _profile_seen_by_sdk(monkeypatch, uri):
        """Init over `uri` with the experiment auto-resolved: (profiles the SDK client was built
        under, the fake mlflow)."""
        built: list = []

        def workspace_client(**kwargs):
            """The profile a real client resolves: the one passed, else the environment's."""
            built.append(kwargs.get("profile") or os.environ.get("DATABRICKS_CONFIG_PROFILE"))
            return _workspace_of("me")

        _fake_databricks_sdk(monkeypatch, workspace_client)
        backend, fm = _init_backend(
            monkeypatch, MetricsConfig(enable_mlflow=True, mlflow_tracking_uri=uri)
        )
        assert backend._active is True
        return built, fm

    def test_profile_uri_selects_that_profile_for_sdk_calls(self, monkeypatch):
        built, fm = self._profile_seen_by_sdk(monkeypatch, "databricks://profile-a")
        assert built == ["profile-a"]
        assert fm.tracking_uris == ["databricks://profile-a"]
        assert os.environ["DATABRICKS_CONFIG_PROFILE"] == "profile-a"

    def test_an_operator_set_profile_is_kept_and_the_lookup_follows_the_uri(self, monkeypatch):
        """MLflow's tracking client takes the URI's profile first, so the experiment lookup does
        too (#463), and the operator's variable is left as it was."""
        monkeypatch.setenv("DATABRICKS_CONFIG_PROFILE", "profile-b")
        built, _ = self._profile_seen_by_sdk(monkeypatch, "databricks://profile-a")
        assert built == ["profile-a"]
        assert os.environ["DATABRICKS_CONFIG_PROFILE"] == "profile-b"

    def test_a_kept_operator_profile_is_warned_once_per_pair(self, monkeypatch):
        """The warning names both profiles. The publisher prepares auth for every checkpoint it
        publishes, so a process warns once for each pair."""
        warnings_seen = _capture_warnings(monkeypatch)
        monkeypatch.setenv("DATABRICKS_CONFIG_PROFILE", "profile-b")
        for _ in range(3):
            auth_mod._prepare_databricks_auth("databricks://profile-a")
        auth_mod._prepare_databricks_auth("databricks://profile-c")
        first, second = warnings_seen
        assert "'profile-a'" in first and "DATABRICKS_CONFIG_PROFILE='profile-b'" in first
        assert "'profile-c'" in second and "DATABRICKS_CONFIG_PROFILE='profile-b'" in second
        assert os.environ["DATABRICKS_CONFIG_PROFILE"] == "profile-b"

    def test_an_operator_set_profile_equal_to_the_uris_is_quiet(self, monkeypatch):
        monkeypatch.setenv("DATABRICKS_CONFIG_PROFILE", "profile-a")
        warnings_seen = _capture_warnings(monkeypatch)
        built, _ = self._profile_seen_by_sdk(monkeypatch, "databricks://profile-a")
        assert built == ["profile-a"] and warnings_seen == []

    def test_an_empty_operator_profile_counts_as_unset(self, monkeypatch):
        """The SDK skips an empty variable, so the URI's profile is exported over it."""
        monkeypatch.setenv("DATABRICKS_CONFIG_PROFILE", "")
        built, _ = self._profile_seen_by_sdk(monkeypatch, "databricks://profile-a")
        assert built == ["profile-a"]
        assert os.environ["DATABRICKS_CONFIG_PROFILE"] == "profile-a"

    @pytest.mark.parametrize("uri", ["databricks", "http://localhost:5000"])
    def test_other_uris_select_no_profile(self, monkeypatch, uri):
        cfg = MetricsConfig(enable_mlflow=True, mlflow_tracking_uri=uri, mlflow_experiment="/e")
        backend, _ = _init_backend(monkeypatch, cfg)
        assert backend._active is True
        assert "DATABRICKS_CONFIG_PROFILE" not in os.environ

    @pytest.mark.parametrize(
        ("uri", "profile"),
        [
            ("databricks://profile-a", "profile-a"),
            ("databricks://profile-a/", "profile-a"),
            ("databricks", None),
            ("databricks://", None),
            ("databricks://scope:prefix", None),
            ("databricks-uc://profile-a", None),
            ("http://localhost:5000", None),
        ],
    )
    def test_profile_a_uri_names(self, uri, profile):
        assert auth_mod._databricks_profile(uri) == profile

    @pytest.mark.parametrize(
        ("env", "uri", "token"),
        [
            ({"DATABRICKS_API_TOKEN": "alias"}, "databricks", "alias"),
            ({"DATABRICKS_API_TOKEN": "alias", "DATABRICKS_TOKEN": "real"}, "databricks", "real"),
            ({"DATABRICKS_API_TOKEN": "alias"}, "databricks://profile-a", "alias"),
            (
                {"DATABRICKS_API_TOKEN": "alias", "DATABRICKS_CONFIG_PROFILE": "profile-b"},
                "databricks",
                "alias",
            ),
            ({"DATABRICKS_API_TOKEN": "alias"}, "http://localhost:5000", None),
        ],
    )
    def test_token_alias_stands_in_for_an_unset_token_on_databricks(
        self, monkeypatch, env, uri, token
    ):
        """DATABRICKS_API_TOKEN is mirrored into DATABRICKS_TOKEN on Databricks, with or without
        a profile, never over a token the operator set, and not at all off Databricks."""
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        cfg = MetricsConfig(enable_mlflow=True, mlflow_tracking_uri=uri, mlflow_experiment="/e")
        _init_backend(monkeypatch, cfg)
        assert os.environ.get("DATABRICKS_TOKEN") == token

    def test_warnings_scrub_credentialed_uris(self, monkeypatch):
        """mlflow and SDK errors can quote the tracking URI; logged warnings must not leak it."""
        fm = _FakeMlflow()

        def unreachable(*a, **k):
            raise RuntimeError("cannot reach http://user:tok@host:5000/api?x=a@b")

        fm.set_experiment = unreachable
        warnings_seen = _capture_warnings(monkeypatch)
        cfg = MetricsConfig(enable_mlflow=True, mlflow_experiment="/Users/me/p")
        backend, _ = _init_backend(monkeypatch, cfg, fm)
        assert backend._active is False
        (message,) = warnings_seen
        assert "user:tok@" not in message
        assert "http://host:5000/api?x=a@b" in message

    def test_rate_limited_warnings_scrub_credentialed_uris(self, monkeypatch):
        warnings_seen = _capture_warnings(monkeypatch)
        warn = worker_mod._RateLimitedWarning(300.0)
        warn("log_metrics failed (https://u:p@h/x); points may be lost")
        assert warnings_seen == ["log_metrics failed (https://h/x); points may be lost"]
        plain = "log_metrics failed (https://host?x=a@b#c@d)"
        worker_mod._RateLimitedWarning(300.0)(plain)
        assert warnings_seen[-1] == plain

    def test_rejected_credentials_disable_with_the_auth_routes_named(self, monkeypatch):
        fm = _FakeMlflow()

        def unauthenticated(*a, **k):
            raise RuntimeError("401 Unauthenticated")

        fm.set_experiment = unauthenticated
        warnings_seen = _capture_warnings(monkeypatch)
        cfg = MetricsConfig(enable_mlflow=True, mlflow_experiment="/Users/me/p")
        backend, _ = _init_backend(monkeypatch, cfg, fm)
        assert backend._active is False and fm.start_run_ids == []
        (message,) = warnings_seen
        assert message.startswith("MLflow init failed: 401 Unauthenticated (")
        _assert_names_auth_routes(message)

    def test_missing_credentials_disable_with_the_auth_routes_named(self, monkeypatch):
        """No auth route resolves: the SDK builds no client, the experiment path cannot be
        auto-resolved, and init disables with both messages instead of raising."""
        _fake_databricks_sdk(monkeypatch, _no_credentials)
        warnings_seen = _capture_warnings(monkeypatch)
        backend, fm = _init_backend(monkeypatch, MetricsConfig(enable_mlflow=True))
        assert backend._active is False and fm.start_run_ids == []
        resolve_failed, disabled = warnings_seen
        assert resolve_failed.startswith(
            "Could not auto-resolve Databricks experiment path: "
            "default auth: cannot configure default credentials ("
        )
        _assert_names_auth_routes(resolve_failed)
        assert disabled == (
            "MLflow disabled: could not resolve a Databricks experiment path "
            "(set mlflow_experiment or $MLFLOW_EXPERIMENT to an absolute path)"
        )

    def test_a_missing_sdk_is_not_a_credentials_problem(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "databricks.sdk", None)
        warnings_seen = _capture_warnings(monkeypatch)
        backend, _ = _init_backend(monkeypatch, MetricsConfig(enable_mlflow=True))
        assert backend._active is False
        resolve_failed, _ = warnings_seen
        assert resolve_failed.startswith("Could not auto-resolve Databricks experiment path: ")
        assert "databrickscfg" not in resolve_failed

    def test_a_failure_off_databricks_is_not_a_credentials_problem(self, monkeypatch):
        fm = _FakeMlflow()

        def refused(*a, **k):
            raise ConnectionError("connection refused")

        fm.set_experiment = refused
        warnings_seen = _capture_warnings(monkeypatch)
        backend, _ = _init_backend(monkeypatch, _mlflow_cfg(), fm)
        assert backend._active is False
        assert warnings_seen == ["MLflow init failed: connection refused"]

    @pytest.mark.parametrize("credentials", ["found", "missing"])
    def test_kf_never_opens_a_credential_file(self, monkeypatch, tmp_path, credentials):
        """Credential files are the SDK's to read: init opens none itself, found or missing."""
        opened: list[str] = []

        def recording(real):
            def wrapper(file, *args, **kwargs):
                if not isinstance(file, int):
                    opened.append(os.fsdecode(file))
                return real(file, *args, **kwargs)

            return wrapper

        for owner in (builtins, io, os):
            monkeypatch.setattr(owner, "open", recording(owner.open))
        credential_path = tmp_path / ".databrickscfg"
        for read in (builtins.open, io.open, lambda path: os.open(path, os.O_RDONLY)):
            with pytest.raises(FileNotFoundError):
                read(credential_path)
        assert len(opened) == 3 and all("databrickscfg" in path for path in opened)
        opened.clear()

        _fake_databricks_sdk(
            monkeypatch,
            (lambda **kwargs: _workspace_of("me")) if credentials == "found" else _no_credentials,
        )
        cfg = MetricsConfig(enable_mlflow=True, mlflow_tracking_uri="databricks://profile-a")
        backend, _ = _init_backend(monkeypatch, cfg)
        assert backend._active is (credentials == "found")
        backend.close()
        assert [path for path in opened if "databrickscfg" in path] == []


def _job():
    return JobConfig(model=ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=256))


def _started(monkeypatch, cfg, job=None):
    """Init a backend through its first log and wait for its queued metadata calls to land."""
    backend, fm = _init_backend(monkeypatch, cfg, job=job)
    _flush(backend)
    return backend, fm


def _record_deadlines(monkeypatch, backend) -> dict:
    """The deadline each submit to the backend's worker asked for (None = the worker default)."""
    seen: dict = {}
    submit = backend._worker.submit

    def spy(what, fn, deadline=None):
        seen[what] = deadline
        return submit(what, fn, deadline)

    monkeypatch.setattr(backend._worker, "submit", spy)
    return seen


def _init_repo(path, monkeypatch, commit=True):
    """A git repository at `path`, made the working directory; returns a runner for git there."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    for name in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
        monkeypatch.setenv(name, "tester")
    for name in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"):
        monkeypatch.setenv(name, "tester@example.com")

    def git(*args):
        cmd = ["git", "-c", "commit.gpgsign=false", *args]
        return subprocess.run(
            cmd, cwd=path, check=True, capture_output=True, text=True
        ).stdout.strip()

    path.mkdir()
    git("init", "-q")
    if commit:
        (path / "a.txt").write_text("one\n")
        git("add", "a.txt")
        git("commit", "-q", "-m", "first")
    monkeypatch.chdir(path)
    return git


@pytest.fixture
def git_repo(tmp_path, monkeypatch):
    """A repository with one commit as the working directory: (path, git runner)."""
    path = tmp_path / "repo"
    return path, _init_repo(path, monkeypatch)


class TestMlflowRunMetadata:
    """A new run gets its description, tags, git commit and config files; a resumed one none."""

    def test_description_and_tags_are_set_on_a_new_run(self, monkeypatch):
        cfg = _mlflow_cfg(
            mlflow_description="ablation, no pooling", mlflow_tags={"team": "vlm", "stage": "2"}
        )
        _, fm = _started(monkeypatch, cfg)
        keys = [key for key, _ in fm.logged_tags]
        assert keys == ["host", "slurm_job_id", "mlflow.note.content", "team", "stage"]
        tags = dict(fm.logged_tags)
        assert tags["mlflow.note.content"] == "ablation, no pooling"
        assert (tags["team"], tags["stage"]) == ("vlm", "2")
        tag_calls = [(run_id, thread) for kind, run_id, thread in fm.calls if kind == "set_tag"]
        assert {run_id for run_id, _ in tag_calls} == {"run-xyz"}
        assert threading.get_ident() not in {thread for _, thread in tag_calls}

    def test_configured_tags_override_the_automatic_ones(self, monkeypatch):
        monkeypatch.setattr(backend_mod, "_git_state", lambda: ("a" * 40, False))
        cfg = _mlflow_cfg(mlflow_tags={"host": "my-node", "mlflow.source.git.commit": "pinned"})
        _, fm = _started(monkeypatch, cfg)
        tags = dict(fm.logged_tags)
        assert tags["host"] == "my-node"
        assert tags["mlflow.source.git.commit"] == "pinned"
        assert tags["mlflow.source.git.dirty"] == "false"
        assert [key for key, _ in fm.logged_tags].count("host") == 1

    def test_nothing_is_applied_again_on_resume(self, monkeypatch, tmp_path):
        toml = tmp_path / "run.toml"
        toml.write_text("[train]\n")
        monkeypatch.setattr(sys, "argv", ["train.py", str(toml)])
        git_asked: list = []
        monkeypatch.setattr(backend_mod, "_git_state", lambda: git_asked.append(1))
        cfg = _mlflow_cfg(
            mlflow_run_id="existing-run", mlflow_description="d", mlflow_tags={"team": "vlm"}
        )
        backend, fm = _started(monkeypatch, cfg, job=_job())
        assert backend._active is True and fm.start_run_ids == ["existing-run"]
        assert fm.logged_tags == [] and fm.logged_params == []
        assert fm.logged_dicts == [] and fm.uploaded_files == []
        assert git_asked == []

    def test_defaults_add_no_configured_metadata(self, monkeypatch):
        job = _job()
        _, fm = _started(monkeypatch, _mlflow_cfg(), job=job)
        assert [key for key, _ in fm.logged_tags] == ["host", "slurm_job_id"]
        params = {k: v for batch in fm.logged_params for k, v in batch.items()}
        assert params == _flatten_config_params(job)
        assert not [k for k in params if "mlflow_tags" in k or "mlflow_description" in k]
        assert [name for name, _ in fm.logged_dicts] == ["config.json"]
        assert fm.uploaded_files == []

    def test_a_new_run_is_tagged_with_the_commit_it_runs_at(self, monkeypatch, git_repo):
        monkeypatch.setattr(backend_mod, "_git_state", _git_state)
        repo, git = git_repo
        _, fm = _started(monkeypatch, _mlflow_cfg())
        assert dict(fm.logged_tags)["mlflow.source.git.commit"] == git("rev-parse", "HEAD")
        assert dict(fm.logged_tags)["mlflow.source.git.dirty"] == "false"
        (repo / "a.txt").write_text("changed\n")
        _, fm = _started(monkeypatch, _mlflow_cfg())
        assert dict(fm.logged_tags)["mlflow.source.git.dirty"] == "true"

    def test_git_is_queried_on_the_worker_never_on_the_calling_thread(self, monkeypatch):
        asked: list = []
        monkeypatch.setattr(backend_mod, "_git_state", lambda: asked.append(threading.get_ident()))
        _started(monkeypatch, _mlflow_cfg())
        assert len(asked) == 1 and asked[0] != threading.get_ident()

    def test_an_unknown_dirty_state_sets_only_the_commit(self, monkeypatch):
        monkeypatch.setattr(backend_mod, "_git_state", lambda: ("b" * 40, None))
        _, fm = _started(monkeypatch, _mlflow_cfg())
        assert dict(fm.logged_tags)["mlflow.source.git.commit"] == "b" * 40
        assert "mlflow.source.git.dirty" not in dict(fm.logged_tags)

    def test_a_missing_git_skips_the_tag_without_a_warning(self, monkeypatch, tmp_path):
        monkeypatch.setattr(backend_mod, "_git_state", _git_state)
        monkeypatch.setenv("PATH", str(tmp_path))
        warnings_seen = _capture_warnings(monkeypatch)
        debug_seen = _capture_debug(monkeypatch)
        backend, fm = _started(monkeypatch, _mlflow_cfg())
        assert backend._active is True
        assert [key for key, _ in fm.logged_tags] == ["host", "slurm_job_id"]
        assert warnings_seen == []
        assert any("git rev-parse did not run" in note for note in debug_seen)

    def test_config_json_is_uploaded_with_the_upload_deadline_and_the_run_id(self, monkeypatch):
        fm = _FakeMlflow()
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        job = _job()
        backend = MLflowBackend(_mlflow_cfg(), job_config=job)
        deadlines = _record_deadlines(monkeypatch, backend)
        backend.log({"train/loss": 1.0}, step=1)
        _flush(backend)
        assert fm.logged_dicts == [("config.json", asdict(job))]
        assert deadlines["upload config.json"] == backend_mod._UPLOAD_DEADLINE_S == 180.0
        assert deadlines["set_tag host"] is None and deadlines["log_params"] is None
        uploads = [(run_id, thread) for kind, run_id, thread in fm.calls if kind == "log_dict"]
        assert [run_id for run_id, _ in uploads] == ["run-xyz"]
        assert uploads[0][1] != threading.get_ident()

    @pytest.mark.parametrize("relative", [False, True])
    def test_the_launch_toml_is_uploaded_when_the_command_line_names_it(
        self, monkeypatch, tmp_path, relative
    ):
        toml = tmp_path / "run.toml"
        toml.write_text("[train]\nmax_steps = 3\n")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["train.py", "run.toml" if relative else str(toml)])
        fm = _FakeMlflow()
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        backend = MLflowBackend(_mlflow_cfg())
        deadlines = _record_deadlines(monkeypatch, backend)
        backend.log({"train/loss": 1.0}, step=1)
        _flush(backend)
        assert fm.uploaded_files == [("run.toml", toml.read_bytes())]
        assert deadlines["upload launch config"] == backend_mod._UPLOAD_DEADLINE_S
        (run_id, thread) = [(r, t) for kind, r, t in fm.calls if kind == "log_artifact"][0]
        assert run_id == "run-xyz" and thread != threading.get_ident()

    @pytest.mark.parametrize(
        "argv",
        [
            ["train.py"],
            ["train.py", "--train.max_steps=5"],
            ["pytest", "tests/unit"],
            ["train.py", "missing.toml"],
            ["train.py", "dir.toml"],
        ],
    )
    def test_a_launch_config_that_is_not_there_is_skipped_quietly(
        self, monkeypatch, tmp_path, argv
    ):
        (tmp_path / "dir.toml").mkdir()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", argv)
        warnings_seen = _capture_warnings(monkeypatch)
        debug_seen = _capture_debug(monkeypatch)
        backend, fm = _started(monkeypatch, _mlflow_cfg())
        assert backend._active is True and fm.uploaded_files == []
        assert warnings_seen == []
        assert any("launch config" in note for note in debug_seen)

    def test_a_hung_upload_is_abandoned_at_the_upload_deadline(self, monkeypatch):
        fm = _FakeMlflow()
        release = threading.Event()
        client = fm.MlflowClient

        def hanging_client():
            hung = client()
            hung.log_dict = lambda run_id, dictionary, artifact_file: release.wait()
            return hung

        fm.MlflowClient = hanging_client
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        monkeypatch.setattr(backend_mod, "_UPLOAD_DEADLINE_S", 0.2)
        warnings_seen = _capture_warnings(monkeypatch)
        backend = MLflowBackend(_mlflow_cfg(), job_config=_job())
        try:
            backend.log({"train/loss": 1.0}, step=1)
            backend.log({"train/loss": 0.5}, step=2)
            _flush(backend)
            assert fm.log_steps == [1, 2]
            hung_warnings = [w for w in warnings_seen if "upload config.json" in w]
            assert len(hung_warnings) == 1 and "0.2s" in hung_warnings[0]
        finally:
            release.set()


def _completed(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(["git"], returncode, stdout, stderr)


class TestGitState:
    def test_reports_the_head_commit_and_whether_tracked_files_differ(self, git_repo):
        repo, git = git_repo
        sha = git("rev-parse", "HEAD")
        assert _git_state() == (sha, False)
        (repo / "untracked.txt").write_text("x")
        assert _git_state() == (sha, False)
        (repo / "a.txt").write_text("two\n")
        assert _git_state() == (sha, True)

    def test_nothing_to_report_outside_a_repository(self, monkeypatch, tmp_path):
        if shutil.which("git") is None:
            pytest.skip("git is not installed")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
        debug_seen = _capture_debug(monkeypatch)
        assert _git_state() is None
        assert len(debug_seen) == 1 and "git rev-parse exited" in debug_seen[0]

    def test_nothing_to_report_before_the_first_commit(self, monkeypatch, tmp_path):
        _init_repo(tmp_path / "empty", monkeypatch, commit=False)
        assert _git_state() is None

    @pytest.mark.parametrize(
        ("outcomes", "state", "note"),
        [
            ([subprocess.TimeoutExpired("git", 10)], None, "git rev-parse did not run"),
            ([_completed(128, stderr="fatal: not a git repository")], None, "exited 128: fatal"),
            ([_completed(0, "HEAD\n")], None, "'HEAD', not a commit id"),
            (
                [_completed(0, "c" * 40 + "\n"), subprocess.TimeoutExpired("git", 10)],
                ("c" * 40, None),
                "git status did not run",
            ),
            (
                [_completed(0, "c" * 40 + "\n"), _completed(1, stderr="fatal: index")],
                ("c" * 40, None),
                "git status exited 1",
            ),
            ([_completed(0, "d" * 64 + "\n"), _completed(0, " M a.txt\n")], ("d" * 64, True), ""),
        ],
    )
    def test_a_failing_or_odd_git_never_raises(self, monkeypatch, outcomes, state, note):
        queue = list(outcomes)

        def run(cmd, **kwargs):
            outcome = queue.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(backend_mod.subprocess, "run", run)
        warnings_seen = _capture_warnings(monkeypatch)
        debug_seen = _capture_debug(monkeypatch)
        assert _git_state() == state
        assert warnings_seen == []
        assert len(debug_seen) == (1 if note else 0)
        assert all(note in n for n in debug_seen)


class TestResolveMlflowExperiment:
    def test_env_experiment_must_be_absolute_on_databricks(self, monkeypatch):
        """Non-absolute $MLFLOW_EXPERIMENT is rejected on Databricks (config-guard parity)."""
        monkeypatch.setenv("MLFLOW_EXPERIMENT", "bare-name")
        with pytest.raises(ValueError, match="absolute workspace path"):
            _resolve_mlflow_experiment(MetricsConfig(enable_mlflow=True), "databricks")

    def test_env_experiment_bare_ok_for_non_databricks(self, monkeypatch):
        monkeypatch.setenv("MLFLOW_EXPERIMENT", "bare-name")
        cfg = MetricsConfig(enable_mlflow=True, mlflow_tracking_uri="http://localhost:5000")
        assert _resolve_mlflow_experiment(cfg, "http://localhost:5000") == "bare-name"

    def test_auto_resolves_databricks_user_path(self, monkeypatch):
        """With no experiment set on Databricks, derive /Users/<sdk-user>/<project>."""
        monkeypatch.delenv("MLFLOW_EXPERIMENT", raising=False)

        class _WC:
            def __init__(self):
                self.current_user = types.SimpleNamespace(
                    me=lambda: types.SimpleNamespace(user_name="abbas")
                )

        fake_sdk = types.ModuleType("databricks.sdk")
        fake_sdk.WorkspaceClient = _WC
        monkeypatch.setitem(sys.modules, "databricks", types.ModuleType("databricks"))
        monkeypatch.setitem(sys.modules, "databricks.sdk", fake_sdk)
        cfg = MetricsConfig(enable_mlflow=True, wandb_project="proj")
        assert _resolve_mlflow_experiment(cfg, "databricks") == "/Users/abbas/proj"

    @pytest.mark.parametrize(
        ("uri", "kwargs"),
        [
            ("databricks://profile-a", {"profile": "profile-a"}),
            ("databricks://profile-a/", {"profile": "profile-a"}),
            ("databricks", {}),
            ("databricks://scope:prefix", {}),
        ],
    )
    def test_auto_resolve_builds_its_client_with_the_uris_profile(self, monkeypatch, uri, kwargs):
        """As MLflow does: the URI's profile when it names one, else no ``profile=`` at all, so
        auth the SDK resolves from the environment alone (OIDC among it) still applies."""
        seen: list = []

        def workspace_client(**passed):
            seen.append(passed)
            return _workspace_of("abbas")

        _fake_databricks_sdk(monkeypatch, workspace_client)
        cfg = MetricsConfig(enable_mlflow=True, wandb_project="proj")
        assert _resolve_mlflow_experiment(cfg, uri) == "/Users/abbas/proj"
        assert seen == [kwargs]

    def test_auto_resolve_failure_returns_none(self, monkeypatch):
        """If the SDK lookup fails, auto-resolution returns None (backend then disables)."""
        monkeypatch.delenv("MLFLOW_EXPERIMENT", raising=False)

        class _WC:
            def __init__(self):
                raise RuntimeError("no sdk creds")

        fake_sdk = types.ModuleType("databricks.sdk")
        fake_sdk.WorkspaceClient = _WC
        monkeypatch.setitem(sys.modules, "databricks", types.ModuleType("databricks"))
        monkeypatch.setitem(sys.modules, "databricks.sdk", fake_sdk)
        assert _resolve_mlflow_experiment(MetricsConfig(enable_mlflow=True), "databricks") is None


class TestMlflowHelpers:
    def test_run_gone_by_error_code(self):
        e = RuntimeError("boom")
        e.error_code = "RESOURCE_DOES_NOT_EXIST"
        assert backend_mod._mlflow_run_gone(e) is True

    def test_run_gone_by_message(self):
        assert backend_mod._mlflow_run_gone(RuntimeError("run is in the deleted state")) is True

    def test_transient_error_is_not_gone(self):
        assert backend_mod._mlflow_run_gone(RuntimeError("503 Service Unavailable")) is False

    def test_last_step_from_history(self):
        fm = _FakeMlflow()
        fm.history_steps = [2, 7, 5]
        assert backend_mod._mlflow_last_step(fm, "rid") == 7

    def test_last_step_empty_history(self):
        assert backend_mod._mlflow_last_step(_FakeMlflow(), "rid") is None

    def test_last_step_handles_error(self):
        class _M:
            def MlflowClient(self):
                raise RuntimeError("no client")

        assert backend_mod._mlflow_last_step(_M(), "rid") is None


class _ImportSpy(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serves `fake` for `import mlflow` and records the import defaults in force at the time."""

    def __init__(self, fake):
        self.fake = fake
        self.env_at_import: dict = {}

    def find_spec(self, name, path=None, target=None):
        return importlib.machinery.ModuleSpec(name, self) if name == "mlflow" else None

    def create_module(self, spec):
        self.env_at_import = {n: os.environ.get(n) for n in _MLFLOW_IMPORT_ENV}
        return self.fake

    def exec_module(self, module):
        pass


def _import_mlflow_via_spy(monkeypatch) -> _ImportSpy:
    """Run the backend's first `import mlflow` for real, against a fake served by a spy."""
    fm = _FakeMlflow()
    spy = _ImportSpy(fm)
    monkeypatch.setitem(sys.modules, "mlflow", fm)
    del sys.modules["mlflow"]
    monkeypatch.setattr(sys, "meta_path", [spy, *sys.meta_path])
    backend = MLflowBackend(_mlflow_cfg())
    backend.log({"train/loss": 1.0}, step=1)
    assert backend._active is True
    backend.close()
    return spy


class TestMLflowBestEffort:
    """Tracking calls are bounded in time: the training thread never waits on the server."""

    def test_import_defaults_are_set_before_mlflow_is_imported(self, monkeypatch):
        spy = _import_mlflow_via_spy(monkeypatch)
        assert spy.env_at_import == {
            "MLFLOW_HTTP_REQUEST_TIMEOUT": "30",
            "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "3",
            "MLFLOW_DATABRICKS_ENDPOINT_HTTP_RETRY_TIMEOUT": "60",
            "MLFLOW_DISABLE_TELEMETRY": "true",
        }

    def test_operator_values_win(self, monkeypatch):
        monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "7")
        monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "9")
        monkeypatch.setenv("MLFLOW_DATABRICKS_ENDPOINT_HTTP_RETRY_TIMEOUT", "11")
        monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "false")
        spy = _import_mlflow_via_spy(monkeypatch)
        assert spy.env_at_import == {
            "MLFLOW_HTTP_REQUEST_TIMEOUT": "7",
            "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "9",
            "MLFLOW_DATABRICKS_ENDPOINT_HTTP_RETRY_TIMEOUT": "11",
            "MLFLOW_DISABLE_TELEMETRY": "false",
        }
        assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "7"
        assert os.environ["MLFLOW_DISABLE_TELEMETRY"] == "false"

    def test_calls_name_the_run_and_run_off_the_calling_thread(self, monkeypatch):
        fm = _FakeMlflow()
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        job = JobConfig(model=ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=256))
        backend = MLflowBackend(_mlflow_cfg(), job_config=job)
        caller = threading.get_ident()
        backend.log({"train/loss": 1, "gpu/peak_gb": 2}, step=1)
        backend.log({"train/loss": 0.5}, step=2)
        backend.close()
        owner = fm.lifecycle_threads["start_run"]
        assert fm.lifecycle_threads == {"start_run": owner, "end_run": owner}
        assert owner != caller
        assert fm.ended == ["run-xyz"]
        kinds = {"log_metrics", "log_params", "set_tag", "log_dict"}
        assert {kind for kind, _, _ in fm.calls} == kinds
        assert {run_id for _, run_id, _ in fm.calls} == {"run-xyz"}
        assert {caller, owner}.isdisjoint(thread for _, _, thread in fm.calls)
        assert fm.log_steps == [1, 2]
        assert fm.logged_metrics == [{"train/loss": 1.0, "gpu/peak_gb": 2.0}, {"train/loss": 0.5}]
        assert all(type(v) is float for m in fm.logged_metrics for v in m.values())
        assert sorted(key for key, _ in fm.logged_tags) == ["host", "slurm_job_id"]
        assert all(len(batch) <= 100 for batch in fm.logged_params)
        logged = {k: v for batch in fm.logged_params for k, v in batch.items()}
        assert logged == _flatten_config_params(job)

    def test_hung_server_never_blocks_the_caller(self, monkeypatch):
        fm = _FakeMlflow()
        release = threading.Event()
        attempted: list = []

        def hung_log(metrics, step=None, run_id=None, synchronous=None):
            attempted.append(step)
            release.wait()

        fm.log_metrics = hung_log
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        monkeypatch.setattr(backend_mod, "_CALL_DEADLINE_S", 0.3)
        warnings_seen = _capture_warnings(monkeypatch)
        backend = MLflowBackend(_mlflow_cfg())
        try:
            start = time.perf_counter()
            for step in (1, 2, 3):
                backend.log({"train/loss": 1.0}, step=step)
            assert time.perf_counter() - start < 5.0
            _flush(backend)
            assert sorted(attempted) == [1, 2, 3]
            assert len([w for w in warnings_seen if "log_metrics" in w]) == 1
        finally:
            release.set()

    def test_full_queue_drops_new_items_without_blocking(self, monkeypatch):
        fm = _FakeMlflow()
        gate, entered = _park_log_metrics(fm)
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        monkeypatch.setattr(backend_mod, "_QUEUE_MAX", 2)
        warnings_seen = _capture_warnings(monkeypatch)
        backend = MLflowBackend(_mlflow_cfg())
        try:
            backend._ensure_init()
            _flush(backend)
            backend.log({"train/loss": 1.0}, step=1)
            assert entered.wait(10)
            start = time.perf_counter()
            for step in (2, 3, 4, 5):
                backend.log({"train/loss": 1.0}, step=step)
            assert time.perf_counter() - start < 5.0
        finally:
            gate.set()
        backend.close()
        assert fm.log_steps == [1, 2, 3]
        assert len([w for w in warnings_seen if "queue full" in w]) == 1

    def test_metrics_are_snapshotted_when_queued(self, monkeypatch):
        fm = _FakeMlflow()
        gate, entered = _park_log_metrics(fm)
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        backend = MLflowBackend(_mlflow_cfg())
        backend.log({"train/loss": 0.0}, step=1)
        assert entered.wait(10)
        metrics = {"train/loss": 1.0}
        backend.log(metrics, step=2)
        metrics["train/loss"] = 99.0
        gate.set()
        backend.close()
        assert fm.logged_metrics == [{"train/loss": 0.0}, {"train/loss": 1.0}]

    def test_close_delivers_queued_items_before_ending_the_run(self, monkeypatch):
        fm = _FakeMlflow()
        gate, _ = _park_log_metrics(fm)
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        backend = MLflowBackend(_mlflow_cfg())
        for step in (1, 2, 3):
            backend.log({"train/loss": 1.0}, step=step)
        assert fm.log_steps == []
        threading.Timer(0.2, gate.set).start()
        backend.close()
        assert fm.steps_at_end == [1, 2, 3]
        assert fm.end_run_calls == 1
        backend._worker._thread.join(5)
        assert not backend._worker._thread.is_alive()

    def test_close_returns_within_its_deadlines_when_server_hangs(self, monkeypatch):
        fm = _FakeMlflow()
        release = threading.Event()
        fm.log_metrics = lambda metrics, step=None, run_id=None, synchronous=None: release.wait()
        end_run = fm.end_run

        def hung_end_run():
            release.wait()
            end_run()

        fm.end_run = hung_end_run
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        monkeypatch.setattr(backend_mod, "_DRAIN_DEADLINE_S", 0.3)
        monkeypatch.setattr(backend_mod, "_END_DEADLINE_S", 0.3)
        warnings_seen = _capture_warnings(monkeypatch)
        backend = MLflowBackend(_mlflow_cfg())
        try:
            for step in (1, 2, 3):
                backend.log({"train/loss": 1.0}, step=step)
            start = time.perf_counter()
            backend.close()
            assert time.perf_counter() - start < 5.0
            assert any("not delivered" in w for w in warnings_seen)
            ending = [w for w in warnings_seen if "end_run" in w]
            assert ending == [
                "MLflow end_run failed (no answer from the tracking server within 0.3s)"
            ]
            assert backend._run_started is False and fm.ended == []
        finally:
            release.set()
        backend._owner._thread.join(10)
        assert fm.ended == ["run-xyz"]

    @pytest.mark.parametrize(
        "hang_at", ["workspace_client", "set_experiment", "start_run", "last_step_lookup"]
    )
    def test_init_stalls_the_caller_once_within_its_deadline(self, monkeypatch, hang_at):
        fm = _FakeMlflow()
        release = threading.Event()
        hung: list = []

        def hang(result=None):
            hung.append(hang_at)
            release.wait()
            return result

        cfg = _mlflow_cfg()
        if hang_at == "workspace_client":
            user = types.SimpleNamespace(user_name="me")
            workspace = types.SimpleNamespace(
                current_user=types.SimpleNamespace(me=lambda: hang(user))
            )
            fake_sdk = types.ModuleType("databricks.sdk")
            fake_sdk.WorkspaceClient = lambda: workspace
            monkeypatch.setitem(sys.modules, "databricks", types.ModuleType("databricks"))
            monkeypatch.setitem(sys.modules, "databricks.sdk", fake_sdk)
            cfg = MetricsConfig(enable_mlflow=True, mlflow_log_system_metrics=False)
        elif hang_at == "set_experiment":
            fm.set_experiment = lambda name: hang()
        elif hang_at == "start_run":
            start_run = fm.start_run
            fm.start_run = lambda **kw: hang(start_run(**kw))
        else:
            cfg = _mlflow_cfg(mlflow_run_id="run-xyz")
            history = types.SimpleNamespace(get_metric_history=lambda run_id, key: hang([]))
            fm.MlflowClient = lambda: history
        saved_run_id = cfg.mlflow_run_id
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        monkeypatch.setattr(backend_mod, "_INIT_DEADLINE_S", 0.2)
        warnings_seen = _capture_warnings(monkeypatch)
        backend = MLflowBackend(cfg)
        try:
            start = time.perf_counter()
            backend.log({"train/loss": 1.0}, step=1)
            backend.log({"train/loss": 1.0}, step=2)
            assert time.perf_counter() - start < 5.0
            assert backend._active is False and backend._run_started is False
            assert warnings_seen == [
                "MLflow init failed: no answer from the tracking server within 0.2s"
            ]
        finally:
            release.set()
        backend._owner._thread.join(10)
        assert not backend._owner._thread.is_alive()
        assert hung == [hang_at]
        assert fm.ended == ["run-xyz"]
        assert fm.calls == [] and cfg.mlflow_run_id == saved_run_id

    @pytest.mark.parametrize("enabled", [True, False])
    def test_system_metrics_follow_the_config_and_stop_with_the_run(self, monkeypatch, enabled):
        fm = _FakeMlflow()
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        cfg = _mlflow_cfg(mlflow_log_system_metrics=enabled, mlflow_system_metrics_interval=2.5)
        backend = MLflowBackend(cfg)
        backend.log({"train/loss": 1.0}, step=1)
        assert fm.monitor_alive is enabled
        assert fm.sampling_intervals == ([2.5] if enabled else [])
        backend.close()
        assert fm.ended == ["run-xyz"] and fm.monitor_alive is False


class TestMLflowTelemetry:
    """MLflow's usage telemetry stays off, so it never draws from a restored Python RNG (#547)."""

    def test_a_resumed_run_leaves_pythons_rng_where_the_restore_put_it(
        self, real_mlflow, monkeypatch, tmp_path
    ):
        """A resume's first call MLflow records is a metric log, made after the RNG restore.

        With telemetry on, that call starts MLflow's config fetch, whose thread then draws from
        Python's global ``random``. Here the config is served from memory, nothing is sent, and
        MLflow keeps its installation id under ``tmp_path``. ``real_mlflow`` puts the global RNG
        back afterwards, the draws of the file store below included.
        """
        telemetry_client = pytest.importorskip("mlflow.telemetry.client")
        import mlflow.telemetry.utils as telemetry_utils

        class _Config:
            status_code = 200

            def json(self):
                return {
                    "mlflow_version": real_mlflow.__version__,
                    "rollout_percentage": 100,
                    "ingestion_url": "http://127.0.0.1:9",
                }

        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
        monkeypatch.delenv("DO_NOT_TRACK", raising=False)
        monkeypatch.setattr(telemetry_utils, "_IS_IN_CI_ENV_OR_TESTING", False)
        monkeypatch.setattr(
            telemetry_client,
            "requests",
            types.SimpleNamespace(get=lambda url, timeout=None: _Config()),
        )
        monkeypatch.setattr(
            telemetry_client.TelemetryClient,
            "_process_records",
            lambda self, records, request_timeout=1: None,
        )
        monkeypatch.setattr(telemetry_client, "_MLFLOW_TELEMETRY_CLIENT", None)
        uri = (tmp_path / "mlruns").as_uri()
        store = real_mlflow.MlflowClient(uri)
        run_id = store.create_run(store.create_experiment("rng")).info.run_id
        telemetry = telemetry_client.TelemetryClient()
        monkeypatch.setattr(telemetry_client, "_MLFLOW_TELEMETRY_CLIENT", telemetry)
        cfg = _mlflow_cfg(mlflow_tracking_uri=uri, mlflow_experiment="rng", mlflow_run_id=run_id)
        try:
            random.seed(0)
            restored = random.getstate()
            backend = MLflowBackend(cfg)
            backend.log({"train/loss": 1.0}, step=5)
            _flush(backend)
            backend.close()
            fetch = getattr(telemetry, "_config_thread", None)
            if fetch is not None:
                fetch.join(10)
            assert random.getstate() == restored
            history = store.get_metric_history(run_id, "train/loss")
            assert [(m.step, m.value) for m in history] == [(5, 1.0)]
        finally:
            telemetry._clean_up()


class TestWarmStartRun:
    """A checkpoint.load_path warm start (#511), or an exact resume of checkpoint.resume_path,
    logs to a run of its own, tagged with its source.

    Real MLflow over a local file store, through the real CheckpointManager and
    restore_checkpoint; the tag names are spelled out, so the tests fail on main by behavior.
    """

    @staticmethod
    def _stage1(mlflow, tmp_path):
        """A source run that logged steps 1..10, and its checkpoint at step 5."""
        from kempnerforge.checkpoint.manager import CheckpointManager
        from kempnerforge.config.checkpoint import CheckpointConfig

        uri = (tmp_path / "mlruns").as_uri()
        store = mlflow.MlflowClient(uri)
        source = store.create_run(store.create_experiment("ws"), run_name="stage1").info.run_id
        for s in range(1, 11):
            store.log_metric(source, "train/loss", float(s), step=s)
        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        stage1 = CheckpointManager(CheckpointConfig(dir=str(tmp_path / "stage1")), model, optimizer)
        stage1.save(step=5, extra={"mlflow_run_id": source})
        return uri, store, source

    @staticmethod
    def _stage2(tmp_path, uri, experiment, last_step, setting="load_path"):
        """Launch stage 2 with ``setting``, ``load_path`` or ``resume_path``, at stage 1's step 5
        (an auto-resume once stage 2 has saved), log ``train/loss`` up to ``last_step`` and
        save there.

        Returns the restored step, the run the backend logged to, and whether it was active.
        """
        from kempnerforge.checkpoint.manager import CheckpointManager
        from kempnerforge.training.data_pipeline import PhaseState
        from kempnerforge.training.entry import restore_checkpoint
        from kempnerforge.training.loop import checkpoint_extra

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        job = JobConfig()
        job.checkpoint.dir = str(tmp_path / "stage2")
        setattr(job.checkpoint, setting, str(tmp_path / "stage1" / "step_5"))
        job.metrics = _mlflow_cfg(
            mlflow_tracking_uri=uri, mlflow_experiment=experiment, mlflow_run_name="stage2"
        )
        manager = CheckpointManager(job.checkpoint, model, optimizer)
        step, _ = restore_checkpoint(job, model, None, manager)
        backend = MLflowBackend(job.metrics, job)
        for s in range(step + 1, last_step + 1):
            backend.log({"train/loss": 100.0 + s}, step=s)
        _flush(backend)
        active = backend._active
        manager.save(step=last_step, extra=checkpoint_extra(job, last_step, PhaseState()))
        backend.close()
        return step, job.metrics.mlflow_run_id, active

    @pytest.mark.parametrize("experiment", ["ws", "stage2"], ids=["same", "other-experiment"])
    def test_a_warm_start_logs_to_a_new_run_and_leaves_the_source_run_alone(
        self, real_mlflow, monkeypatch, tmp_path, experiment
    ):
        monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
        uri, store, source = self._stage1(real_mlflow, tmp_path)
        step, new, active = self._stage2(tmp_path, uri, experiment, last_step=7)
        assert (step, active) == (5, True)
        assert new and new != source
        history = {m.step: m.value for m in store.get_metric_history(new, "train/loss")}
        assert history == {6: 106.0, 7: 107.0}
        run = store.get_run(new)
        assert run.data.tags["kempnerforge.warm_start.source_run_id"] == source
        assert run.data.tags["kempnerforge.warm_start.checkpoint"] == str(
            (tmp_path / "stage1" / "step_5").resolve()
        )
        assert run.data.params["checkpoint.load_path"] == str(tmp_path / "stage1" / "step_5")
        assert store.get_run(source).info.run_name == "stage1"
        assert [m.value for m in store.get_metric_history(source, "train/loss")] == [
            float(s) for s in range(1, 11)
        ]

    def test_a_resume_path_start_logs_to_a_new_run_tagged_with_its_source(
        self, real_mlflow, monkeypatch, tmp_path
    ):
        """An exact resume of ``checkpoint.resume_path`` is a new run as well, tagged with the
        checkpoint and the run that saved it under ``kempnerforge.resumed_from``."""
        monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
        uri, store, source = self._stage1(real_mlflow, tmp_path)
        step, new, active = self._stage2(tmp_path, uri, "ws", last_step=7, setting="resume_path")
        assert (step, active) == (5, True)
        assert new and new != source
        history = {m.step: m.value for m in store.get_metric_history(new, "train/loss")}
        assert history == {6: 106.0, 7: 107.0}
        tags = store.get_run(new).data.tags
        assert tags["kempnerforge.resumed_from.source_run_id"] == source
        assert tags["kempnerforge.resumed_from.checkpoint"] == str(
            (tmp_path / "stage1" / "step_5").resolve()
        )
        assert not any(name.startswith("kempnerforge.warm_start.") for name in tags)

    def test_a_requeued_warm_start_continues_its_own_run(self, real_mlflow, monkeypatch, tmp_path):
        """Once stage 2 has saved, a requeue resumes stage 2's checkpoint and its new run."""
        monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
        uri, store, source = self._stage1(real_mlflow, tmp_path)
        _, first, _ = self._stage2(tmp_path, uri, "ws", last_step=7)
        step, second, _ = self._stage2(tmp_path, uri, "ws", last_step=9)
        assert step == 7 and second == first != source
        history = {m.step: m.value for m in store.get_metric_history(first, "train/loss")}
        assert history == {6: 106.0, 7: 107.0, 8: 108.0, 9: 109.0}


class TestRunOwner:
    def test_start_and_end_share_one_thread_that_is_not_the_caller(self):
        seen: list = []

        def start():
            seen.append(("start", threading.get_ident()))
            return "run"

        def end():
            seen.append(("end", threading.get_ident()))

        owner = worker_mod._RunOwner("T", start=start, end=end)
        assert owner.start(5) == "run"
        assert [what for what, _ in seen] == ["start"]
        owner.end(5)
        assert [what for what, _ in seen] == ["start", "end"]
        assert seen[0][1] == seen[1][1] != threading.get_ident()

    def test_a_failed_start_raises_on_the_caller_and_leaves_nothing_to_end(self):
        ended: list = []

        def start():
            raise RuntimeError("no server")

        owner = worker_mod._RunOwner("T", start=start, end=lambda: ended.append(1))
        with pytest.raises(RuntimeError, match="no server"):
            owner.start(5)
        owner.end(5)
        assert ended == []

    def test_a_late_start_is_ended_as_soon_as_it_returns(self):
        release, ended = threading.Event(), threading.Event()
        owner = worker_mod._RunOwner("T", start=release.wait, end=ended.set)
        with pytest.raises(TimeoutError, match="within 0.1s"):
            owner.start(0.1)
        assert not ended.is_set()
        release.set()
        assert ended.wait(10)

    def test_a_late_or_failed_end_raises_on_the_caller(self):
        release = threading.Event()
        late = worker_mod._RunOwner("T", start=lambda: None, end=release.wait)
        late.start(5)
        try:
            with pytest.raises(TimeoutError, match="within 0.1s"):
                late.end(0.1)
        finally:
            release.set()

        def boom():
            raise RuntimeError("end failed")

        failing = worker_mod._RunOwner("T", start=lambda: None, end=boom)
        failing.start(5)
        with pytest.raises(RuntimeError, match="end failed"):
            failing.end(5)


class TestBestEffortWorker:
    @staticmethod
    def _worker(**kw):
        worker = worker_mod._BestEffortWorker(
            "T",
            max_queue=kw.get("max_queue", 8),
            max_threads=kw.get("max_threads", 4),
            call_deadline=kw.get("call_deadline", 5.0),
            drain_deadline=kw.get("drain_deadline", 5.0),
        )
        worker.start()
        return worker

    def test_live_call_threads_are_capped(self, monkeypatch):
        warnings_seen = _capture_warnings(monkeypatch)
        worker = self._worker(max_threads=2, call_deadline=0.05)
        release = threading.Event()
        try:
            for n in range(5):
                worker.submit(f"call {n}", release.wait)
            assert worker.flush(10)
            assert len(worker._calls) == 2 and all(t.is_alive() for t in worker._calls)
            dropped = [w for w in warnings_seen if "dropping" in w]
            assert dropped == ["T: 2 abandoned tracking calls have not returned; dropping call 2"]
        finally:
            release.set()
        for thread in worker._calls:
            thread.join(10)
        ran: list = []
        worker.submit("after", lambda: ran.append(1))
        assert worker.flush(10)
        assert ran == [1]
        worker.close()

    def test_per_call_deadline_overrides_the_default(self, monkeypatch):
        warnings_seen = _capture_warnings(monkeypatch)
        worker = self._worker(call_deadline=0.2)
        release = threading.Event()
        done: list = []

        def slow_upload():
            time.sleep(0.6)
            done.append("upload")

        try:
            worker.submit("stuck", release.wait)
            worker.submit("upload", slow_upload, deadline=backend_mod._UPLOAD_DEADLINE_S)
            assert worker.flush(10)
            assert done == ["upload"]
            assert len(warnings_seen) == 1 and "stuck" in warnings_seen[0]
        finally:
            release.set()
            worker.close()

    def test_submit_after_close_is_refused(self):
        worker = self._worker()
        assert worker.close() is True
        ran: list = []
        assert worker.submit("late", lambda: ran.append(1)) is False
        assert ran == []

    def test_worker_survives_an_unexpected_error(self, monkeypatch):
        warnings_seen = _capture_warnings(monkeypatch)
        worker = self._worker()
        run = worker._run
        attempts = {"n": 0}

        def flaky_run(what, fn, deadline):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("cannot start new thread")
            run(what, fn, deadline)

        monkeypatch.setattr(worker, "_run", flaky_run)
        ran: list = []
        worker.submit("first", lambda: ran.append("first"))
        worker.submit("second", lambda: ran.append("second"))
        assert worker.flush(10)
        assert ran == ["second"]
        assert len(warnings_seen) == 1 and "cannot start new thread" in warnings_seen[0]
        worker.close()


class TestRateLimitedWarning:
    def test_warns_first_then_once_per_interval_with_the_held_back_count(self, monkeypatch):
        seen = _capture_warnings(monkeypatch)
        now = [100.0]
        warn = worker_mod._RateLimitedWarning(60.0, clock=lambda: now[0])
        warn("first")
        now[0] = 159.0
        warn("held 1")
        warn("held 2")
        assert seen == ["first"]
        now[0] = 160.0
        warn("again")
        assert len(seen) == 2
        assert seen[1].startswith("again") and "2" in seen[1]


class _FakeWandbRun:
    """Stand-in wandb run; ``url`` counts its reads, since asking an offline run warns."""

    def __init__(self, *, entity="team", offline=False, disabled=False):
        self.id = "run-1"
        self.project = "proj"
        self.entity = entity
        self.offline = offline
        self.disabled = disabled
        self.url_reads = 0

    @property
    def url(self):
        self.url_reads += 1
        return None if self.offline else "https://tracking.example/team/proj/runs/run-1"


class TestTrackingEntries:
    def test_mlflow_entry_is_exactly_the_four_reader_fields(self, monkeypatch):
        backend, _ = _init_backend(monkeypatch, _mlflow_cfg())
        entry = backend.tracking_entry()
        assert entry == {
            "backend": "mlflow",
            "run_id": "run-xyz",
            "experiment": "exp",
            "tracking_uri": "http://localhost:5000",
        }
        assert all(isinstance(value, str) and value for value in entry.values())

    @pytest.mark.parametrize(
        ("uri", "shown"),
        [
            ("http://user:token@localhost:5000/api", "http://localhost:5000/api"),
            ("https://u:p@ss@host/x", "https://host/x"),
            ("https://host?email=a@b", "https://host?email=a@b"),
            ("http://u:t@host?x=a@b", "http://host?x=a@b"),
        ],
    )
    def test_mlflow_entry_strips_credentials_from_the_uri(self, monkeypatch, uri, shown):
        backend, _ = _init_backend(monkeypatch, _mlflow_cfg(mlflow_tracking_uri=uri))
        assert backend.tracking_entry()["tracking_uri"] == shown

    @pytest.mark.parametrize(
        ("cfg_kwargs", "env", "uri", "experiment"),
        [
            (
                {"mlflow_tracking_uri": "http://localhost:5000", "mlflow_experiment": "exp"},
                {},
                "http://localhost:5000",
                "exp",
            ),
            (
                {},
                {"MLFLOW_TRACKING_URI": "http://localhost:5001", "MLFLOW_EXPERIMENT": "env-exp"},
                "http://localhost:5001",
                "env-exp",
            ),
            ({"mlflow_experiment": "/Users/me/p"}, {}, "databricks", "/Users/me/p"),
        ],
        ids=["config", "environment", "default-uri"],
    )
    def test_mlflow_entry_reports_what_the_backend_resolved(
        self, monkeypatch, cfg_kwargs, env, uri, experiment
    ):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        fm = _FakeMlflow()
        experiments: list = []
        fm.set_experiment = experiments.append
        cfg = MetricsConfig(enable_mlflow=True, mlflow_log_system_metrics=False, **cfg_kwargs)
        backend, _ = _init_backend(monkeypatch, cfg, fm)
        entry = backend.tracking_entry()
        assert entry is not None
        assert entry["tracking_uri"] == fm.tracking_uris[-1] == uri
        assert entry["experiment"] == experiments[-1] == experiment

    def test_mlflow_entry_follows_the_run_that_was_actually_started(self, monkeypatch):
        fm = _FakeMlflow()

        def start_run(run_id=None, run_name=None, log_system_metrics=False):
            if run_id is not None:
                raise RuntimeError("RESOURCE_DOES_NOT_EXIST")
            return types.SimpleNamespace(
                info=types.SimpleNamespace(run_id="fresh-run", run_name="fresh")
            )

        fm.start_run = start_run
        cfg = _mlflow_cfg(mlflow_run_id="stale-run")
        backend, _ = _init_backend(monkeypatch, cfg, fm)
        entry = backend.tracking_entry()
        assert entry is not None
        assert entry["run_id"] == "fresh-run" == cfg.mlflow_run_id

    def test_mlflow_has_no_entry_without_a_live_run(self, monkeypatch):
        backend = MLflowBackend(_mlflow_cfg())
        assert backend.tracking_entry() is None
        monkeypatch.setitem(sys.modules, "mlflow", None)
        backend.log({"train/loss": 1.0}, step=1)
        assert backend._active is False
        assert backend.tracking_entry() is None

        live, _ = _init_backend(monkeypatch, _mlflow_cfg(), _FakeMlflow())
        assert live.tracking_entry() is not None
        live.close()
        assert live.tracking_entry() is None

    @pytest.mark.parametrize("uri", ["", "   "], ids=["empty", "blank"])
    def test_mlflow_never_reports_a_partial_entry(self, monkeypatch, uri):
        backend, _ = _init_backend(monkeypatch, _mlflow_cfg(mlflow_tracking_uri=uri))
        assert backend._active is True
        assert backend.tracking_entry() is None

    def test_every_active_backend_of_a_run_is_listed(self, monkeypatch, tmp_path):
        pytest.importorskip("tensorboard")
        monkeypatch.setitem(sys.modules, "mlflow", _FakeMlflow())
        import wandb

        monkeypatch.setattr(wandb, "init", lambda **kwargs: _FakeWandbRun())
        monkeypatch.setattr(wandb, "log", lambda *args, **kwargs: None)
        monkeypatch.setattr(wandb, "finish", lambda *args, **kwargs: None)
        config = JobConfig(
            model=ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=256),
            metrics=_mlflow_cfg(
                enable_wandb=True,
                wandb_project="proj",
                enable_tensorboard=True,
                tensorboard_dir=str(tmp_path / "tb"),
            ),
        )
        tracker = MetricsTracker(config, num_gpus=1)
        tracker.init_backends(config)
        try:
            assert tracker.tracking_entries() == []

            tracker.log_eval({"eval/loss": 1.0}, step=1)
            entries = tracker.tracking_entries()
            assert [entry["backend"] for entry in entries] == ["wandb", "tensorboard", "mlflow"]
            assert entries[-1] == {
                "backend": "mlflow",
                "run_id": "run-xyz",
                "experiment": "exp",
                "tracking_uri": "http://localhost:5000",
            }
        finally:
            tracker.close()
        assert tracker.tracking_entries() == []

    def test_a_backend_without_a_live_run_is_left_out_of_a_multi_backend_run(
        self, monkeypatch, tmp_path
    ):
        pytest.importorskip("tensorboard")
        monkeypatch.setitem(sys.modules, "mlflow", None)
        config = JobConfig(
            model=ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=256),
            metrics=_mlflow_cfg(enable_tensorboard=True, tensorboard_dir=str(tmp_path / "tb")),
        )
        tracker = MetricsTracker(config, num_gpus=1)
        tracker.init_backends(config)
        try:
            tracker.log_eval({"eval/loss": 1.0}, step=1)
            assert [entry["backend"] for entry in tracker.tracking_entries()] == ["tensorboard"]
        finally:
            tracker.close()


class _FakeRegistry(_FakeMlflow):
    """_FakeMlflow whose clients also reach the logged models of a FakeModelStore."""

    MODEL_CALLS = (
        "get_run",
        "search_logged_models",
        "create_logged_model",
        "get_logged_model",
        "log_model_artifacts",
        "finalize_logged_model",
    )

    def __init__(self, store, run_name="run-a"):
        super().__init__()
        self._run.info.run_name = run_name
        self.store = store

    def MlflowClient(self, *a, tracking_uri=None, **k):
        client = super().MlflowClient()
        models = self.store.client(tracking_uri)
        for call in self.MODEL_CALLS:
            setattr(client, call, getattr(models, call))
        return client


def _registering_backend(monkeypatch, store, run_name="run-a", **cfg):
    """A live MLflowBackend that registers checkpoints, over ``store``: (backend, fake mlflow)."""
    config = _mlflow_cfg(mlflow_register_checkpoints=True, **cfg)
    return _init_backend(monkeypatch, config, _FakeRegistry(store, run_name))


def _kept_checkpoint(root, step):
    """A checkpoint directory the manager still keeps: its metadata.json is there."""
    directory = root / f"step_{step}"
    directory.mkdir(parents=True)
    (directory / "metadata.json").write_text(json.dumps({"step": step}))
    return directory


class TestCheckpointRegistration:
    def test_a_save_names_the_model_and_gets_its_id_once_registered(
        self, monkeypatch, tmp_path, model_store
    ):
        backend, _ = _registering_backend(monkeypatch, model_store)
        assert backend.checkpoint_fields(5) == {"model_name": "run-a-step_5"}
        recorded: list = []
        backend.register_checkpoint(5, _kept_checkpoint(tmp_path, 5), recorded.append)
        _flush(backend)
        assert recorded == [{"model_id": "m-1"}]
        assert backend.checkpoint_fields(5) == {"model_name": "run-a-step_5", "model_id": "m-1"}
        assert backend.checkpoint_fields(6) == {"model_name": "run-a-step_6"}

    def test_the_model_is_made_on_the_worker_and_its_id_recorded_later(
        self, monkeypatch, tmp_path, model_store
    ):
        backend, _ = _registering_backend(monkeypatch, model_store)
        directory = _kept_checkpoint(tmp_path, 5)
        recorded: list = []
        model_store.hold("get_run")
        try:
            start = time.perf_counter()
            backend.register_checkpoint(5, directory, recorded.append)
            assert time.perf_counter() - start < 5.0
            assert model_store.entered.wait(10)
            assert recorded == []
        finally:
            model_store.release.set()
        _flush(backend)
        assert recorded == [{"model_id": "m-1"}]
        (model,) = model_store.models
        assert (model.name, model.source_run_id, model.model_type, model.status) == (
            "run-a-step_5",
            "run-xyz",
            "checkpoint",
            "READY",
        )
        assert model.params == {"step": "5", "checkpoint_dir": str(directory)}
        assert threading.get_ident() not in {thread for _, _, thread in model_store.calls}
        assert {uri for _, uri, _ in model_store.calls} == {"http://localhost:5000"}

    def test_the_checkpoint_directory_is_recorded_as_an_absolute_path(
        self, monkeypatch, tmp_path, model_store
    ):
        backend, _ = _registering_backend(monkeypatch, model_store)
        _kept_checkpoint(tmp_path / "ckpts", 3)
        monkeypatch.chdir(tmp_path)
        backend.register_checkpoint(3, Path("ckpts") / "step_3", lambda fields: None)
        _flush(backend)
        assert model_store.models[0].params["checkpoint_dir"] == str(tmp_path / "ckpts" / "step_3")

    @pytest.mark.parametrize(
        ("run_name", "model_name"),
        [
            ("7b-debug", "7b-debug-step_5"),
            ("a.b/c:d%e\"f'g", "a_b_c_d_e_f_g-step_5"),
            (None, "run-xyz-step_5"),
            ("", "run-xyz-step_5"),
        ],
        ids=["plain", "rejected-characters", "no-name", "empty-name"],
    )
    def test_the_model_is_named_after_the_run_and_the_step(
        self, monkeypatch, tmp_path, model_store, run_name, model_name
    ):
        backend, _ = _registering_backend(monkeypatch, model_store, run_name=run_name)
        assert backend.checkpoint_fields(5) == {"model_name": model_name}
        backend.register_checkpoint(5, _kept_checkpoint(tmp_path, 5), lambda fields: None)
        _flush(backend)
        assert [m.name for m in model_store.models] == [model_name]

    def test_a_registered_step_is_recorded_at_once_without_the_server_or_the_worker(
        self, monkeypatch, tmp_path, model_store
    ):
        backend, _ = _registering_backend(monkeypatch, model_store)
        directory = _kept_checkpoint(tmp_path, 5)
        backend.register_checkpoint(5, directory, lambda fields: None)
        _flush(backend)
        server_calls = len(model_store.calls)
        submitted: list = []
        monkeypatch.setattr(backend._worker, "submit", lambda *a, **k: submitted.append(a))
        recorded: list = []
        backend.register_checkpoint(5, directory, recorded.append)
        assert recorded == [{"model_id": "m-1"}]
        assert len(model_store.calls) == server_calls and submitted == []

    def test_a_step_committed_again_while_registering_gets_the_same_id(
        self, monkeypatch, tmp_path, model_store
    ):
        backend, _ = _registering_backend(monkeypatch, model_store)
        directory = _kept_checkpoint(tmp_path, 5)
        first: list = []
        again: list = []
        model_store.hold("get_run")
        try:
            backend.register_checkpoint(5, directory, first.append)
            assert model_store.entered.wait(10)
            backend.register_checkpoint(5, directory, again.append)
        finally:
            model_store.release.set()
        _flush(backend)
        assert first == again == [{"model_id": "m-1"}]
        assert len(model_store.named("get_run")) == 1 and len(model_store.models) == 1

    def test_a_registration_still_running_past_its_deadline_is_not_repeated(
        self, monkeypatch, tmp_path, model_store
    ):
        monkeypatch.setattr(backend_mod, "_REGISTER_DEADLINE_S", 0.2)
        backend, _ = _registering_backend(monkeypatch, model_store)
        directory = _kept_checkpoint(tmp_path, 5)
        first: list = []
        again: list = []
        model_store.hold("get_run")
        try:
            backend.register_checkpoint(5, directory, first.append)
            assert model_store.entered.wait(10)
            _flush(backend)
            backend.register_checkpoint(5, directory, again.append)
            _flush(backend)
            assert again == [] and len(model_store.named("get_run")) == 1
        finally:
            model_store.release.set()
        for thread in backend._worker._calls:
            thread.join(10)
        assert first == [{"model_id": "m-1"}] and len(model_store.models) == 1
        assert backend._registering == set()

    def test_a_registration_the_worker_drops_leaves_no_mark_so_a_later_commit_retries(
        self, monkeypatch, tmp_path, model_store
    ):
        backend, _ = _registering_backend(monkeypatch, model_store)
        directory = _kept_checkpoint(tmp_path, 5)
        recorded: list = []
        backend._worker._max_threads = 0
        backend.register_checkpoint(5, directory, recorded.append)
        _flush(backend)
        assert recorded == [] and model_store.calls == [] and backend._registering == set()
        backend._worker._max_threads = backend_mod._MAX_CALL_THREADS
        backend.register_checkpoint(5, directory, recorded.append)
        _flush(backend)
        assert recorded == [{"model_id": "m-1"}]

    def test_a_resumed_run_reuses_the_model_of_a_step_it_registered_before(
        self, monkeypatch, tmp_path, model_store
    ):
        earlier = model_store.add("run-a-step_5")
        backend, _ = _registering_backend(monkeypatch, model_store, mlflow_run_id="run-xyz")
        assert model_store.calls == []
        recorded: list = []
        backend.register_checkpoint(5, _kept_checkpoint(tmp_path, 5), recorded.append)
        _flush(backend)
        assert recorded == [{"model_id": earlier.model_id}]
        assert model_store.named("create_logged_model") == []

    def test_a_checkpoint_removed_before_its_turn_makes_no_model(
        self, monkeypatch, tmp_path, model_store
    ):
        backend, fm = _registering_backend(monkeypatch, model_store)
        warnings_seen = _capture_warnings(monkeypatch)
        directory = _kept_checkpoint(tmp_path, 5)
        recorded: list = []
        gate, entered = _park_log_metrics(fm)
        try:
            backend.log({"train/loss": 0.5}, step=2)
            assert entered.wait(10)
            backend.register_checkpoint(5, directory, recorded.append)
            shutil.rmtree(directory)
        finally:
            gate.set()
        _flush(backend)
        assert model_store.calls == [] and recorded == [] and warnings_seen == []
        assert backend._registering == set()

    def test_a_kept_checkpoint_is_told_by_the_managers_own_sidecar_file(self):
        from kempnerforge.checkpoint import manager

        assert backend_mod._SIDECAR_FILE == manager._METADATA_FILE

    def test_a_failure_warns_once_and_a_later_commit_of_the_step_retries(
        self, monkeypatch, tmp_path, model_store
    ):
        backend, fm = _registering_backend(monkeypatch, model_store)
        refusal = RuntimeError("POST http://user:token@mlflow.example:5000/api failed")
        model_store.fail("create_logged_model", refusal)
        warnings_seen = _capture_warnings(monkeypatch)
        recorded: list = []
        for step in (5, 6):
            backend.register_checkpoint(step, _kept_checkpoint(tmp_path, step), recorded.append)
            _flush(backend)
        assert recorded == [] and backend._registering == set()
        assert len(warnings_seen) == 1
        assert "step 5" in warnings_seen[0] and "no model_id" in warnings_seen[0]
        assert "POST http://mlflow.example:5000/api failed" in warnings_seen[0]
        assert "token" not in warnings_seen[0]
        assert backend.checkpoint_fields(5) == {"model_name": "run-a-step_5"}
        backend.log({"train/loss": 0.5}, step=2)
        _flush(backend)
        assert fm.log_steps == [1, 2]
        model_store.recover()
        backend.register_checkpoint(5, tmp_path / "step_5", recorded.append)
        _flush(backend)
        assert recorded == [{"model_id": "m-1"}]

    def test_a_registration_the_worker_refuses_warns_and_is_retried_later(
        self, monkeypatch, tmp_path, model_store
    ):
        backend, _ = _registering_backend(monkeypatch, model_store)
        warnings_seen = _capture_warnings(monkeypatch)
        directory = _kept_checkpoint(tmp_path, 5)
        recorded: list = []
        submit = backend._worker.submit
        monkeypatch.setattr(backend._worker, "submit", lambda *a, **k: False)
        backend.register_checkpoint(5, directory, recorded.append)
        assert len(warnings_seen) == 1 and "step 5 was not queued" in warnings_seen[0]
        assert "no model_id" in warnings_seen[0] and backend._registering == set()
        monkeypatch.setattr(backend._worker, "submit", submit)
        backend.register_checkpoint(5, directory, recorded.append)
        _flush(backend)
        assert recorded == [{"model_id": "m-1"}]

    def test_nothing_is_registered_unless_the_gate_is_on(self, monkeypatch, tmp_path, model_store):
        backend, _ = _init_backend(monkeypatch, _mlflow_cfg(), _FakeRegistry(model_store))
        assert backend._config.mlflow_register_checkpoints is False
        recorded: list = []
        assert backend.checkpoint_fields(5) is None
        backend.register_checkpoint(5, _kept_checkpoint(tmp_path, 5), recorded.append)
        _flush(backend)
        assert recorded == [] and model_store.calls == [] and backend._registering == set()

    def test_a_run_that_is_not_live_registers_nothing(self, monkeypatch, tmp_path, model_store):
        monkeypatch.setitem(sys.modules, "mlflow", _FakeRegistry(model_store))
        backend = MLflowBackend(_mlflow_cfg(mlflow_register_checkpoints=True))
        directory = _kept_checkpoint(tmp_path, 5)
        recorded: list = []
        assert backend.checkpoint_fields(5) is None
        backend.register_checkpoint(5, directory, recorded.append)
        backend.log({"train/loss": 1.0}, step=1)
        backend.close()
        assert backend.checkpoint_fields(5) is None
        backend.register_checkpoint(5, directory, recorded.append)
        monkeypatch.setitem(sys.modules, "mlflow", None)
        failed = MLflowBackend(_mlflow_cfg(mlflow_register_checkpoints=True))
        failed.log({"train/loss": 1.0}, step=1)
        assert failed.checkpoint_fields(5) is None
        failed.register_checkpoint(5, directory, recorded.append)
        assert recorded == [] and model_store.calls == []

    def test_registration_leaves_the_runs_entry_and_metrics_alone(
        self, monkeypatch, tmp_path, model_store
    ):
        backend, fm = _registering_backend(monkeypatch, model_store)
        before = backend.tracking_entry()
        backend.register_checkpoint(5, _kept_checkpoint(tmp_path, 5), lambda fields: None)
        backend.log({"train/loss": 0.5}, step=5)
        _flush(backend)
        assert backend.tracking_entry() == before
        assert before is not None
        assert set(before) == {"backend", "run_id", "experiment", "tracking_uri"}
        assert fm.log_steps == [1, 5]


class TestTrackerRegistration:
    def _tracker(self) -> MetricsTracker:
        model = ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=256)
        return MetricsTracker(JobConfig(model=model, metrics=MetricsConfig()), num_gpus=1)

    def test_mlflow_is_keyed_as_mlflow(self, monkeypatch, tmp_path, model_store):
        tracker = self._tracker()
        monkeypatch.setitem(sys.modules, "mlflow", _FakeRegistry(model_store))
        backend = MLflowBackend(_mlflow_cfg(mlflow_register_checkpoints=True))
        tracker._backends = [backend]
        recorded: list = []

        def record(name, fields):
            recorded.append((name, fields))

        directory = _kept_checkpoint(tmp_path, 1)
        assert tracker.checkpoint_fields(1) == {}
        tracker.register_checkpoint(1, directory, record)
        tracker.log_eval({"eval/loss": 1.0}, step=1)
        assert tracker.checkpoint_fields(1) == {"mlflow": {"model_name": "run-a-step_1"}}
        tracker.register_checkpoint(1, directory, record)
        _flush(backend)
        assert recorded == [("mlflow", {"model_id": "m-1"})]
        tracker.close()


class TestRegistrationThroughTheManager:
    """A real manager and tracker: what a registration leaves in each checkpoint's sidecar."""

    RUN = {
        "backend": "mlflow",
        "run_id": "run-xyz",
        "experiment": "exp",
        "tracking_uri": "http://localhost:5000",
    }

    @classmethod
    def _named(cls, step, **fields):
        return [{**cls.RUN, "model_name": f"run-a-step_{step}", **fields}]

    @staticmethod
    def _wired(monkeypatch, tmp_path, store, registering=True, async_mode=None):
        """A manager saving under ``tmp_path``, a tracker with a live run: (mgr, tracker, fake)."""
        from kempnerforge.checkpoint.manager import CheckpointManager
        from kempnerforge.config.schema import AsyncCheckpointMode, CheckpointConfig

        fm = _FakeRegistry(store)
        monkeypatch.setitem(sys.modules, "mlflow", fm)
        config = JobConfig(
            model=ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=256),
            metrics=_mlflow_cfg(mlflow_register_checkpoints=registering),
        )
        tracker = MetricsTracker(config, num_gpus=1)
        tracker.init_backends(config)
        tracker.log_eval({"eval/loss": 1.0}, step=1)
        model = torch.nn.Linear(4, 4)
        mode = async_mode or AsyncCheckpointMode.disabled
        mgr = CheckpointManager(
            CheckpointConfig(dir=str(tmp_path), async_mode=mode),
            model,
            torch.optim.SGD(model.parameters(), lr=0.1),
        )
        monkeypatch.setattr(mgr._async_ckpt, "save", MagicMock())
        monkeypatch.setattr(mgr._async_ckpt, "wait", MagicMock())
        mgr.set_tracking_source(tracker.tracking_entries)
        mgr.set_checkpoint_registrar(tracker)
        return mgr, tracker, fm

    @staticmethod
    def _tracking(tmp_path, step):
        return json.loads((tmp_path / f"step_{step}" / "metadata.json").read_text())["tracking"]

    def test_a_committed_checkpoint_gets_its_model_id_added_to_its_sidecar(
        self, monkeypatch, tmp_path, model_store
    ):
        mgr, tracker, _ = self._wired(monkeypatch, tmp_path, model_store)
        mgr.save(step=5)
        mgr.save(step=6)
        tracker.close()
        assert self._tracking(tmp_path, 5) == self._named(5, model_id="m-1")
        assert self._tracking(tmp_path, 6) == self._named(6, model_id="m-2")

    def test_with_registration_off_the_sidecar_names_only_the_run(
        self, monkeypatch, tmp_path, model_store
    ):
        mgr, tracker, _ = self._wired(monkeypatch, tmp_path, model_store, registering=False)
        mgr.save(step=5)
        tracker.close()
        assert self._tracking(tmp_path, 5) == [self.RUN]
        assert list(self._tracking(tmp_path, 5)[0]) == [
            "backend",
            "run_id",
            "experiment",
            "tracking_uri",
        ]
        assert model_store.calls == []

    def test_a_stalled_server_never_holds_up_the_save_or_its_commit(
        self, monkeypatch, tmp_path, model_store
    ):
        mgr, tracker, _ = self._wired(monkeypatch, tmp_path, model_store)
        model_store.hold("get_run")
        try:
            start = time.perf_counter()
            mgr.save(step=5)
            assert time.perf_counter() - start < 5.0
            assert model_store.entered.wait(10)
            assert (tmp_path / "latest").resolve() == (tmp_path / "step_5").resolve()
            assert self._tracking(tmp_path, 5) == self._named(5)
        finally:
            model_store.release.set()
        _flush(tracker._backends[0])
        assert self._tracking(tmp_path, 5) == self._named(5, model_id="m-1")
        tracker.close()

    @pytest.mark.parametrize("second_save", ["after-registration", "during-registration"])
    def test_a_step_saved_twice_keeps_its_model_id(
        self, monkeypatch, tmp_path, model_store, second_save
    ):
        mgr, tracker, _ = self._wired(monkeypatch, tmp_path, model_store)
        if second_save == "during-registration":
            model_store.hold("get_run")
        try:
            mgr.save(step=5)
            if second_save == "after-registration":
                _flush(tracker._backends[0])
            else:
                assert model_store.entered.wait(10)
            mgr.save(step=5)
        finally:
            model_store.release.set()
        tracker.close()
        assert self._tracking(tmp_path, 5) == self._named(5, model_id="m-1")
        assert len(model_store.named("get_run")) == 1 and len(model_store.models) == 1

    def test_the_final_checkpoint_is_registered_at_shutdown(
        self, monkeypatch, tmp_path, model_store
    ):
        from kempnerforge.config.schema import AsyncCheckpointMode

        mgr, tracker, fm = self._wired(
            monkeypatch, tmp_path, model_store, async_mode=AsyncCheckpointMode.async_
        )
        backend = tracker._backends[0]
        mgr.save(step=5)
        assert model_store.calls == []
        mgr.save(step=10)
        _flush(backend)
        assert self._tracking(tmp_path, 5) == self._named(5, model_id="m-1")
        gate, entered = _park_log_metrics(fm)
        tracker.log_eval({"eval/loss": 0.5}, step=10)
        assert entered.wait(10)
        mgr.wait()
        assert [what for what, _, _ in backend._worker._items] == ["register run-a-step_10"]
        assert self._tracking(tmp_path, 10) == self._named(10)
        close = backend._worker.close

        def open_the_gate_then_close():
            gate.set()
            return close()

        monkeypatch.setattr(backend._worker, "close", open_the_gate_then_close)
        tracker.close()
        assert self._tracking(tmp_path, 10) == self._named(10, model_id="m-2")


class TestFlattenConfigParams:
    def test_flatten_produces_dotted_scalar_string_keys(self):
        config = JobConfig(
            model=ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=256),
            metrics=MetricsConfig(log_interval=7),
        )
        params = _flatten_config_params(config)
        assert params["model.dim"] == "128"
        assert params["metrics.log_interval"] == "7"
        assert all(isinstance(v, str) for v in params.values())
        assert not any(k.startswith("vlm") for k in params)

    def test_run_metadata_fields_are_not_flattened_into_params(self):
        """Tag keys are user-typed; an MLflow-illegal one must not poison a param batch."""
        config = JobConfig(
            model=ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=256),
            metrics=MetricsConfig(
                mlflow_tags={"bad@key": "v"}, mlflow_description="run description"
            ),
        )
        params = _flatten_config_params(config)
        assert not any(k.startswith("metrics.mlflow_tags") for k in params)
        assert "metrics.mlflow_description" not in params
        assert "metrics.log_interval" in params

    def test_flatten_truncates_long_values(self):
        config = JobConfig(model=ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=256))
        params = _flatten_config_params(config, max_len=4)
        assert all(len(v) <= 4 for v in params.values())

    def test_flatten_recurses_into_lists(self):
        """list-of-dataclass config (data.datasets) expands into indexed dotted keys,
        not one truncated str(). (Finding #5)"""
        config = JobConfig(
            model=ModelConfig(dim=128, n_layers=2, n_heads=2, vocab_size=256),
            data=DataConfig(
                datasets=[
                    DatasetSource(path="/d/a", name="ds_a", weight=0.7),
                    DatasetSource(path="/d/b", name="ds_b", weight=0.3),
                ]
            ),
        )
        params = _flatten_config_params(config)
        assert params["data.datasets.0.name"] == "ds_a"
        assert params["data.datasets.1.name"] == "ds_b"
        assert params["data.datasets.0.path"] == "/d/a"
        assert "data.datasets" not in params


class TestMetricsConfigMLflow:
    def test_databricks_requires_absolute_experiment_path(self):
        with pytest.raises(ValueError, match="absolute workspace path"):
            MetricsConfig(enable_mlflow=True, mlflow_experiment="bare-name")

    def test_absolute_experiment_path_ok(self):
        cfg = MetricsConfig(enable_mlflow=True, mlflow_experiment="/Users/me/proj")
        assert cfg.mlflow_experiment == "/Users/me/proj"

    def test_bare_name_ok_for_local_uri(self):
        cfg = MetricsConfig(
            enable_mlflow=True,
            mlflow_tracking_uri="sqlite:///mlflow.db",
            mlflow_experiment="bare-name",
        )
        assert cfg.mlflow_experiment == "bare-name"

    def test_tracking_uri_is_unset_by_default(self):
        assert MetricsConfig().mlflow_tracking_uri is None

    @pytest.mark.parametrize(
        ("field", "env", "uri"),
        [
            (None, None, "databricks"),
            (None, "", "databricks"),
            (None, "http://localhost:5000", "http://localhost:5000"),
            ("databricks://profile-a", "http://localhost:5000", "databricks://profile-a"),
            ("sqlite:///mlflow.db", None, "sqlite:///mlflow.db"),
        ],
    )
    def test_tracking_uri_resolves_field_then_env_then_databricks(
        self, monkeypatch, field, env, uri
    ):
        if env is not None:
            monkeypatch.setenv("MLFLOW_TRACKING_URI", env)
        assert MetricsConfig(mlflow_tracking_uri=field).resolve_mlflow_tracking_uri() == uri

    def test_experiment_rule_follows_the_resolved_uri(self, monkeypatch):
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "databricks://profile-a")
        with pytest.raises(ValueError, match="absolute workspace path"):
            MetricsConfig(enable_mlflow=True, mlflow_experiment="bare-name")
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        cfg = MetricsConfig(enable_mlflow=True, mlflow_experiment="bare-name")
        assert cfg.mlflow_experiment == "bare-name"

    def test_toml_and_cli_set_the_uri_explicitly(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        toml = tmp_path / "job.toml"
        toml.write_text('[metrics]\nmlflow_tracking_uri = "sqlite:///mlflow.db"\n')
        assert load_config(None, cli_args=[]).metrics.mlflow_tracking_uri is None
        from_toml = load_config(str(toml), cli_args=[]).metrics
        assert from_toml.resolve_mlflow_tracking_uri() == "sqlite:///mlflow.db"
        args = ["--metrics.mlflow_tracking_uri=databricks://profile-a"]
        from_cli = load_config(str(toml), cli_args=args).metrics
        assert from_cli.resolve_mlflow_tracking_uri() == "databricks://profile-a"

    def test_run_metadata_is_unset_by_default(self):
        cfg, other = MetricsConfig(), MetricsConfig()
        assert cfg.mlflow_description is None and cfg.mlflow_tags == {}
        assert cfg.mlflow_tags is not other.mlflow_tags

    def test_toml_and_cli_set_the_run_metadata(self, tmp_path):
        toml = tmp_path / "job.toml"
        toml.write_text(
            '[metrics]\nmlflow_description = "ablation"\n'
            '[metrics.mlflow_tags]\nteam = "vlm"\nstage = "2"\n'
        )
        from_toml = load_config(str(toml), cli_args=[]).metrics
        assert from_toml.mlflow_description == "ablation"
        assert from_toml.mlflow_tags == {"team": "vlm", "stage": "2"}
        args = ["--metrics.mlflow_description=from cli", "--metrics.mlflow_tags.team=cli"]
        from_cli = load_config(str(toml), cli_args=args).metrics
        assert from_cli.mlflow_description == "from cli"
        assert from_cli.mlflow_tags["team"] == "cli"

    @pytest.mark.parametrize("bad", ["", "   ", 5, ["a"]])
    def test_description_must_be_a_non_empty_string(self, bad):
        with pytest.raises(ValueError, match="mlflow_description must be a non-empty string"):
            MetricsConfig(mlflow_description=bad)

    @pytest.mark.parametrize(
        ("tags", "message"),
        [
            (["team=vlm"], "mlflow_tags must be a table"),
            ({"": "x"}, "mlflow_tags keys must be non-empty strings; got ''"),
            ({" ": "x"}, "mlflow_tags keys must be non-empty strings; got ' '"),
            ({7: "x"}, "mlflow_tags keys must be non-empty strings; got 7"),
            ({"team": ""}, r"mlflow_tags\['team'\] must be a non-empty string; got ''"),
            ({"team": "  "}, r"mlflow_tags\['team'\] must be a non-empty string"),
            ({"attempt": 3}, r"mlflow_tags\['attempt'\] must be a non-empty string; got 3"),
            ({"flag": True}, r"mlflow_tags\['flag'\] must be a non-empty string"),
            ({"nested": {"a": "b"}}, r"mlflow_tags\['nested'\] must be a non-empty string"),
            ({"ok": "fine", "bad": None}, r"mlflow_tags\['bad'\] must be a non-empty string"),
        ],
    )
    def test_tags_must_map_non_empty_strings_to_non_empty_strings(self, tags, message):
        with pytest.raises(ValueError, match=message):
            MetricsConfig(mlflow_tags=tags)

    def test_a_bad_value_in_a_toml_fails_at_config_load(self, tmp_path):
        toml = tmp_path / "job.toml"
        toml.write_text("[metrics.mlflow_tags]\nattempt = 3\n")
        with pytest.raises(ValueError, match=r"mlflow_tags\['attempt'\]"):
            load_config(str(toml), cli_args=[])
