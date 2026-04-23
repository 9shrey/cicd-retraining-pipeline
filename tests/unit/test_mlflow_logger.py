"""Unit tests for :mod:`src.training.mlflow_logger`.

Contract pinned by these tests:
1. ``is_available`` reflects ``mlflow`` importability and never raises.
2. ``get_git_sha`` returns the sha on success, ``None`` on every failure
   mode (missing git, non-repo, timeout, blank stdout).
3. ``log_run`` never raises:
   * absent mlflow → returns ``None``
   * mlflow internal error → swallowed, returns ``None``
   * happy path → logs params/metrics/tags/artifacts and returns the run id
   * non-existent artifacts are skipped, not uploaded
"""

from __future__ import annotations

import builtins
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.training import mlflow_logger as ml


# ---------------------------------------------------------------------------
# is_available
# ---------------------------------------------------------------------------


def test_is_available_returns_bool() -> None:
    # Whether or not mlflow is installed in the test env, the call must
    # return a bool and never raise.
    assert isinstance(ml.is_available(), bool)


def test_is_available_false_when_import_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def boom(name: str, *a: object, **kw: object) -> object:
        if name == "mlflow":
            raise ImportError("simulated")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", boom)
    monkeypatch.delitem(sys.modules, "mlflow", raising=False)
    assert ml.is_available() is False


# ---------------------------------------------------------------------------
# get_git_sha
# ---------------------------------------------------------------------------


def test_get_git_sha_returns_sha_on_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = SimpleNamespace(returncode=0, stdout="abc123\n", stderr="")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: fake)
    assert ml.get_git_sha() == "abc123"


def test_get_git_sha_returns_none_on_nonzero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = SimpleNamespace(returncode=128, stdout="", stderr="not a repo")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: fake)
    assert ml.get_git_sha() is None


def test_get_git_sha_returns_none_when_git_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*a: object, **kw: object) -> object:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", boom)
    assert ml.get_git_sha() is None


def test_get_git_sha_returns_none_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*a: object, **kw: object) -> object:
        raise subprocess.TimeoutExpired(cmd="git", timeout=5)

    monkeypatch.setattr(subprocess, "run", boom)
    assert ml.get_git_sha() is None


def test_get_git_sha_returns_none_on_blank_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = SimpleNamespace(returncode=0, stdout="   \n", stderr="")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: fake)
    assert ml.get_git_sha() is None


# ---------------------------------------------------------------------------
# log_run
# ---------------------------------------------------------------------------


def _fake_mlflow_module() -> tuple[MagicMock, MagicMock]:
    fake = MagicMock(name="mlflow")
    run = MagicMock()
    run.info.run_id = "run-xyz"
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=run)
    cm.__exit__ = MagicMock(return_value=False)
    fake.start_run.return_value = cm
    return fake, run


def test_log_run_returns_none_when_mlflow_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ml, "is_available", lambda: False)
    assert ml.log_run(run_name="r", params={}, metrics={}) is None


def test_log_run_happy_path_logs_everything(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_mlflow, _ = _fake_mlflow_module()
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    monkeypatch.setattr(ml, "is_available", lambda: True)

    artifact = tmp_path / "model.pkl"
    artifact.write_bytes(b"weights")
    missing = tmp_path / "absent.bin"  # exists() False — must be skipped

    run_id = ml.log_run(
        run_name="exp-1",
        params={"lr": 0.01, "seed": 42},
        metrics={"auc": 0.91, "f1": 0.78},
        artifacts=[artifact, missing],
        tags={"git_sha": "deadbeef"},
        tracking_uri="http://mlflow.local:5000",
        experiment="retraining-test",
    )

    assert run_id == "run-xyz"
    fake_mlflow.set_tracking_uri.assert_called_once_with("http://mlflow.local:5000")
    fake_mlflow.set_experiment.assert_called_once_with("retraining-test")
    fake_mlflow.start_run.assert_called_once_with(run_name="exp-1")
    fake_mlflow.log_params.assert_called_once_with({"lr": 0.01, "seed": 42})
    fake_mlflow.set_tags.assert_called_once_with({"git_sha": "deadbeef"})
    metric_calls = {
        c.args[0]: c.args[1] for c in fake_mlflow.log_metric.call_args_list
    }
    assert metric_calls == {"auc": pytest.approx(0.91), "f1": pytest.approx(0.78)}
    fake_mlflow.log_artifact.assert_called_once_with(str(artifact))


def test_log_run_swallows_mlflow_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_mlflow = MagicMock(name="mlflow")
    fake_mlflow.set_experiment.side_effect = RuntimeError("tracking server down")
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    monkeypatch.setattr(ml, "is_available", lambda: True)

    assert ml.log_run(run_name="r", params={}, metrics={"auc": 0.9}) is None


def test_log_run_skips_tags_when_none(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mlflow, _ = _fake_mlflow_module()
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    monkeypatch.setattr(ml, "is_available", lambda: True)

    ml.log_run(run_name="r", params={"a": 1}, metrics={"m": 1.0}, tags=None)
    fake_mlflow.set_tags.assert_not_called()
