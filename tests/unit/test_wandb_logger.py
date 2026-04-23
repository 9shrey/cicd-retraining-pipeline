"""Tests for the optional W&B mirror logger.

The real ``wandb`` package isn't required: every test injects a fake module
under ``sys.modules['wandb']`` so behaviour is verified without any network
calls or hard dependency on the W&B SDK.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from src.training import wandb_logger


# --------------------------------------------------------------------------- #
# Fake wandb harness                                                           #
# --------------------------------------------------------------------------- #


class _FakeRun:
    def __init__(self, run_id: str) -> None:
        self.id = run_id


class _FakeWandb:
    """Minimal stand-in for the wandb package."""

    def __init__(self, *, fail_on: str | None = None, run_id: str = "wb-1") -> None:
        self.fail_on = fail_on
        self.run_id = run_id
        self.init_calls: list[dict[str, Any]] = []
        self.logged: list[dict[str, float]] = []
        self.saved: list[str] = []
        self.finish_called = 0

    def _maybe_fail(self, op: str) -> None:
        if self.fail_on == op:
            raise RuntimeError(f"forced failure in {op}")

    def init(self, **kwargs: Any) -> _FakeRun:
        self._maybe_fail("init")
        self.init_calls.append(kwargs)
        return _FakeRun(self.run_id)

    def log(self, payload: dict[str, float]) -> None:
        self._maybe_fail("log")
        self.logged.append(dict(payload))

    def save(self, path: str) -> None:
        self._maybe_fail("save")
        self.saved.append(path)

    def finish(self) -> None:
        self.finish_called += 1


@pytest.fixture
def fake_wandb(monkeypatch: pytest.MonkeyPatch) -> _FakeWandb:
    fake = _FakeWandb()
    mod = types.ModuleType("wandb")
    mod.init = fake.init  # type: ignore[attr-defined]
    mod.log = fake.log  # type: ignore[attr-defined]
    mod.save = fake.save  # type: ignore[attr-defined]
    mod.finish = fake.finish  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wandb", mod)
    monkeypatch.setenv(wandb_logger.ENABLE_ENV, "1")
    return fake


# --------------------------------------------------------------------------- #
# is_available / is_enabled                                                    #
# --------------------------------------------------------------------------- #


def test_is_available_false_when_module_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)
    assert wandb_logger.is_available() is False


def test_is_enabled_requires_package_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)
    monkeypatch.setenv(wandb_logger.ENABLE_ENV, "1")
    assert wandb_logger.is_enabled() is False  # package missing → off


def test_is_enabled_default_off_with_package(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = types.ModuleType("wandb")
    monkeypatch.setitem(sys.modules, "wandb", mod)
    monkeypatch.delenv(wandb_logger.ENABLE_ENV, raising=False)
    assert wandb_logger.is_enabled() is False
    assert wandb_logger.is_enabled(enabled=True) is True


def test_is_enabled_explicit_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = types.ModuleType("wandb")
    monkeypatch.setitem(sys.modules, "wandb", mod)
    monkeypatch.setenv(wandb_logger.ENABLE_ENV, "1")
    assert wandb_logger.is_enabled(enabled=False) is False


# --------------------------------------------------------------------------- #
# log_run — happy path                                                         #
# --------------------------------------------------------------------------- #


def test_log_run_returns_run_id_and_forwards_payload(
    fake_wandb: _FakeWandb, tmp_path: Path
) -> None:
    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"x")
    missing = tmp_path / "ghost.bin"  # should be silently skipped

    rid = wandb_logger.log_run(
        run_name="train-42",
        params={"seed": 42, "model": "xgboost"},
        metrics={"auc": 0.91, "f1": 0.74},
        artifacts=[artifact, missing],
        tags={"git_sha": "abc", "stage": "challenger"},
        project="proj-x",
    )

    assert rid == "wb-1"
    assert fake_wandb.finish_called == 1
    assert fake_wandb.init_calls == [
        {
            "project": "proj-x",
            "name": "train-42",
            "config": {"seed": 42, "model": "xgboost"},
            "tags": ["git_sha=abc", "stage=challenger"],
            "reinit": True,
        }
    ]
    assert fake_wandb.logged == [{"auc": 0.91, "f1": 0.74}]
    assert fake_wandb.saved == [str(artifact)]  # missing artifact filtered


def test_log_run_uses_env_project_when_unspecified(
    fake_wandb: _FakeWandb, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(wandb_logger.PROJECT_ENV, "from-env")
    wandb_logger.log_run(run_name="r", params={}, metrics={"auc": 0.5})
    assert fake_wandb.init_calls[0]["project"] == "from-env"


def test_log_run_falls_back_to_default_project(fake_wandb: _FakeWandb) -> None:
    wandb_logger.log_run(run_name="r", params={}, metrics={"auc": 0.5})
    assert fake_wandb.init_calls[0]["project"] == wandb_logger.DEFAULT_PROJECT


# --------------------------------------------------------------------------- #
# log_run — disabled & failure paths must never raise                          #
# --------------------------------------------------------------------------- #


def test_log_run_returns_none_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = types.ModuleType("wandb")
    monkeypatch.setitem(sys.modules, "wandb", mod)
    monkeypatch.delenv(wandb_logger.ENABLE_ENV, raising=False)

    rid = wandb_logger.log_run(run_name="r", params={}, metrics={"auc": 0.5})
    assert rid is None


def test_log_run_swallows_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeWandb(fail_on="init")
    mod = types.ModuleType("wandb")
    mod.init = fake.init  # type: ignore[attr-defined]
    mod.log = fake.log  # type: ignore[attr-defined]
    mod.save = fake.save  # type: ignore[attr-defined]
    mod.finish = fake.finish  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wandb", mod)
    monkeypatch.setenv(wandb_logger.ENABLE_ENV, "1")

    # Should not raise even though wandb.init() blows up.
    rid = wandb_logger.log_run(run_name="r", params={}, metrics={"auc": 0.5})
    assert rid is None
