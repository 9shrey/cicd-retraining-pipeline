"""Unit tests for :mod:`src.drift.evidently_report`.

Pinned contract: the module is the *secondary* drift signal — it must
never raise. Tests cover:

1. ``is_available`` honestly reflects importability.
2. ``generate_report`` returns ``None`` when Evidently is missing.
3. ``generate_report`` returns ``None`` when the inner Evidently call
   raises.
4. Happy path writes both HTML and JSON artifacts.
5. ``out_dir`` accepts both ``Path`` and ``str``.
"""

from __future__ import annotations

import builtins
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest

from src.drift import evidently_report as er


def _df() -> pd.DataFrame:
    return pd.DataFrame({"x": [0.1, 0.2, 0.3], "y": [1, 2, 3]})


def test_is_available_returns_bool() -> None:
    assert isinstance(er.is_available(), bool)


def test_is_available_false_when_import_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def boom(name: str, *a: object, **kw: object) -> object:
        if name == "evidently":
            raise ImportError("simulated")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", boom)
    monkeypatch.delitem(sys.modules, "evidently", raising=False)
    assert er.is_available() is False


def test_generate_report_returns_none_when_evidently_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    real_import = builtins.__import__

    def boom(name: str, *a: object, **kw: object) -> object:
        if name.startswith("evidently"):
            raise ImportError("simulated")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", boom)
    assert er.generate_report(_df(), _df(), tmp_path) is None


def test_generate_report_returns_none_when_inner_call_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rep_mod = ModuleType("evidently.report")
    preset_mod = ModuleType("evidently.metric_preset")

    class _BoomReport:
        def __init__(self, **_: Any) -> None: ...
        def run(self, **_: Any) -> None:
            raise RuntimeError("inner failure")
        def save_html(self, *_: Any) -> None: ...
        def json(self) -> str:
            return "{}"

    rep_mod.Report = _BoomReport  # type: ignore[attr-defined]
    preset_mod.DataDriftPreset = lambda: object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "evidently.report", rep_mod)
    monkeypatch.setitem(sys.modules, "evidently.metric_preset", preset_mod)

    assert er.generate_report(_df(), _df(), tmp_path) is None


def test_generate_report_writes_html_and_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rep_mod = ModuleType("evidently.report")
    preset_mod = ModuleType("evidently.metric_preset")

    class _FakeReport:
        def __init__(self, **_: Any) -> None:
            self.ran = False

        def run(self, **kw: Any) -> None:
            self.ran = True

        def save_html(self, path: str) -> None:
            assert self.ran
            Path(path).write_text("<html>fake</html>", encoding="utf-8")

        def json(self) -> str:
            assert self.ran
            return '{"drift": false}'

    rep_mod.Report = _FakeReport  # type: ignore[attr-defined]
    preset_mod.DataDriftPreset = lambda: object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "evidently.report", rep_mod)
    monkeypatch.setitem(sys.modules, "evidently.metric_preset", preset_mod)

    out_dir = tmp_path / "out"
    artifact = er.generate_report(_df(), _df(), out_dir)

    assert artifact is not None
    assert artifact.html_path == out_dir / "evidently_report.html"
    assert artifact.json_path == out_dir / "evidently_report.json"
    assert artifact.html_path.read_text(encoding="utf-8") == "<html>fake</html>"
    assert artifact.json_path.read_text(encoding="utf-8") == '{"drift": false}'


def test_generate_report_accepts_str_out_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rep_mod = ModuleType("evidently.report")
    preset_mod = ModuleType("evidently.metric_preset")

    class _FakeReport:
        def __init__(self, **_: Any) -> None: ...
        def run(self, **_: Any) -> None: ...
        def save_html(self, path: str) -> None:
            Path(path).write_text("ok", encoding="utf-8")
        def json(self) -> str:
            return "{}"

    rep_mod.Report = _FakeReport  # type: ignore[attr-defined]
    preset_mod.DataDriftPreset = lambda: object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "evidently.report", rep_mod)
    monkeypatch.setitem(sys.modules, "evidently.metric_preset", preset_mod)

    artifact = er.generate_report(_df(), _df(), str(tmp_path / "subdir"))
    assert artifact is not None
    assert artifact.html_path.exists()
    assert artifact.json_path.exists()
