"""Tests for the demo CLIs (`inject_drift`, `force_rollback`).

These exercise the modules referenced by the Makefile so a stale demo can't
ship green: an end-to-end behavioural check on each one.
"""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.config import load_settings
from src.data.loaders import load_partition, save_partition
from src.data.schema import TARGET_COLUMN
from src.demos import force_rollback, inject_drift
from src.drift.runner import EXIT_DRIFT, EXIT_OK, run_drift


# --------------------------------------------------------------------------- #
# inject_drift                                                                 #
# --------------------------------------------------------------------------- #


@pytest.fixture
def reference_path(tmp_path: Path, adult_like_df: pd.DataFrame) -> Path:
    p = tmp_path / "reference.parquet"
    save_partition(adult_like_df, p)
    return p


def test_inject_drift_pure_function_shifts_distributions(
    adult_like_df: pd.DataFrame,
) -> None:
    drifted = inject_drift.inject_drift(
        adult_like_df, n=400, seed=0, severity="severe"
    )
    assert len(drifted) == 400
    # The shifts are large enough that means must move noticeably.
    assert drifted["age"].mean() > adult_like_df["age"].mean() + 5
    assert drifted["hours_per_week"].mean() > adult_like_df["hours_per_week"].mean() + 3
    assert (
        drifted[TARGET_COLUMN].mean()
        > adult_like_df[TARGET_COLUMN].mean() + 0.05
    )
    # Severity bias should make Masters the dominant education value.
    assert (drifted["education"] == "Masters").mean() > 0.5


def test_inject_drift_is_deterministic(adult_like_df: pd.DataFrame) -> None:
    a = inject_drift.inject_drift(adult_like_df, n=200, seed=7, severity="mild")
    b = inject_drift.inject_drift(adult_like_df, n=200, seed=7, severity="mild")
    pd.testing.assert_frame_equal(a, b)


def test_inject_drift_cli_writes_validated_parquet(
    tmp_path: Path, reference_path: Path
) -> None:
    out = tmp_path / "incoming" / "current.parquet"
    rc = inject_drift.main(
        ["--reference", str(reference_path), "--out", str(out),
         "--n", "300", "--seed", "1", "--severity", "mild"]
    )
    assert rc == 0
    assert out.exists()
    # Round-tripping through the schema validator must not raise.
    written = load_partition(out)
    assert len(written) == 300


def test_inject_drift_triggers_runner_thresholds(
    tmp_path: Path, adult_like_df: pd.DataFrame
) -> None:
    """End-to-end: the severe drifted batch must trip the drift runner."""
    drifted = inject_drift.inject_drift(
        adult_like_df, n=600, seed=0, severity="severe"
    )
    settings = load_settings()
    report = run_drift(adult_like_df, drifted, settings=settings)
    assert report["summary"]["drift_triggered"] is True


def test_inject_drift_missing_reference_returns_1(tmp_path: Path) -> None:
    rc = inject_drift.main(
        ["--reference", str(tmp_path / "nope.parquet"),
         "--out", str(tmp_path / "out.parquet")]
    )
    assert rc == 1


def test_inject_drift_invalid_n_returns_1(
    tmp_path: Path, reference_path: Path
) -> None:
    rc = inject_drift.main(
        ["--reference", str(reference_path),
         "--out", str(tmp_path / "out.parquet"), "--n", "0"]
    )
    assert rc == 1


# --------------------------------------------------------------------------- #
# force_rollback                                                               #
# --------------------------------------------------------------------------- #


def test_force_rollback_seed_registry_creates_two_versions(tmp_path: Path) -> None:
    reg, candidate = force_rollback._seed_registry(tmp_path / "reg", "adult")
    versions = reg.list_versions()
    assert {v.version for v in versions} == {1, 2}
    assert candidate == 2
    assert reg.champion is not None and reg.champion.version == 1
    assert reg.challenger is not None and reg.challenger.version == 2


@pytest.mark.parametrize("metric", ["error_rate", "latency"])
def test_force_rollback_cli_drives_rollback_and_exits_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], metric: str
) -> None:
    rc = force_rollback.main(
        ["--registry-root", str(tmp_path / "reg"),
         "--model", "adult", "--metric", metric]
    )
    assert rc == 0
    out = capsys.readouterr().out
    summary = json.loads(out)
    assert summary["outcome"] == "rolled_back"
    assert summary["shadow_passed"] is True
    assert summary["canary_outcome"] == "aborted"
    # Champion must be v1 again (the original) after rollback.
    assert summary["champion_after"] == 1
    # The breach happens at the second canary step (>5% by config).
    assert summary["aborted_at_percent"] is not None
    assert summary["aborted_at_percent"] > 5


def test_force_rollback_cli_resets_existing_registry_dir(tmp_path: Path) -> None:
    """Running the demo twice in a row must not error on stale state."""
    target = tmp_path / "reg"
    assert force_rollback.main(["--registry-root", str(target), "--model", "adult"]) == 0
    # Second invocation: directory + manifests already exist.
    assert force_rollback.main(["--registry-root", str(target), "--model", "adult"]) == 0
