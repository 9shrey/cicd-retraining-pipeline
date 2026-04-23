"""End-to-end drift detection: stable data passes; shifted data trips the gate.

Wires :func:`src.drift.runner.run_drift` against synthetic reference and
drifted frames and verifies the output schema downstream workflows depend on
(``summary.drift_triggered``, ``summary.drifted_features``, etc.).
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.config.settings import load_settings
from src.drift.runner import run_drift


@pytest.fixture(scope="module")
def settings():  # type: ignore[no-untyped-def]
    return load_settings()


def test_no_drift_when_reference_compared_to_itself(
    reference_df: pd.DataFrame, settings
) -> None:
    """Same distribution -> no detectors fire.

    This is the false-positive guard. If this ever flakes, the thresholds
    are wrong and we'd be paging on noise in production.
    """
    # Use the second half against the first to avoid identical-binning edge
    # cases that some detectors short-circuit on.
    half = len(reference_df) // 2
    ref = reference_df.iloc[:half].reset_index(drop=True)
    cur = reference_df.iloc[half:].reset_index(drop=True)

    report = run_drift(ref, cur, settings=settings)

    assert report["summary"]["drift_triggered"] is False, report["summary"]
    assert report["summary"]["n_features_drifted"] <= 1, report["summary"]


def test_drift_detected_on_shifted_distribution(
    reference_df: pd.DataFrame, drifted_df: pd.DataFrame, settings
) -> None:
    """Shifted age, hours, workclass mix and label rate -> trigger fires."""
    report = run_drift(reference_df, drifted_df, settings=settings)
    summary = report["summary"]

    assert summary["drift_triggered"] is True, summary
    drifted = set(summary["drifted_features"])
    # Of the columns we explicitly shifted, at least one must trip.
    shifted = {"age", "workclass", "hours_per_week"}
    assert drifted & shifted, f"expected drift in {shifted}, got {drifted}"


def test_drift_report_shape_matches_workflow_contract(
    reference_df: pd.DataFrame, drifted_df: pd.DataFrame, settings
) -> None:
    """The drift-check.yml workflow reads jq paths from this JSON.

    Pin the keys here so a refactor of the runner can't silently break the
    cron job in production.
    """
    report = run_drift(reference_df, drifted_df, settings=settings)

    # Top-level keys consumed by the workflow.
    for key in (
        "timestamp",
        "reference_hash",
        "current_hash",
        "n_reference",
        "n_current",
        "config",
        "features",
        "target",
        "summary",
    ):
        assert key in report, f"missing {key!r} in drift report"

    s = report["summary"]
    for key in (
        "n_features_drifted",
        "min_features_drifted",
        "target_drifted",
        "drift_triggered",
        "drifted_features",
    ):
        assert key in s, f"missing summary.{key!r}"

    # `summary.drift_triggered` is what the workflow keys off — must be bool.
    assert isinstance(s["drift_triggered"], bool)
