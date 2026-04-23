"""Unit tests for :mod:`src.evaluation.slices`."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation.slices import fairness_summary, per_slice_metrics


@pytest.fixture
def slice_data() -> tuple[np.ndarray, np.ndarray, pd.Series]:
    rng = np.random.default_rng(0)
    n = 600
    group = pd.Series(rng.choice(["A", "B"], size=n))
    y = rng.integers(0, 2, size=n)
    p = np.clip(y + rng.normal(0, 0.2, size=n), 0.01, 0.99)
    return y, p, group


def test_per_slice_metrics_records_each_value(
    slice_data: tuple[np.ndarray, np.ndarray, pd.Series],
) -> None:
    y, p, g = slice_data
    out = per_slice_metrics(y, p, g)
    assert set(out) == {"A", "B"}
    for rec in out.values():
        assert rec["status"] == "ok"
        assert rec["n"] >= 30
        assert "auc" in rec


def test_small_slices_are_skipped() -> None:
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.2, 0.8])
    g = pd.Series(["rare", "rare", "common", "common"])
    out = per_slice_metrics(y, p, g, min_slice_size=3)
    assert out["rare"]["status"] == "skipped"
    assert out["common"]["status"] == "skipped"


def test_per_slice_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        per_slice_metrics(
            np.array([0, 1]), np.array([0.1, 0.9]), pd.Series(["a", "b", "c"])
        )


def test_fairness_summary_keys(
    slice_data: tuple[np.ndarray, np.ndarray, pd.Series],
) -> None:
    y, p, g = slice_data
    out = fairness_summary(y, p, g)
    assert {
        "auc_min",
        "auc_max",
        "auc_spread",
        "demographic_parity_delta",
        "equalised_odds_delta",
        "per_slice",
    } <= set(out)


def test_fairness_summary_zero_spread_when_groups_identical() -> None:
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, size=n)
    p = np.clip(y + rng.normal(0, 0.1, size=n), 0.01, 0.99)
    # Same data labelled into 2 groups by even/odd index → no real difference.
    g = pd.Series(["A" if i % 2 == 0 else "B" for i in range(n)])
    out = fairness_summary(y, p, g)
    assert abs(float(out["auc_spread"])) < 0.1
    assert abs(float(out["demographic_parity_delta"])) < 0.15


def test_fairness_summary_with_one_slice_returns_nan_spreads() -> None:
    n = 100
    y = np.zeros(n, dtype=int)
    y[:30] = 1
    p = np.linspace(0.1, 0.9, n)
    g = pd.Series(["only"] * n)
    out = fairness_summary(y, p, g)
    assert math.isnan(float(out["demographic_parity_delta"]))
    assert math.isnan(float(out["equalised_odds_delta"]))
