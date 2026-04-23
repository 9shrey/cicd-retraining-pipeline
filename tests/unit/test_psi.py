"""Unit tests for `src.drift.psi`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.drift.psi import PSIResult, psi


# ---------- correctness ----------


def test_identical_distributions_have_zero_psi() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=10_000)
    result = psi(x, x, bins=10)
    assert isinstance(result, PSIResult)
    assert result.psi == pytest.approx(0.0, abs=1e-9)
    assert result.drifted is False
    assert result.strategy == "quantile"
    assert len(result.per_bin) == len(result.bin_labels)


def test_shifted_distribution_triggers_drift() -> None:
    rng = np.random.default_rng(1)
    ref = rng.normal(loc=0.0, scale=1.0, size=10_000)
    cur = rng.normal(loc=1.5, scale=1.0, size=10_000)
    result = psi(ref, cur, bins=10, threshold=0.2)
    assert result.psi > 0.5, f"Expected large PSI, got {result.psi}"
    assert result.drifted is True


def test_psi_is_reference_anchored_and_asymmetric() -> None:
    """PSI is reference-anchored: bin edges come from the reference, so swapping
    reference and current generally changes the partition and the resulting PSI.
    This asymmetry is a *feature*, not a bug — drift is measured relative to a
    fixed baseline.
    """
    rng = np.random.default_rng(2)
    a = rng.normal(loc=0.0, scale=1.0, size=5_000)
    b = rng.normal(loc=0.5, scale=2.0, size=5_000)
    fwd = psi(a, b, bins=20, strategy="uniform")
    rev = psi(b, a, bins=20, strategy="uniform")
    # Both must be positive and finite, but need not be equal.
    assert fwd.psi > 0 and rev.psi > 0
    assert np.isfinite(fwd.psi) and np.isfinite(rev.psi)


def test_per_bin_contributions_sum_to_total() -> None:
    rng = np.random.default_rng(3)
    ref = rng.normal(size=2_000)
    cur = rng.normal(loc=0.3, size=2_000)
    result = psi(ref, cur, bins=8)
    assert sum(result.per_bin) == pytest.approx(result.psi, rel=1e-9)


def test_proportions_are_normalised() -> None:
    rng = np.random.default_rng(4)
    ref = rng.normal(size=1_000)
    cur = rng.normal(size=1_000)
    result = psi(ref, cur, bins=5)
    assert sum(result.ref_proportions) == pytest.approx(1.0, abs=1e-9)
    assert sum(result.cur_proportions) == pytest.approx(1.0, abs=1e-9)


# ---------- categorical ----------


def test_categorical_identical_is_zero() -> None:
    ref = np.array(["a", "b", "a", "c", "b", "a"])
    cur = np.array(["a", "b", "a", "c", "b", "a"])
    result = psi(ref, cur)
    assert result.strategy == "categorical"
    assert result.psi == pytest.approx(0.0, abs=1e-9)


def test_categorical_new_category_increases_psi() -> None:
    ref = np.array(["a"] * 80 + ["b"] * 20)
    cur = np.array(["a"] * 50 + ["b"] * 30 + ["c"] * 20)
    result = psi(ref, cur, threshold=0.1)
    assert "c" in {label for label in result.bin_labels}
    assert result.psi > 0.1
    assert result.drifted is True


def test_categorical_explicit_strategy_on_numeric_codes() -> None:
    ref = np.array([0, 1, 0, 1, 1, 0])
    cur = np.array([0, 0, 0, 1, 1, 1])
    result = psi(ref, cur, strategy="categorical")
    assert result.strategy == "categorical"
    assert result.psi >= 0.0


# ---------- edge cases ----------


def test_pandas_series_input_supported() -> None:
    ref = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0] * 100)
    cur = pd.Series([2.0, 3.0, 4.0, 5.0, 6.0] * 100)
    result = psi(ref, cur, bins=4)
    assert result.n_ref == 500
    assert result.n_cur == 500


def test_nans_are_dropped() -> None:
    ref = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    cur = np.array([np.nan, 1.0, 2.0, 3.0, 4.0])
    result = psi(ref, cur, bins=2)
    assert result.n_ref == 4
    assert result.n_cur == 4


def test_constant_reference_does_not_crash() -> None:
    ref = np.array([5.0] * 100)
    cur = np.array([5.0, 5.0, 6.0, 4.0] * 25)
    result = psi(ref, cur, bins=5, strategy="uniform")
    assert np.isfinite(result.psi)


def test_out_of_range_current_values_are_captured() -> None:
    """Values outside the reference range must contribute to drift, not be dropped."""
    ref = np.linspace(0.0, 1.0, 1_000)
    cur = np.concatenate([np.linspace(0.0, 1.0, 500), np.full(500, 99.0)])
    result = psi(ref, cur, bins=10, strategy="uniform")
    # The last bin (extended to +inf) should now hold the out-of-range mass.
    assert result.cur_proportions[-1] > result.ref_proportions[-1]
    assert result.psi > 0.1


def test_low_cardinality_quantile_collapses_edges() -> None:
    """Heavily duplicated reference values must not crash quantile binning."""
    ref = np.array([0.0] * 950 + [1.0] * 50)
    cur = np.array([0.0] * 800 + [1.0] * 200)
    result = psi(ref, cur, bins=10, strategy="quantile")
    assert np.isfinite(result.psi)
    assert result.psi > 0.0


def test_empty_reference_raises() -> None:
    with pytest.raises(ValueError, match="reference"):
        psi(np.array([]), np.array([1.0, 2.0]))


def test_empty_current_raises() -> None:
    with pytest.raises(ValueError, match="current"):
        psi(np.array([1.0, 2.0]), np.array([]))


def test_invalid_bins_raises() -> None:
    with pytest.raises(ValueError, match="bins"):
        psi(np.array([1.0, 2.0]), np.array([1.0, 2.0]), bins=1)


def test_invalid_eps_raises() -> None:
    with pytest.raises(ValueError, match="eps"):
        psi(np.array([1.0, 2.0]), np.array([1.0, 2.0]), eps=0.0)


def test_numeric_strategy_rejects_object_dtype() -> None:
    with pytest.raises(ValueError, match="numeric"):
        psi(np.array(["a", "b"]), np.array(["a", "b"]), strategy="quantile")


# ---------- properties ----------


@settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    data=st.lists(
        st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
        min_size=200,
        max_size=1_000,
    )
)
def test_psi_self_comparison_is_zero_property(data: list[float]) -> None:
    arr = np.array(data, dtype=np.float64)
    result = psi(arr, arr, bins=5, strategy="uniform")
    assert result.psi == pytest.approx(0.0, abs=1e-9)


@settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    ref=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=200,
        max_size=500,
    ),
    cur=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=200,
        max_size=500,
    ),
)
def test_psi_is_non_negative_property(ref: list[float], cur: list[float]) -> None:
    result = psi(np.array(ref), np.array(cur), bins=5, strategy="uniform")
    assert result.psi >= -1e-9, f"PSI must be non-negative, got {result.psi}"
