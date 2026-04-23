"""Unit tests for :mod:`src.drift.ks`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.drift.ks import KSResult, ks_test


# ---------- correctness ----------


def test_identical_distributions_do_not_drift() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=5_000)
    result = ks_test(x, x)
    assert isinstance(result, KSResult)
    assert result.statistic == pytest.approx(0.0, abs=1e-12)
    assert result.p_value == pytest.approx(1.0, abs=1e-9)
    assert result.drifted is False


def test_same_distribution_two_samples_rarely_drifts() -> None:
    """Large samples from the same distribution should not cross the 1%% threshold."""
    rng = np.random.default_rng(1)
    a = rng.normal(size=5_000)
    b = rng.normal(size=5_000)
    result = ks_test(a, b, p_threshold=0.01)
    assert result.statistic < 0.05
    assert result.drifted is False


def test_shifted_distribution_triggers_drift() -> None:
    rng = np.random.default_rng(2)
    ref = rng.normal(loc=0.0, scale=1.0, size=5_000)
    cur = rng.normal(loc=1.0, scale=1.0, size=5_000)
    result = ks_test(ref, cur)
    assert result.p_value < 1e-10
    assert result.statistic > 0.3
    assert result.drifted is True


def test_scale_shift_triggers_drift() -> None:
    """KS catches shape shifts even with matched means."""
    rng = np.random.default_rng(3)
    ref = rng.normal(loc=0.0, scale=1.0, size=5_000)
    cur = rng.normal(loc=0.0, scale=3.0, size=5_000)
    result = ks_test(ref, cur)
    assert result.drifted is True


def test_statistic_is_symmetric() -> None:
    """KS statistic is mathematically symmetric; p-value likewise."""
    rng = np.random.default_rng(4)
    a = rng.normal(size=1_000)
    b = rng.normal(loc=0.5, size=1_000)
    fwd = ks_test(a, b)
    rev = ks_test(b, a)
    assert fwd.statistic == pytest.approx(rev.statistic, abs=1e-12)
    assert fwd.p_value == pytest.approx(rev.p_value, abs=1e-12)


def test_statistic_bounded_in_unit_interval() -> None:
    rng = np.random.default_rng(5)
    ref = rng.normal(size=500)
    cur = rng.normal(loc=10.0, size=500)  # essentially disjoint support
    result = ks_test(ref, cur)
    assert 0.0 <= result.statistic <= 1.0
    assert result.statistic > 0.99


# ---------- inputs / edge cases ----------


def test_pandas_series_supported() -> None:
    ref = pd.Series(np.arange(100, dtype=float))
    cur = pd.Series(np.arange(100, dtype=float) + 5.0)
    result = ks_test(ref, cur)
    assert result.n_ref == 100
    assert result.n_cur == 100


def test_nans_are_dropped() -> None:
    ref = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    cur = np.array([np.nan, 1.5, 2.5, 3.5, 4.5])
    result = ks_test(ref, cur)
    assert result.n_ref == 4
    assert result.n_cur == 4


def test_integer_inputs_supported() -> None:
    rng = np.random.default_rng(6)
    ref = rng.integers(0, 100, size=500)
    cur = rng.integers(50, 150, size=500)
    result = ks_test(ref, cur)
    assert result.drifted is True


# ---------- errors ----------


def test_empty_reference_raises() -> None:
    with pytest.raises(ValueError, match="reference"):
        ks_test(np.array([]), np.array([1.0, 2.0]))


def test_empty_current_raises() -> None:
    with pytest.raises(ValueError, match="current"):
        ks_test(np.array([1.0, 2.0]), np.array([]))


def test_categorical_input_rejected() -> None:
    with pytest.raises(ValueError, match="numeric"):
        ks_test(np.array(["a", "b", "a"]), np.array(["a", "b", "c"]))


@pytest.mark.parametrize("p", [0.0, 1.0, -0.1, 1.5])
def test_invalid_threshold_raises(p: float) -> None:
    with pytest.raises(ValueError, match="p_threshold"):
        ks_test(np.array([1.0, 2.0]), np.array([1.0, 2.0]), p_threshold=p)


# ---------- properties ----------


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    data=st.lists(
        st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
        min_size=20,
        max_size=500,
    )
)
def test_self_comparison_never_drifts(data: list[float]) -> None:
    arr = np.array(data, dtype=np.float64)
    result = ks_test(arr, arr)
    assert result.statistic == pytest.approx(0.0, abs=1e-12)
    assert result.drifted is False


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    ref=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=50,
        max_size=300,
    ),
    cur=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=50,
        max_size=300,
    ),
)
def test_statistic_in_unit_interval_property(ref: list[float], cur: list[float]) -> None:
    result = ks_test(np.array(ref), np.array(cur))
    assert 0.0 <= result.statistic <= 1.0
    assert 0.0 <= result.p_value <= 1.0
