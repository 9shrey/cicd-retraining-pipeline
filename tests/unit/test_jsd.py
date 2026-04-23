"""Unit tests for :mod:`src.drift.jsd`."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.drift.jsd import JSDResult, jsd


# ---------- correctness ----------


def test_identical_distributions_have_zero_jsd() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=5_000)
    result = jsd(x, x, bins=10)
    assert isinstance(result, JSDResult)
    assert result.jsd == pytest.approx(0.0, abs=1e-12)
    assert result.drifted is False
    assert len(result.per_bin) == len(result.bin_labels)


def test_shifted_distribution_triggers_drift() -> None:
    rng = np.random.default_rng(1)
    ref = rng.normal(loc=0.0, scale=1.0, size=10_000)
    cur = rng.normal(loc=2.0, scale=1.0, size=10_000)
    result = jsd(ref, cur, bins=10, threshold=0.1)
    assert result.jsd > 0.1
    assert result.drifted is True


def test_jsd_is_symmetric_under_symmetric_binning() -> None:
    """JSD(P‖Q) == JSD(Q‖P) **when the binning itself is symmetric**.

    Categorical binning uses the union of observed categories, which is
    symmetric in (ref, cur). All numeric strategies use the reference's
    min/max / quantiles for edges and are therefore reference-anchored; a
    genuine change of roles also changes the partition, so JSD values can
    differ empirically. That asymmetry is a property of the binning, not
    of JSD itself.
    """
    rng = np.random.default_rng(2)
    a = rng.choice(["red", "green", "blue", "yellow"], size=5_000, p=[0.4, 0.3, 0.2, 0.1])
    b = rng.choice(["red", "green", "blue", "yellow"], size=5_000, p=[0.1, 0.2, 0.3, 0.4])
    fwd = jsd(a, b)
    rev = jsd(b, a)
    assert fwd.jsd == pytest.approx(rev.jsd, abs=1e-12)


def test_jsd_is_bounded_by_one() -> None:
    """Disjoint-support distributions attain the upper bound JSD == 1."""
    # Two categorical distributions with *completely* disjoint support.
    ref = np.array(["a"] * 500)
    cur = np.array(["b"] * 500)
    result = jsd(ref, cur)
    assert result.jsd == pytest.approx(1.0, abs=1e-9)


def test_per_bin_contributions_sum_to_total() -> None:
    rng = np.random.default_rng(3)
    ref = rng.normal(size=2_000)
    cur = rng.normal(loc=0.3, size=2_000)
    result = jsd(ref, cur, bins=8)
    assert sum(result.per_bin) == pytest.approx(result.jsd, abs=1e-12)


def test_two_point_binary_jsd_matches_closed_form() -> None:
    """For binary Bernoulli, JSD has a clean closed form we can check against.

    JSD(p, q) with M = (p+q)/2:
        H(M) - ½(H(p) + H(q))
    where H is binary entropy in bits.
    """
    # P = 0.8, Q = 0.2 → strong drift but not disjoint.
    ref = np.array([1] * 800 + [0] * 200)
    cur = np.array([1] * 200 + [0] * 800)
    result = jsd(ref, cur, strategy="categorical")

    def h(x: float) -> float:
        if x in (0.0, 1.0):
            return 0.0
        return -x * math.log2(x) - (1 - x) * math.log2(1 - x)

    expected = h(0.5) - 0.5 * (h(0.8) + h(0.2))
    assert result.jsd == pytest.approx(expected, abs=1e-6)


# ---------- shared infra behaviour ----------


def test_pandas_series_input_supported() -> None:
    ref = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0] * 100)
    cur = pd.Series([2.0, 3.0, 4.0, 5.0, 6.0] * 100)
    result = jsd(ref, cur, bins=4)
    assert result.n_ref == 500
    assert result.n_cur == 500


def test_nans_are_dropped() -> None:
    ref = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    cur = np.array([np.nan, 1.0, 2.0, 3.0, 4.0])
    result = jsd(ref, cur, bins=2)
    assert result.n_ref == 4
    assert result.n_cur == 4


def test_out_of_range_current_values_are_captured() -> None:
    ref = np.linspace(0.0, 1.0, 1_000)
    cur = np.concatenate([np.linspace(0.0, 1.0, 500), np.full(500, 99.0)])
    result = jsd(ref, cur, bins=10, strategy="uniform")
    assert result.cur_proportions[-1] > result.ref_proportions[-1]
    assert result.jsd > 0.05


def test_categorical_new_category_increases_jsd() -> None:
    ref = np.array(["a"] * 80 + ["b"] * 20)
    cur = np.array(["a"] * 50 + ["b"] * 30 + ["c"] * 20)
    result = jsd(ref, cur, threshold=0.05)
    assert "c" in result.bin_labels
    assert result.jsd > 0.05
    assert result.drifted is True


# ---------- errors ----------


def test_empty_reference_raises() -> None:
    with pytest.raises(ValueError, match="reference"):
        jsd(np.array([]), np.array([1.0, 2.0]))


def test_empty_current_raises() -> None:
    with pytest.raises(ValueError, match="current"):
        jsd(np.array([1.0, 2.0]), np.array([]))


def test_invalid_bins_raises() -> None:
    with pytest.raises(ValueError, match="bins"):
        jsd(np.array([1.0, 2.0]), np.array([1.0, 2.0]), bins=1)


def test_numeric_strategy_rejects_object_dtype() -> None:
    with pytest.raises(ValueError, match="numeric"):
        jsd(np.array(["a", "b"]), np.array(["a", "b"]), strategy="quantile")


# ---------- properties ----------


@settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    data=st.lists(
        st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
        min_size=200,
        max_size=1_000,
    )
)
def test_self_comparison_is_zero_property(data: list[float]) -> None:
    arr = np.array(data, dtype=np.float64)
    result = jsd(arr, arr, bins=5, strategy="uniform")
    assert result.jsd == pytest.approx(0.0, abs=1e-12)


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
def test_jsd_is_in_unit_interval_property(ref: list[float], cur: list[float]) -> None:
    result = jsd(np.array(ref), np.array(cur), bins=5, strategy="uniform")
    assert -1e-12 <= result.jsd <= 1.0 + 1e-12


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    ref=st.lists(
        st.sampled_from(["a", "b", "c", "d"]), min_size=50, max_size=300
    ),
    cur=st.lists(
        st.sampled_from(["a", "b", "c", "d"]), min_size=50, max_size=300
    ),
)
def test_symmetry_property_categorical(ref: list[str], cur: list[str]) -> None:
    """Symmetry holds under categorical binning (union of categories is symmetric)."""
    fwd = jsd(np.array(ref), np.array(cur))
    rev = jsd(np.array(cur), np.array(ref))
    assert fwd.jsd == pytest.approx(rev.jsd, abs=1e-12)
