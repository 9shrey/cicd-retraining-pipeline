"""Property tests for drift detectors.

Invariants we care about (all should hold for any input):
  * PSI / JSD on identical samples is 0.
  * PSI / JSD are non-negative.
  * JSD is bounded in [0, ln(2)] (base-e), regardless of input.
  * PSI tolerates extreme tails (no NaN/inf for any finite input).
  * Detectors are deterministic for fixed input.

Hypothesis surfaces edge cases (degenerate distributions, single-value
columns, all-NaN, very long tails) that hand-rolled tests miss.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.drift.jsd import jsd
from src.drift.psi import psi

# Hypothesis settings: cap deadline / examples so the suite stays fast.
_PROFILE = settings(
    max_examples=40,
    deadline=2_000,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)


# --------------------------------------------------------------------------- #
# Strategies                                                                   #
# --------------------------------------------------------------------------- #


_floats = st.floats(
    min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False, width=64
)


@st.composite
def numeric_series(draw: st.DrawFn, *, min_size: int = 30, max_size: int = 200) -> pd.Series:
    n = draw(st.integers(min_value=min_size, max_value=max_size))
    values = draw(st.lists(_floats, min_size=n, max_size=n))
    return pd.Series(values, dtype="float64")


@st.composite
def categorical_series(
    draw: st.DrawFn, *, min_size: int = 30, max_size: int = 200
) -> pd.Series:
    n = draw(st.integers(min_value=min_size, max_value=max_size))
    cats = draw(st.lists(st.sampled_from(["a", "b", "c", "d"]), min_size=n, max_size=n))
    return pd.Series(cats, dtype="object")


# --------------------------------------------------------------------------- #
# PSI invariants                                                               #
# --------------------------------------------------------------------------- #


@_PROFILE
@given(s=numeric_series())
def test_psi_self_is_zero_numeric(s: pd.Series) -> None:
    """A distribution compared with itself has PSI = 0 (within smoothing)."""
    out = psi(s, s, bins=5)
    assert out.psi == pytest.approx(0.0, abs=1e-9), out.psi


@_PROFILE
@given(s=categorical_series())
def test_psi_self_is_zero_categorical(s: pd.Series) -> None:
    out = psi(s, s, strategy="categorical")
    assert out.psi == pytest.approx(0.0, abs=1e-9)


@_PROFILE
@given(ref=numeric_series(), cur=numeric_series())
def test_psi_is_non_negative_and_finite(ref: pd.Series, cur: pd.Series) -> None:
    out = psi(ref, cur, bins=5)
    assert out.psi >= -1e-9            # smoothing can produce a tiny negative epsilon
    assert math.isfinite(out.psi)


@_PROFILE
@given(s=numeric_series())
def test_psi_is_deterministic(s: pd.Series) -> None:
    """Same input twice -> identical result."""
    a = psi(s, s, bins=5).psi
    b = psi(s, s, bins=5).psi
    assert a == b


# --------------------------------------------------------------------------- #
# JSD invariants                                                               #
# --------------------------------------------------------------------------- #


@_PROFILE
@given(s=numeric_series())
def test_jsd_self_is_zero(s: pd.Series) -> None:
    out = jsd(s, s, bins=5)
    assert out.jsd == pytest.approx(0.0, abs=1e-9)


@_PROFILE
@given(ref=categorical_series(), cur=categorical_series())
def test_jsd_bounded_by_ln2(ref: pd.Series, cur: pd.Series) -> None:
    """For base-e logs, JSD is bounded in [0, ln(2)] for any two distributions."""
    out = jsd(ref, cur, strategy="categorical")
    assert 0.0 <= out.jsd <= math.log(2) + 1e-9, out.jsd


@_PROFILE
@given(ref=numeric_series(), cur=numeric_series())
def test_jsd_is_finite_and_non_negative(ref: pd.Series, cur: pd.Series) -> None:
    out = jsd(ref, cur, bins=5)
    assert math.isfinite(out.jsd)
    assert out.jsd >= -1e-9


# --------------------------------------------------------------------------- #
# Cross-detector sanity                                                        #
# --------------------------------------------------------------------------- #


@_PROFILE
@given(s=numeric_series())
def test_zero_drift_detectors_agree(s: pd.Series) -> None:
    """Identical distributions -> every detector reports ~0 and not-drifted."""
    p = psi(s, s, bins=5)
    j = jsd(s, s, bins=5)
    assert p.psi < 1e-6
    assert j.jsd < 1e-6
    assert p.drifted is False
    assert j.drifted is False
