"""Unit tests for :mod:`src.evaluation.metrics`."""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.evaluation.metrics import (
    bootstrap_ci,
    classification_metrics,
    expected_calibration_error,
    metrics_with_cis,
)


@pytest.fixture
def well_separated() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, size=n)
    # Noisy enough that AUC < 1 (so a CI exists), but still well above chance.
    p = np.clip(y * 0.5 + 0.25 + rng.normal(0, 0.2, size=n), 0.01, 0.99)
    return y, p


# --------------------------------------------------------------------------- #
# Validation                                                                   #
# --------------------------------------------------------------------------- #


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        classification_metrics(np.array([0, 1]), np.array([0.1]))


def test_non_binary_y_true_raises() -> None:
    with pytest.raises(ValueError, match="0/1"):
        classification_metrics(np.array([0, 2]), np.array([0.1, 0.9]))


def test_proba_outside_range_raises() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        classification_metrics(np.array([0, 1]), np.array([-0.1, 1.2]))


def test_empty_input_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        classification_metrics(np.array([]), np.array([]))


# --------------------------------------------------------------------------- #
# Headline metrics                                                             #
# --------------------------------------------------------------------------- #


def test_classification_metrics_keys(
    well_separated: tuple[np.ndarray, np.ndarray],
) -> None:
    y, p = well_separated
    m = classification_metrics(y, p)
    assert set(m) == {"auc", "f1", "brier", "logloss", "ece"}
    assert 0.5 < m["auc"] <= 1.0  # well-separated should be much better than chance


def test_auc_is_nan_with_single_class() -> None:
    y = np.zeros(50, dtype=int)
    p = np.linspace(0.1, 0.9, 50)
    m = classification_metrics(y, p)
    assert math.isnan(m["auc"])
    assert m["brier"] >= 0  # other metrics still computable


# --------------------------------------------------------------------------- #
# Calibration                                                                  #
# --------------------------------------------------------------------------- #


def test_perfectly_calibrated_constant_predictor() -> None:
    # If every prediction = 0.3 and true positive rate = 0.3 → ECE = 0.
    rng = np.random.default_rng(1)
    n = 1000
    y = (rng.random(n) < 0.3).astype(int)
    p = np.full(n, 0.3)
    ece = expected_calibration_error(y, p, n_bins=10)
    assert ece < 0.05


def test_miscalibrated_predictor_has_high_ece() -> None:
    # Always predict 0.9, true rate is 0.1 → ECE ≈ 0.8.
    n = 500
    y = np.zeros(n, dtype=int)
    y[:50] = 1
    p = np.full(n, 0.9)
    ece = expected_calibration_error(y, p)
    assert ece > 0.5


def test_ece_n_bins_validation() -> None:
    with pytest.raises(ValueError):
        expected_calibration_error(np.array([0, 1]), np.array([0.1, 0.9]), n_bins=0)


# --------------------------------------------------------------------------- #
# Bootstrap                                                                    #
# --------------------------------------------------------------------------- #


def test_bootstrap_ci_brackets_point_estimate(
    well_separated: tuple[np.ndarray, np.ndarray],
) -> None:
    y, p = well_separated
    point = float(roc_auc_score(y, p))
    lo, hi = bootstrap_ci(
        y, p, lambda t, q: float(roc_auc_score(t, q)), n_resamples=200, seed=0
    )
    assert lo < point < hi
    assert hi - lo < 0.2  # CI should be tight on n=400


def test_bootstrap_ci_is_deterministic(
    well_separated: tuple[np.ndarray, np.ndarray],
) -> None:
    y, p = well_separated
    a = bootstrap_ci(y, p, lambda t, q: float(roc_auc_score(t, q)), n_resamples=100, seed=7)
    b = bootstrap_ci(y, p, lambda t, q: float(roc_auc_score(t, q)), n_resamples=100, seed=7)
    assert a == b


def test_bootstrap_ci_alpha_validation(
    well_separated: tuple[np.ndarray, np.ndarray],
) -> None:
    y, p = well_separated
    with pytest.raises(ValueError):
        bootstrap_ci(y, p, lambda t, q: 0.0, alpha=1.5)


def test_metrics_with_cis_shape(
    well_separated: tuple[np.ndarray, np.ndarray],
) -> None:
    y, p = well_separated
    out = metrics_with_cis(y, p, n_resamples=50, seed=0)
    assert set(out) == {"auc", "f1", "brier", "logloss", "ece"}
    for v in out.values():
        assert set(v) == {"point", "ci_lo", "ci_hi"}
        assert v["ci_lo"] <= v["point"] <= v["ci_hi"] or math.isnan(v["ci_lo"])
