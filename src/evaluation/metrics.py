"""Classification metrics with calibration and bootstrap confidence intervals.

Public surface
--------------
- :func:`classification_metrics` — AUC, F1, Brier, log-loss, ECE.
- :func:`expected_calibration_error` — equal-width-bin ECE.
- :func:`bootstrap_ci`              — non-parametric 2-sided CI for any metric.
- :func:`metrics_with_cis`          — headline metrics paired with CIs.

Design notes
------------
- Inputs are 1-D ``numpy`` arrays with ``y_true`` in ``{0, 1}`` and
  ``y_proba`` in ``[0, 1]``. Validation is at the boundary; downstream callers
  may assume well-formed inputs.
- ECE uses equal-width bins on ``y_proba`` (``n_bins=10`` by default), the
  convention in Guo et al. 2017. Equal-frequency is also defensible but less
  comparable across runs because bin edges move with the score distribution.
- Bootstrap CI uses paired resampling with replacement on ``(y_true, y_proba)``
  index pairs so the metric sees the same sampled rows for both arrays.
"""

from __future__ import annotations

from typing import Callable, Mapping

import numpy as np
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)


# --------------------------------------------------------------------------- #
# Validation                                                                   #
# --------------------------------------------------------------------------- #


def _check(y_true: np.ndarray, y_proba: np.ndarray) -> None:
    if y_true.shape != y_proba.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_proba.shape}")
    if y_true.ndim != 1:
        raise ValueError(f"expected 1-D arrays, got ndim={y_true.ndim}")
    if y_true.size == 0:
        raise ValueError("empty input")
    if not np.isin(y_true, (0, 1)).all():
        raise ValueError("y_true must contain only 0/1")
    if (y_proba < 0).any() or (y_proba > 1).any():
        raise ValueError("y_proba must lie in [0, 1]")


# --------------------------------------------------------------------------- #
# Calibration                                                                  #
# --------------------------------------------------------------------------- #


def expected_calibration_error(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Equal-width-bin Expected Calibration Error."""
    _check(y_true, y_proba)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(y_proba, edges[1:-1], right=False), 0, n_bins - 1)

    n = y_true.size
    ece = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        avg_conf = float(y_proba[mask].mean())
        avg_acc = float(y_true[mask].mean())
        ece += (count / n) * abs(avg_conf - avg_acc)
    return float(ece)


# --------------------------------------------------------------------------- #
# Headline metrics                                                             #
# --------------------------------------------------------------------------- #


def classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute the full suite of headline metrics.

    AUC is undefined with a single class; reports ``NaN`` rather than crashing.
    """
    _check(y_true, y_proba)

    y_pred = (y_proba >= threshold).astype(int)
    out: dict[str, float] = {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_proba)),
        "logloss": float(log_loss(y_true, y_proba, labels=[0, 1])),
        "ece": expected_calibration_error(y_true, y_proba, n_bins=n_bins),
    }
    out["auc"] = (
        float(roc_auc_score(y_true, y_proba))
        if len(np.unique(y_true)) == 2
        else float("nan")
    )
    return out


# --------------------------------------------------------------------------- #
# Bootstrap                                                                    #
# --------------------------------------------------------------------------- #


def bootstrap_ci(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Two-sided ``(1 - alpha)`` percentile bootstrap CI for ``metric``.

    Resamples that collapse to a single class are skipped — the returned CI
    is over valid resamples only.
    """
    _check(y_true, y_proba)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")

    rng = np.random.default_rng(seed)
    n = y_true.size
    samples: list[float] = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        try:
            samples.append(float(metric(y_true[idx], y_proba[idx])))
        except ValueError:
            continue
    if not samples:
        raise RuntimeError("all bootstrap resamples were invalid for this metric")

    arr = np.asarray(samples, dtype=float)
    return float(np.quantile(arr, alpha / 2)), float(np.quantile(arr, 1 - alpha / 2))


def metrics_with_cis(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    n_resamples: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
) -> Mapping[str, Mapping[str, float]]:
    """Headline metrics each paired with a percentile bootstrap CI."""
    point = classification_metrics(y_true, y_proba)
    estimators: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
        "auc": lambda t, p: float(roc_auc_score(t, p)),
        "f1": lambda t, p: float(f1_score(t, (p >= 0.5).astype(int), zero_division=0)),
        "brier": lambda t, p: float(brier_score_loss(t, p)),
        "logloss": lambda t, p: float(log_loss(t, p, labels=[0, 1])),
        "ece": lambda t, p: expected_calibration_error(t, p),
    }
    out: dict[str, dict[str, float]] = {}
    for name, fn in estimators.items():
        try:
            lo, hi = bootstrap_ci(
                y_true, y_proba, fn, n_resamples=n_resamples, alpha=alpha, seed=seed
            )
        except RuntimeError:
            lo, hi = float("nan"), float("nan")
        out[name] = {"point": point[name], "ci_lo": lo, "ci_hi": hi}
    return out
