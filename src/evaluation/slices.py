"""Per-slice evaluation over protected attributes.

Public surface
--------------
- :func:`per_slice_metrics`   — headline metrics for every value of every
  protected attribute.
- :func:`fairness_summary`    — min/max/spread of per-slice AUC plus
  demographic-parity and equalised-odds deltas.

Design notes
------------
- Slices smaller than ``min_slice_size`` are reported with ``status="skipped"``
  rather than dropped silently. Tiny slices have noisy metrics; gating on them
  causes flapping promotions.
- Demographic parity = max minus min positive-prediction rate across slices.
  Equalised odds = max minus min of (TPR, FPR) across slices, taking the
  larger of the two gaps. Both are 0 in the perfectly-fair case.
- Decision threshold for rate-based fairness is 0.5 by default; callers should
  thread their production threshold through.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from src.evaluation.metrics import classification_metrics


# --------------------------------------------------------------------------- #
# Per-slice metrics                                                            #
# --------------------------------------------------------------------------- #


def per_slice_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    slice_values: pd.Series,
    *,
    min_slice_size: int = 30,
) -> dict[str, dict[str, float | str | int]]:
    """Compute headline metrics for each unique value of ``slice_values``.

    Returns a mapping ``{slice_value: {metric: value, ..., n: count, status: ok|skipped}}``.
    """
    if len(y_true) != len(y_proba) or len(y_true) != len(slice_values):
        raise ValueError("y_true, y_proba, slice_values must be the same length")

    out: dict[str, dict[str, float | str | int]] = {}
    values = pd.Series(slice_values).reset_index(drop=True)
    yt = np.asarray(y_true)
    yp = np.asarray(y_proba)

    for value in sorted(values.dropna().unique(), key=str):
        mask = (values == value).to_numpy()
        n = int(mask.sum())
        record: dict[str, float | str | int] = {"n": n}
        if n < min_slice_size:
            record["status"] = "skipped"
            out[str(value)] = record
            continue
        try:
            metrics = classification_metrics(yt[mask], yp[mask])
        except ValueError as exc:
            record["status"] = f"error: {exc}"
            out[str(value)] = record
            continue
        record.update(metrics)
        record["status"] = "ok"
        out[str(value)] = record
    return out


# --------------------------------------------------------------------------- #
# Fairness deltas                                                              #
# --------------------------------------------------------------------------- #


def _rates(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Return (positive-rate, TPR, FPR). NaN if undefined."""
    pos_rate = float(y_pred.mean()) if y_pred.size else float("nan")

    pos_mask = y_true == 1
    neg_mask = y_true == 0
    tpr = float(y_pred[pos_mask].mean()) if pos_mask.any() else float("nan")
    fpr = float(y_pred[neg_mask].mean()) if neg_mask.any() else float("nan")
    return pos_rate, tpr, fpr


def fairness_summary(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    slice_values: pd.Series,
    *,
    threshold: float = 0.5,
    min_slice_size: int = 30,
) -> Mapping[str, float | dict[str, float]]:
    """Aggregate fairness signals across slices.

    Returns
    -------
    dict with keys
      - ``auc_min``, ``auc_max``, ``auc_spread`` — across slices with status=ok.
      - ``demographic_parity_delta``  — max - min positive-prediction rate.
      - ``equalised_odds_delta``      — max gap of (TPR-spread, FPR-spread).
      - ``per_slice``                 — full per-slice metric dict.
    """
    per_slice = per_slice_metrics(
        y_true, y_proba, slice_values, min_slice_size=min_slice_size
    )

    aucs = [
        float(rec["auc"])  # type: ignore[arg-type]
        for rec in per_slice.values()
        if rec.get("status") == "ok" and not np.isnan(float(rec.get("auc", float("nan"))))
    ]
    auc_min = float(min(aucs)) if aucs else float("nan")
    auc_max = float(max(aucs)) if aucs else float("nan")

    yt = np.asarray(y_true)
    yp = np.asarray(y_proba)
    y_pred = (yp >= threshold).astype(int)
    values = pd.Series(slice_values).reset_index(drop=True)

    pos_rates: list[float] = []
    tprs: list[float] = []
    fprs: list[float] = []
    for value in sorted(values.dropna().unique(), key=str):
        mask = (values == value).to_numpy()
        if int(mask.sum()) < min_slice_size:
            continue
        pr, tpr, fpr = _rates(yt[mask], y_pred[mask])
        if not np.isnan(pr):
            pos_rates.append(pr)
        if not np.isnan(tpr):
            tprs.append(tpr)
        if not np.isnan(fpr):
            fprs.append(fpr)

    def _spread(xs: list[float]) -> float:
        return float(max(xs) - min(xs)) if len(xs) >= 2 else float("nan")

    tpr_spread = _spread(tprs)
    fpr_spread = _spread(fprs)
    if np.isnan(tpr_spread) and np.isnan(fpr_spread):
        eo = float("nan")
    else:
        eo = float(np.nanmax([tpr_spread, fpr_spread]))

    return {
        "auc_min": auc_min,
        "auc_max": auc_max,
        "auc_spread": float(auc_max - auc_min) if aucs else float("nan"),
        "demographic_parity_delta": _spread(pos_rates),
        "equalised_odds_delta": eo,
        "per_slice": per_slice,
    }
