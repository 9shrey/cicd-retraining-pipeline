"""Population Stability Index (PSI) for drift detection.

PSI compares two distributions (reference vs current) by binning both onto a
common scheme derived from the *reference* distribution and summing the
relative-entropy-like contribution of each bin:

    PSI = Σ_i (p_curr_i − p_ref_i) · ln(p_curr_i / p_ref_i)

Conventional interpretation thresholds (industry-standard, configurable upstream):

    PSI < 0.10        → no significant shift
    0.10 ≤ PSI < 0.25 → moderate shift; investigate
    PSI ≥ 0.25        → significant shift; retrain

This module is **pure**: no I/O, no logging side-effects. All policy
(threshold, smoothing constant, strategy) is injected by the caller.

Design notes (defensible in interview):

1. Bin edges are computed on the *reference* distribution and then frozen.
   The current distribution is bucketed into those frozen edges so the
   comparison measures change *relative to* the reference, not a moving target.
2. The outer edges are extended to ±∞ so out-of-range values in the current
   distribution are captured rather than silently dropped — out-of-range
   values are themselves a drift signal.
3. Empty bins are smoothed with `eps` (default 1e-6) to keep PSI finite.
   Smoothing is applied symmetrically to both distributions.
4. Categorical features use the union of observed categories; new categories
   in `current` therefore contribute to drift, which is the desired behaviour.
5. Per-bin contributions are returned so downstream tooling can explain
   *which* bins drove the drift signal.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from src.drift._binning import ArrayLike, BinStrategy, compute_proportions

__all__ = ["ArrayLike", "BinStrategy", "PSIResult", "psi"]


@dataclass(frozen=True)
class PSIResult:
    """Result of a single PSI computation."""

    psi: float
    per_bin: list[float]
    bin_labels: list[str]
    ref_proportions: list[float]
    cur_proportions: list[float]
    n_ref: int
    n_cur: int
    strategy: BinStrategy
    threshold: float
    drifted: bool = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "drifted", self.psi >= self.threshold)


def _smooth(p: npt.NDArray[np.float64], eps: float) -> npt.NDArray[np.float64]:
    """Replace zeros with ``eps`` and renormalise to sum to 1."""
    smoothed = np.where(p <= 0.0, eps, p)
    return smoothed / smoothed.sum()


def psi(
    reference: ArrayLike,
    current: ArrayLike,
    *,
    bins: int = 10,
    strategy: BinStrategy | None = None,
    eps: float = 1e-6,
    threshold: float = 0.2,
) -> PSIResult:
    """Compute the Population Stability Index between two distributions.

    Parameters
    ----------
    reference, current
        1-D arrays / Series. NaNs are dropped before computation.
    bins
        Target numeric bins (ignored for ``categorical``). Effective count may
        be lower if the reference has fewer unique values.
    strategy
        ``"quantile"`` (default numeric), ``"uniform"``, or ``"categorical"``.
        ``None`` auto-picks by dtype.
    eps
        Smoothing constant applied to zero proportions.
    threshold
        Threshold used to populate ``PSIResult.drifted``.

    Returns
    -------
    PSIResult

    Raises
    ------
    ValueError
        Empty inputs, ``bins < 2``, ``eps <= 0``, or strategy/dtype mismatch.
    """
    if bins < 2:
        raise ValueError(f"`bins` must be >= 2, got {bins}")
    if eps <= 0.0:
        raise ValueError(f"`eps` must be > 0, got {eps}")

    resolved, labels, ref_props, cur_props, n_ref, n_cur = compute_proportions(
        reference, current, bins=bins, strategy=strategy
    )

    ref_smoothed = _smooth(ref_props, eps)
    cur_smoothed = _smooth(cur_props, eps)
    contributions = (cur_smoothed - ref_smoothed) * np.log(cur_smoothed / ref_smoothed)
    total_psi = float(contributions.sum())

    return PSIResult(
        psi=total_psi,
        per_bin=contributions.tolist(),
        bin_labels=labels,
        ref_proportions=ref_smoothed.tolist(),
        cur_proportions=cur_smoothed.tolist(),
        n_ref=n_ref,
        n_cur=n_cur,
        strategy=resolved,
        threshold=threshold,
    )

    contributions = (cur_smoothed - ref_smoothed) * np.log(cur_smoothed / ref_smoothed)
    total_psi = float(contributions.sum())

    return PSIResult(
        psi=total_psi,
        per_bin=contributions.tolist(),
        bin_labels=labels,
        ref_proportions=ref_smoothed.tolist(),
        cur_proportions=cur_smoothed.tolist(),
        n_ref=int(ref.size),
        n_cur=int(cur.size),
        strategy=resolved,
        threshold=threshold,
    )