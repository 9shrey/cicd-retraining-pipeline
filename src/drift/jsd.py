"""Jensen–Shannon divergence for drift detection.

JSD is a **symmetric, bounded** alternative to PSI/KL:

    M(x)  = (P(x) + Q(x)) / 2
    JSD(P‖Q) = ½·KL(P‖M) + ½·KL(Q‖M)

With logarithm base 2, JSD is bounded in ``[0, 1]``. Unlike KL, JSD is defined
when one distribution puts zero mass on a bin where the other doesn't (``M``
always has positive mass there), so no smoothing is required — the terms with
``P(x) = 0`` or ``Q(x) = 0`` contribute 0 to the sum by convention
(``0·log 0 ≡ 0``).

This module shares its binning primitives with :mod:`src.drift.psi` via
:mod:`src.drift._binning` so the two metrics are always compared on the same
partition of the feature space. Note that numeric strategies (``quantile``,
``uniform``) are **reference-anchored** (edges come from the reference's
quantiles / min–max). JSD's mathematical symmetry therefore holds only when
the binning itself is symmetric — i.e. the ``categorical`` strategy, which
uses the union of observed categories. This trade-off is intentional:
reference-anchored binning is what lets drift be measured against a fixed
baseline rather than a moving target.

Interpretation (rule-of-thumb, calibrate per-dataset):

    JSD < 0.05        → stable
    0.05 ≤ JSD < 0.10 → mild shift; investigate
    JSD ≥ 0.10        → significant shift
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from src.drift._binning import ArrayLike, BinStrategy, compute_proportions

__all__ = ["JSDResult", "jsd"]


@dataclass(frozen=True)
class JSDResult:
    """Result of a single JSD computation."""

    jsd: float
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
        object.__setattr__(self, "drifted", self.jsd >= self.threshold)


def _kl_term(p: npt.NDArray[np.float64], m: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Per-bin contribution to ``KL(p ‖ m)`` with the convention ``0·log 0 ≡ 0``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(p > 0.0, p / m, 1.0)  # log(1)=0 where p==0
        return np.where(p > 0.0, p * np.log2(ratio), 0.0)


def jsd(
    reference: ArrayLike,
    current: ArrayLike,
    *,
    bins: int = 10,
    strategy: BinStrategy | None = None,
    threshold: float = 0.1,
) -> JSDResult:
    """Compute the Jensen–Shannon divergence between two distributions.

    Uses ``log base 2`` so the returned value is bounded in ``[0, 1]``.

    Parameters
    ----------
    reference, current
        1-D arrays / Series. NaNs are dropped.
    bins
        Target numeric bins (ignored for ``categorical``).
    strategy
        ``"quantile"``, ``"uniform"``, ``"categorical"``, or ``None`` for auto.
    threshold
        Threshold used to populate :attr:`JSDResult.drifted`.

    Returns
    -------
    JSDResult

    Raises
    ------
    ValueError
        Empty inputs, ``bins < 2``, or strategy/dtype mismatch.
    """
    if bins < 2:
        raise ValueError(f"`bins` must be >= 2, got {bins}")

    resolved, labels, ref_props, cur_props, n_ref, n_cur = compute_proportions(
        reference, current, bins=bins, strategy=strategy
    )

    p = ref_props.astype(np.float64, copy=False)
    q = cur_props.astype(np.float64, copy=False)
    m = 0.5 * (p + q)

    contributions = 0.5 * _kl_term(p, m) + 0.5 * _kl_term(q, m)
    # Clamp tiny negative FP noise (JSD is provably non-negative).
    total = float(max(0.0, contributions.sum()))

    return JSDResult(
        jsd=total,
        per_bin=contributions.tolist(),
        bin_labels=labels,
        ref_proportions=p.tolist(),
        cur_proportions=q.tolist(),
        n_ref=n_ref,
        n_cur=n_cur,
        strategy=resolved,
        threshold=threshold,
    )
