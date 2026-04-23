"""Kolmogorov–Smirnov 2-sample drift test.

KS measures the maximum vertical distance between two empirical CDFs:

    D = sup_x | F_ref(x) − F_cur(x) |

Under H0 (same distribution) the sampling distribution of ``D`` is known, so
``scipy.stats.ks_2samp`` gives us a p-value directly. We reject H0 (declare
drift) when ``p_value < p_threshold``.

Why include KS alongside PSI/JSD
--------------------------------
- PSI/JSD are distributional *distances*. KS is a *statistical test* with a
  calibrated false-positive rate. It's the right tool when we want a
  significance-based trigger that adapts to sample size.
- KS is sensitive to **shape** shifts (tails, mixing) that integrated-mass
  metrics can miss.
- KS requires a total order → numeric features only. Categorical features
  should be handled by PSI/JSD with the ``categorical`` strategy.

This module is pure: no I/O, no logging.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from src.drift._binning import ArrayLike, to_numpy_1d

__all__ = ["KSResult", "ks_test"]


@dataclass(frozen=True)
class KSResult:
    """Result of a single 2-sample KS test."""

    statistic: float
    """Supremum distance between the two empirical CDFs (in ``[0, 1]``)."""

    p_value: float
    """Asymptotic two-sided p-value under H0 (same distribution)."""

    n_ref: int
    n_cur: int
    p_threshold: float
    drifted: bool = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "drifted", self.p_value < self.p_threshold)


def ks_test(
    reference: ArrayLike,
    current: ArrayLike,
    *,
    p_threshold: float = 0.01,
) -> KSResult:
    """Two-sample Kolmogorov–Smirnov test for drift.

    Parameters
    ----------
    reference, current
        1-D numeric arrays / Series. NaNs are dropped.
    p_threshold
        Reject H0 (declare drift) when ``p_value < p_threshold``. Default
        matches ``params.yaml``.

    Returns
    -------
    KSResult

    Raises
    ------
    ValueError
        Empty inputs, non-numeric dtype, or ``p_threshold`` outside ``(0, 1)``.
    """
    if not 0.0 < p_threshold < 1.0:
        raise ValueError(f"`p_threshold` must be in (0, 1), got {p_threshold}")

    ref = to_numpy_1d(reference)
    cur = to_numpy_1d(current)
    if ref.size == 0:
        raise ValueError("`reference` is empty after NaN removal")
    if cur.size == 0:
        raise ValueError("`current` is empty after NaN removal")
    if ref.dtype.kind not in ("f", "i", "u") or cur.dtype.kind not in ("f", "i", "u"):
        raise ValueError(
            "KS test requires numeric inputs; use PSI/JSD with "
            "strategy='categorical' for categorical features"
        )

    # ``method="asymp"`` keeps this O(n log n) and deterministic; the exact
    # method is O(n²) and overkill at production sample sizes.
    result = stats.ks_2samp(
        ref.astype(np.float64, copy=False),
        cur.astype(np.float64, copy=False),
        alternative="two-sided",
        method="asymp",
    )

    return KSResult(
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        n_ref=int(ref.size),
        n_cur=int(cur.size),
        p_threshold=p_threshold,
    )
