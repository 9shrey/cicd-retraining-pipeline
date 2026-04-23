"""Shadow deployment — mirror traffic to a candidate without user impact.

The :class:`ShadowEvaluator` runs both the live ``champion`` and a candidate
``challenger`` on the same input batch and compares their outputs. The
return value is always the champion's prediction; the comparison is
collected for later analysis.

Comparison signals
------------------
- ``n``                — sample count.
- ``agreement_rate``   — fraction of records where both models pick the same
  label at the configured threshold (default 0.5).
- ``mean_abs_proba_diff`` — mean absolute difference of the two probability
  vectors. Cheap, stable, threshold-free.
- ``challenger_mean``  — sanity-check of the challenger's average score.

A challenger is considered "shadow-passing" when both:

- ``agreement_rate >= min_agreement``  (default 0.95), and
- ``mean_abs_proba_diff <= max_proba_diff`` (default 0.10).

Thresholds are deliberately generous; gating happens in
:mod:`src.deployment.canary`. Shadow exists to *catch catastrophic
regressions* (e.g. all-zero predictions, swapped labels) before any user
sees the new model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class ShadowResult:
    """Outcome of one shadow batch comparison."""

    n: int
    agreement_rate: float
    mean_abs_proba_diff: float
    champion_mean: float
    challenger_mean: float
    passed: bool
    reasons: tuple[str, ...] = ()


class ShadowEvaluator:
    """Run champion + challenger side-by-side; return the champion's output."""

    def __init__(
        self,
        champion: Any,
        challenger: Any,
        *,
        threshold: float = 0.5,
        min_agreement: float = 0.95,
        max_proba_diff: float = 0.10,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        if not 0.0 <= min_agreement <= 1.0:
            raise ValueError("min_agreement must be in [0, 1]")
        if max_proba_diff < 0.0:
            raise ValueError("max_proba_diff must be >= 0")
        self._champion = champion
        self._challenger = challenger
        self._threshold = float(threshold)
        self._min_agreement = float(min_agreement)
        self._max_proba_diff = float(max_proba_diff)

    # ----- inference ----------------------------------------------------- #

    def predict(self, X: Any) -> tuple[np.ndarray, ShadowResult]:
        """Score ``X`` with both models. Returns ``(champion_proba, comparison)``."""
        champ_proba = np.asarray(self._champion.predict_proba(X))[:, 1]
        chal_proba = np.asarray(self._challenger.predict_proba(X))[:, 1]
        if champ_proba.shape != chal_proba.shape:
            raise ValueError(
                f"shape mismatch champion={champ_proba.shape} "
                f"challenger={chal_proba.shape}"
            )

        comparison = self._compare(champ_proba, chal_proba)
        return champ_proba, comparison

    # ----- analysis ------------------------------------------------------ #

    def _compare(self, champ: np.ndarray, chal: np.ndarray) -> ShadowResult:
        n = int(champ.size)
        if n == 0:
            return ShadowResult(
                n=0,
                agreement_rate=float("nan"),
                mean_abs_proba_diff=float("nan"),
                champion_mean=float("nan"),
                challenger_mean=float("nan"),
                passed=False,
                reasons=("empty batch",),
            )

        champ_label = (champ >= self._threshold).astype(int)
        chal_label = (chal >= self._threshold).astype(int)
        agreement = float((champ_label == chal_label).mean())
        diff = float(np.abs(champ - chal).mean())

        reasons: list[str] = []
        if agreement < self._min_agreement:
            reasons.append(
                f"agreement_rate={agreement:.4f} < min {self._min_agreement:.4f}"
            )
        if diff > self._max_proba_diff:
            reasons.append(
                f"mean_abs_proba_diff={diff:.4f} > max {self._max_proba_diff:.4f}"
            )

        return ShadowResult(
            n=n,
            agreement_rate=agreement,
            mean_abs_proba_diff=diff,
            champion_mean=float(champ.mean()),
            challenger_mean=float(chal.mean()),
            passed=not reasons,
            reasons=tuple(reasons),
        )

