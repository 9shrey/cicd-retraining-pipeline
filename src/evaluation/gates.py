"""Promotion gates: pass/fail logic with explainable reasons.

Public surface
--------------
- :class:`GateResult`     — frozen ``(passed, reasons, details)`` triple.
- :func:`apply_gates`     — absolute thresholds from :class:`GatesConfig`.
- :func:`compare_to_champion` — challenger-must-beat-champion deltas from
  :class:`ChallengerDeltas`.
- :func:`evaluate_promotion`  — runs both and returns a single combined result.

Design notes
------------
- Every gate failure produces a human-readable string in ``reasons``. This is
  what gets pasted into the PR / Slack notification, so phrasing matters.
- A gate that cannot be evaluated (NaN metric, missing slice) is **failed**,
  not silently passed. Bias toward refusing to promote when uncertain.
- Champion comparison is opt-in: passing ``champion=None`` skips it (first
  ever model has no champion to beat).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

from src.config.settings import ChallengerDeltas, GatesConfig


@dataclass(frozen=True, slots=True)
class GateResult:
    """Outcome of a gate evaluation."""

    passed: bool
    reasons: tuple[str, ...] = ()
    details: Mapping[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


def _is_finite(x: float) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def _check_min(name: str, value: float, threshold: float) -> str | None:
    if not _is_finite(value):
        return f"{name} unavailable (got {value!r}); refusing to promote"
    if value < threshold:
        return f"{name}={value:.4f} below minimum {threshold:.4f}"
    return None


def _check_max(name: str, value: float, threshold: float) -> str | None:
    if not _is_finite(value):
        return f"{name} unavailable (got {value!r}); refusing to promote"
    if value > threshold:
        return f"{name}={value:.4f} above maximum {threshold:.4f}"
    return None


# --------------------------------------------------------------------------- #
# Absolute threshold gates                                                     #
# --------------------------------------------------------------------------- #


def apply_gates(
    metrics: Mapping[str, float],
    config: GatesConfig,
    *,
    per_slice_aucs: Mapping[str, float] | None = None,
) -> GateResult:
    """Evaluate absolute pass/fail thresholds.

    ``per_slice_aucs`` maps slice value to AUC (e.g.
    ``{"Male": 0.84, "Female": 0.80}``). When ``None``, the per-slice gate is
    skipped with a recorded reason but does not fail the run on its own.
    """
    reasons: list[str] = []
    details: dict[str, float] = {}

    for name, threshold, kind in (
        ("auc", config.auc_min, "min"),
        ("f1", config.f1_min, "min"),
        ("brier", config.brier_max, "max"),
        ("ece", config.calibration_ece_max, "max"),
    ):
        value = float(metrics.get(name, float("nan")))
        details[name] = value
        check = _check_min(name, value, threshold) if kind == "min" else _check_max(
            name, value, threshold
        )
        if check is not None:
            reasons.append(check)

    if per_slice_aucs is None:
        reasons.append("per_slice_auc not provided; skipping fairness gate")
    else:
        for slice_value, auc in per_slice_aucs.items():
            check = _check_min(
                f"per_slice_auc[{slice_value}]", float(auc), config.per_slice_auc_min
            )
            if check is not None:
                reasons.append(check)

    return GateResult(passed=not reasons, reasons=tuple(reasons), details=details)


# --------------------------------------------------------------------------- #
# Champion / challenger                                                        #
# --------------------------------------------------------------------------- #


def compare_to_champion(
    challenger: Mapping[str, float],
    champion: Mapping[str, float] | None,
    deltas: ChallengerDeltas,
) -> GateResult:
    """Require ``challenger`` to beat ``champion`` by the configured deltas.

    Beats = ``challenger >= champion + delta`` for every gated metric.
    When ``champion`` is ``None`` (first promotion), passes unconditionally.
    """
    if champion is None:
        return GateResult(passed=True, reasons=("no champion to compare against",))

    reasons: list[str] = []
    details: dict[str, float] = {}
    for name, required_delta in (("auc", deltas.auc), ("f1", deltas.f1)):
        ch = float(challenger.get(name, float("nan")))
        cp = float(champion.get(name, float("nan")))
        details[f"challenger_{name}"] = ch
        details[f"champion_{name}"] = cp
        if not (_is_finite(ch) and _is_finite(cp)):
            reasons.append(
                f"{name}: cannot compare (challenger={ch!r}, champion={cp!r})"
            )
            continue
        actual = ch - cp
        details[f"delta_{name}"] = actual
        if actual < required_delta:
            reasons.append(
                f"{name}: challenger {ch:.4f} - champion {cp:.4f} = {actual:+.4f}"
                f" < required {required_delta:+.4f}"
            )
    return GateResult(passed=not reasons, reasons=tuple(reasons), details=details)


# --------------------------------------------------------------------------- #
# Combined entrypoint                                                          #
# --------------------------------------------------------------------------- #


def evaluate_promotion(
    *,
    challenger_metrics: Mapping[str, float],
    gates_config: GatesConfig,
    challenger_deltas: ChallengerDeltas,
    champion_metrics: Mapping[str, float] | None = None,
    per_slice_aucs: Mapping[str, float] | None = None,
) -> GateResult:
    """Run absolute and relative gates; aggregate the result.

    A single failure in either tier flips ``passed`` to ``False``. All reasons
    from both tiers are concatenated so the notification explains every issue.
    """
    absolute = apply_gates(challenger_metrics, gates_config, per_slice_aucs=per_slice_aucs)
    relative = compare_to_champion(challenger_metrics, champion_metrics, challenger_deltas)

    reasons: list[str] = []
    # Filter informational "skipped fairness gate" / "no champion" reasons out
    # of the failure path while still surfacing them.
    info_prefixes = ("per_slice_auc not provided", "no champion to compare")
    for r in (*absolute.reasons, *relative.reasons):
        reasons.append(r)

    blocking = [r for r in reasons if not r.startswith(info_prefixes)]
    return GateResult(
        passed=not blocking,
        reasons=tuple(reasons),
        details={**absolute.details, **relative.details},
    )
