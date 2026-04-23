"""Evaluation package: metrics, slices, and pass/fail gates."""

from src.evaluation.gates import (
    GateResult,
    apply_gates,
    compare_to_champion,
    evaluate_promotion,
)
from src.evaluation.metrics import (
    bootstrap_ci,
    classification_metrics,
    expected_calibration_error,
    metrics_with_cis,
)
from src.evaluation.slices import fairness_summary, per_slice_metrics

__all__ = [
    "GateResult",
    "apply_gates",
    "bootstrap_ci",
    "classification_metrics",
    "compare_to_champion",
    "evaluate_promotion",
    "expected_calibration_error",
    "fairness_summary",
    "metrics_with_cis",
    "per_slice_metrics",
]

