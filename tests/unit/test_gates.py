"""Unit tests for :mod:`src.evaluation.gates`."""

from __future__ import annotations

import math

import pytest

from src.config.settings import ChallengerDeltas, GatesConfig
from src.evaluation.gates import (
    apply_gates,
    compare_to_champion,
    evaluate_promotion,
)


@pytest.fixture
def gates() -> GatesConfig:
    return GatesConfig(
        auc_min=0.82,
        f1_min=0.70,
        brier_max=0.18,
        calibration_ece_max=0.05,
        per_slice_auc_min=0.78,
    )


@pytest.fixture
def deltas() -> ChallengerDeltas:
    return ChallengerDeltas(auc=0.005, f1=0.005)


# --------------------------------------------------------------------------- #
# Absolute gates                                                               #
# --------------------------------------------------------------------------- #


def test_apply_gates_passes_when_all_metrics_clear(gates: GatesConfig) -> None:
    metrics = {"auc": 0.85, "f1": 0.75, "brier": 0.15, "ece": 0.03}
    result = apply_gates(metrics, gates, per_slice_aucs={"A": 0.80, "B": 0.79})
    assert result.passed is True
    assert result.reasons == ()


def test_apply_gates_fails_on_low_auc(gates: GatesConfig) -> None:
    metrics = {"auc": 0.50, "f1": 0.75, "brier": 0.15, "ece": 0.03}
    result = apply_gates(metrics, gates, per_slice_aucs={"A": 0.80})
    assert result.passed is False
    assert any("auc=" in r for r in result.reasons)


def test_apply_gates_fails_on_high_brier(gates: GatesConfig) -> None:
    metrics = {"auc": 0.85, "f1": 0.75, "brier": 0.50, "ece": 0.03}
    result = apply_gates(metrics, gates, per_slice_aucs={"A": 0.80})
    assert result.passed is False
    assert any("brier" in r for r in result.reasons)


def test_apply_gates_fails_on_low_per_slice_auc(gates: GatesConfig) -> None:
    metrics = {"auc": 0.85, "f1": 0.75, "brier": 0.15, "ece": 0.03}
    result = apply_gates(metrics, gates, per_slice_aucs={"A": 0.80, "B": 0.50})
    assert result.passed is False
    assert any("per_slice_auc[B]" in r for r in result.reasons)


def test_apply_gates_fails_on_nan_metric(gates: GatesConfig) -> None:
    metrics = {"auc": float("nan"), "f1": 0.75, "brier": 0.15, "ece": 0.03}
    result = apply_gates(metrics, gates, per_slice_aucs={"A": 0.80})
    assert result.passed is False
    assert any("auc unavailable" in r for r in result.reasons)


def test_per_slice_aucs_none_records_reason_but_doesnt_pass_silently(
    gates: GatesConfig,
) -> None:
    metrics = {"auc": 0.85, "f1": 0.75, "brier": 0.15, "ece": 0.03}
    result = apply_gates(metrics, gates, per_slice_aucs=None)
    # Pure absolute gate sees this as a soft skip → reason recorded.
    assert result.passed is False
    assert any("per_slice_auc not provided" in r for r in result.reasons)


# --------------------------------------------------------------------------- #
# Champion / challenger                                                        #
# --------------------------------------------------------------------------- #


def test_first_promotion_no_champion(deltas: ChallengerDeltas) -> None:
    result = compare_to_champion({"auc": 0.85, "f1": 0.75}, None, deltas)
    assert result.passed is True


def test_challenger_must_beat_champion_by_delta(deltas: ChallengerDeltas) -> None:
    champion = {"auc": 0.84, "f1": 0.74}
    challenger = {"auc": 0.842, "f1": 0.745}  # only +0.002, +0.005
    result = compare_to_champion(challenger, champion, deltas)
    assert result.passed is False
    assert any("auc" in r for r in result.reasons)


def test_challenger_clearly_beats_champion(deltas: ChallengerDeltas) -> None:
    champion = {"auc": 0.80, "f1": 0.70}
    challenger = {"auc": 0.85, "f1": 0.76}
    result = compare_to_champion(challenger, champion, deltas)
    assert result.passed is True
    assert math.isclose(result.details["delta_auc"], 0.05, rel_tol=1e-6)


def test_compare_handles_nan_metrics(deltas: ChallengerDeltas) -> None:
    champion = {"auc": float("nan"), "f1": 0.7}
    challenger = {"auc": 0.85, "f1": 0.76}
    result = compare_to_champion(challenger, champion, deltas)
    assert result.passed is False
    assert any("cannot compare" in r for r in result.reasons)


# --------------------------------------------------------------------------- #
# Combined entrypoint                                                          #
# --------------------------------------------------------------------------- #


def test_evaluate_promotion_happy_path(
    gates: GatesConfig, deltas: ChallengerDeltas
) -> None:
    challenger = {"auc": 0.86, "f1": 0.77, "brier": 0.14, "ece": 0.03}
    champion = {"auc": 0.83, "f1": 0.72}
    result = evaluate_promotion(
        challenger_metrics=challenger,
        gates_config=gates,
        challenger_deltas=deltas,
        champion_metrics=champion,
        per_slice_aucs={"A": 0.81, "B": 0.80},
    )
    assert result.passed is True


def test_evaluate_promotion_fails_when_either_tier_fails(
    gates: GatesConfig, deltas: ChallengerDeltas
) -> None:
    challenger = {"auc": 0.83, "f1": 0.72, "brier": 0.14, "ece": 0.03}
    champion = {"auc": 0.83, "f1": 0.72}  # challenger ties → fails delta gate
    result = evaluate_promotion(
        challenger_metrics=challenger,
        gates_config=gates,
        challenger_deltas=deltas,
        champion_metrics=champion,
        per_slice_aucs={"A": 0.80},
    )
    assert result.passed is False
    assert any("auc" in r for r in result.reasons)


def test_info_only_reasons_do_not_block_promotion(
    gates: GatesConfig, deltas: ChallengerDeltas
) -> None:
    """No champion + per_slice provided → only informational reasons → pass."""
    challenger = {"auc": 0.86, "f1": 0.77, "brier": 0.14, "ece": 0.03}
    result = evaluate_promotion(
        challenger_metrics=challenger,
        gates_config=gates,
        challenger_deltas=deltas,
        champion_metrics=None,
        per_slice_aucs={"A": 0.81, "B": 0.80},
    )
    assert result.passed is True
    assert any("no champion" in r for r in result.reasons)
