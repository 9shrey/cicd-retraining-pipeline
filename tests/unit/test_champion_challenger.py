"""Unit tests for :mod:`src.promotion.champion_challenger`."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config.settings import ChallengerDeltas, GatesConfig
from src.promotion.champion_challenger import (
    PromotionDecision,
    decide_and_promote,
    rollback,
)
from src.promotion.registry import Registry, RegistryError


@pytest.fixture
def gates() -> GatesConfig:
    return GatesConfig(
        auc_min=0.80,
        f1_min=0.70,
        brier_max=0.20,
        calibration_ece_max=0.10,
        per_slice_auc_min=0.75,
    )


@pytest.fixture
def deltas() -> ChallengerDeltas:
    return ChallengerDeltas(auc=0.005, f1=0.005)


@pytest.fixture
def artifact(tmp_path: Path) -> Path:
    p = tmp_path / "model.joblib"
    p.write_bytes(b"fake-bytes")
    return p


@pytest.fixture
def registry(tmp_path: Path) -> Registry:
    return Registry(tmp_path / "registry", "income_model")


GOOD = {"auc": 0.86, "f1": 0.78, "brier": 0.13, "ece": 0.04}
WEAK = {"auc": 0.50, "f1": 0.45, "brier": 0.30, "ece": 0.20}


# --------------------------------------------------------------------------- #
# Promotion                                                                    #
# --------------------------------------------------------------------------- #


def test_first_ever_promotion_succeeds(
    registry: Registry,
    artifact: Path,
    gates: GatesConfig,
    deltas: ChallengerDeltas,
) -> None:
    decision = decide_and_promote(
        registry=registry,
        challenger_artifact=artifact,
        challenger_metrics=GOOD,
        gates_config=gates,
        challenger_deltas=deltas,
        per_slice_aucs={"A": 0.80, "B": 0.79},
    )
    assert decision.outcome == "promoted"
    assert decision.previous_champion is None
    assert decision.new_champion is not None
    assert registry.champion is not None
    assert registry.champion.version == decision.new_champion.version


def test_failed_gate_leaves_registry_untouched(
    registry: Registry,
    artifact: Path,
    gates: GatesConfig,
    deltas: ChallengerDeltas,
) -> None:
    decision = decide_and_promote(
        registry=registry,
        challenger_artifact=artifact,
        challenger_metrics=WEAK,
        gates_config=gates,
        challenger_deltas=deltas,
        per_slice_aucs={"A": 0.80},
    )
    assert decision.outcome == "rejected"
    assert decision.challenger_version is None
    assert registry.list_versions() == []


def test_promotion_archives_existing_champion(
    registry: Registry,
    artifact: Path,
    gates: GatesConfig,
    deltas: ChallengerDeltas,
) -> None:
    # Seed a champion directly via the registry so we can promote over it.
    seeded = registry.register(
        artifact, stage="champion", metrics={"auc": 0.83, "f1": 0.73}
    )
    decision = decide_and_promote(
        registry=registry,
        challenger_artifact=artifact,
        challenger_metrics=GOOD,
        gates_config=gates,
        challenger_deltas=deltas,
        per_slice_aucs={"A": 0.80, "B": 0.79},
    )
    assert decision.outcome == "promoted"
    assert decision.previous_champion is not None
    assert decision.previous_champion.version == seeded.version
    archived = [v for v in registry.list_versions() if v.stage == "archived"]
    assert seeded.version in {v.version for v in archived}


def test_existing_challenger_is_archived_before_new_register(
    registry: Registry,
    artifact: Path,
    gates: GatesConfig,
    deltas: ChallengerDeltas,
) -> None:
    stale = registry.register(artifact, stage="challenger")
    decision = decide_and_promote(
        registry=registry,
        challenger_artifact=artifact,
        challenger_metrics=GOOD,
        gates_config=gates,
        challenger_deltas=deltas,
        per_slice_aucs={"A": 0.80, "B": 0.79},
    )
    assert decision.outcome == "promoted"
    archived_versions = {v.version for v in registry.list_versions() if v.stage == "archived"}
    assert stale.version in archived_versions


def test_challenger_must_beat_champion(
    registry: Registry,
    artifact: Path,
    gates: GatesConfig,
    deltas: ChallengerDeltas,
) -> None:
    """Challenger that is barely worse than champion must be rejected."""
    registry.register(
        artifact, stage="champion", metrics={"auc": 0.87, "f1": 0.79}
    )
    weaker_than_champion = {"auc": 0.86, "f1": 0.78, "brier": 0.13, "ece": 0.04}
    decision = decide_and_promote(
        registry=registry,
        challenger_artifact=artifact,
        challenger_metrics=weaker_than_champion,
        gates_config=gates,
        challenger_deltas=deltas,
        per_slice_aucs={"A": 0.80, "B": 0.79},
    )
    assert decision.outcome == "rejected"
    assert any("auc" in r for r in decision.gate_result.reasons)


# --------------------------------------------------------------------------- #
# Rollback                                                                     #
# --------------------------------------------------------------------------- #


def test_rollback_to_most_recent_archived(
    registry: Registry,
    artifact: Path,
    gates: GatesConfig,
    deltas: ChallengerDeltas,
) -> None:
    # Promote two challengers in succession so we have one archived champion.
    decide_and_promote(
        registry=registry,
        challenger_artifact=artifact,
        challenger_metrics={"auc": 0.83, "f1": 0.74, "brier": 0.15, "ece": 0.04},
        gates_config=gates,
        challenger_deltas=deltas,
        per_slice_aucs={"A": 0.80, "B": 0.79},
    )
    decide_and_promote(
        registry=registry,
        challenger_artifact=artifact,
        challenger_metrics=GOOD,
        gates_config=gates,
        challenger_deltas=deltas,
        per_slice_aucs={"A": 0.80, "B": 0.79},
    )
    assert registry.champion is not None
    current_v = registry.champion.version

    decision = rollback(registry)
    assert decision.outcome == "rolled_back"
    assert registry.champion is not None
    assert registry.champion.version != current_v
    # Old champion is now archived.
    archived = {v.version for v in registry.list_versions() if v.stage == "archived"}
    assert current_v in archived


def test_rollback_with_no_archived_raises(registry: Registry) -> None:
    with pytest.raises(RegistryError, match="no archived"):
        rollback(registry)


def test_rollback_to_specific_version(
    registry: Registry,
    artifact: Path,
) -> None:
    v1 = registry.register(artifact, stage="archived", metrics={"auc": 0.81})
    v2 = registry.register(artifact, stage="champion", metrics={"auc": 0.86})

    decision = rollback(registry, to_version=v1.version)
    assert decision.outcome == "rolled_back"
    assert registry.champion is not None
    assert registry.champion.version == v1.version
    archived = {v.version for v in registry.list_versions() if v.stage == "archived"}
    assert v2.version in archived


def test_rollback_unknown_version_raises(registry: Registry, artifact: Path) -> None:
    registry.register(artifact, stage="archived")
    with pytest.raises(RegistryError, match="not archived"):
        rollback(registry, to_version=999)


def test_promotion_decision_is_frozen() -> None:
    from src.evaluation.gates import GateResult

    d = PromotionDecision(outcome="rejected", gate_result=GateResult(passed=False))
    with pytest.raises(AttributeError):
        d.outcome = "promoted"  # type: ignore[misc]
