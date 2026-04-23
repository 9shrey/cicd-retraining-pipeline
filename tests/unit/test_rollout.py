"""Unit tests for :mod:`src.deployment.rollout`."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

import pytest

from src.config.settings import DeploymentConfig, RollbackConfig
from src.deployment.rollout import RolloutResult, run_rollout
from src.deployment.shadow import ShadowResult
from src.promotion.registry import Registry


def _config() -> DeploymentConfig:
    return DeploymentConfig(
        shadow_duration_minutes=5,
        canary_traffic_percent=(5, 25, 50, 100),
        canary_step_minutes=1,
        rollback_on=RollbackConfig(error_rate_pct=1.0, latency_p99_ms=250.0),
    )


class _ScriptedMetrics:
    def __init__(self, samples: Iterable[tuple[float, float]]) -> None:
        self._iter: Iterator[tuple[float, float]] = iter(samples)

    def sample(self, *, percent: int) -> tuple[float, float]:
        return next(self._iter)


def _ok_shadow() -> ShadowResult:
    return ShadowResult(
        n=100, agreement_rate=0.99, mean_abs_proba_diff=0.02,
        champion_mean=0.4, challenger_mean=0.41, passed=True,
    )


def _bad_shadow() -> ShadowResult:
    return ShadowResult(
        n=100, agreement_rate=0.5, mean_abs_proba_diff=0.4,
        champion_mean=0.4, challenger_mean=0.7, passed=False,
        reasons=("agreement_rate=0.5 < min 0.95",),
    )


@pytest.fixture
def artifact(tmp_path: Path) -> Path:
    p = tmp_path / "m.joblib"
    p.write_bytes(b"x")
    return p


@pytest.fixture
def registry_with_champion_and_candidate(
    tmp_path: Path, artifact: Path
) -> tuple[Registry, int, int]:
    reg = Registry(tmp_path / "reg", "m")
    champion = reg.register(artifact, stage="champion", metrics={"auc": 0.83})
    challenger = reg.register(artifact, stage="challenger", metrics={"auc": 0.86})
    return reg, champion.version, challenger.version


# --------------------------------------------------------------------------- #
# Happy path                                                                   #
# --------------------------------------------------------------------------- #


def test_rollout_promotes_when_shadow_and_canary_pass(
    registry_with_champion_and_candidate: tuple[Registry, int, int],
) -> None:
    reg, _, candidate = registry_with_champion_and_candidate
    metrics = _ScriptedMetrics([(0.1, 100.0)] * 4)

    result = run_rollout(
        registry=reg,
        candidate_version=candidate,
        shadow_result=_ok_shadow(),
        deployment_config=_config(),
        metrics=metrics,
    )
    assert result.outcome == "promoted"
    assert result.canary is not None and result.canary.outcome == "promoted"
    assert result.swap is not None and result.swap.new_champion.version == candidate
    assert reg.champion is not None and reg.champion.version == candidate


# --------------------------------------------------------------------------- #
# Shadow gate                                                                  #
# --------------------------------------------------------------------------- #


def test_rollout_short_circuits_on_shadow_failure(
    registry_with_champion_and_candidate: tuple[Registry, int, int],
) -> None:
    reg, original_champ, candidate = registry_with_champion_and_candidate
    metrics = _ScriptedMetrics([])  # would explode if canary ran

    result = run_rollout(
        registry=reg,
        candidate_version=candidate,
        shadow_result=_bad_shadow(),
        deployment_config=_config(),
        metrics=metrics,
    )
    assert result.outcome == "shadow_failed"
    assert result.canary is None
    assert result.swap is None
    assert reg.champion is not None and reg.champion.version == original_champ


# --------------------------------------------------------------------------- #
# Canary abort + rollback                                                      #
# --------------------------------------------------------------------------- #


def test_rollout_rolls_back_on_canary_abort(
    registry_with_champion_and_candidate: tuple[Registry, int, int],
) -> None:
    reg, original_champ, candidate = registry_with_champion_and_candidate
    # First step OK, second step blows the error budget.
    metrics = _ScriptedMetrics([(0.1, 100.0), (5.0, 100.0)])

    result = run_rollout(
        registry=reg,
        candidate_version=candidate,
        shadow_result=_ok_shadow(),
        deployment_config=_config(),
        metrics=metrics,
    )
    assert result.outcome == "rolled_back"
    assert result.swap is None
    assert result.canary is not None and result.canary.outcome == "aborted"
    # rollback() picks the most-recent archived version. With no prior
    # archives the original champion is still serving.
    assert reg.champion is not None
    assert reg.champion.version == original_champ


def test_rollout_first_ever_deploy_canary_abort_no_rollback_target(
    tmp_path: Path, artifact: Path
) -> None:
    """Canary abort with nothing archived yet: no rollback target → no crash."""
    reg = Registry(tmp_path / "reg", "m")
    candidate = reg.register(artifact, stage="challenger")

    metrics = _ScriptedMetrics([(5.0, 100.0)])  # immediate abort
    result = run_rollout(
        registry=reg,
        candidate_version=candidate.version,
        shadow_result=_ok_shadow(),
        deployment_config=_config(),
        metrics=metrics,
    )
    assert result.outcome == "rolled_back"
    assert reg.champion is None  # nothing to fall back to
    assert reg.challenger is not None  # candidate stays as challenger


# --------------------------------------------------------------------------- #
# Provenance                                                                   #
# --------------------------------------------------------------------------- #


def test_result_carries_shadow_and_canary_for_audit(
    registry_with_champion_and_candidate: tuple[Registry, int, int],
) -> None:
    reg, _, candidate = registry_with_champion_and_candidate
    metrics = _ScriptedMetrics([(0.1, 100.0)] * 4)
    result = run_rollout(
        registry=reg,
        candidate_version=candidate,
        shadow_result=_ok_shadow(),
        deployment_config=_config(),
        metrics=metrics,
    )
    assert result.shadow.passed is True
    assert result.canary is not None
    assert len(result.canary.steps) == 4


def test_rollout_result_is_frozen() -> None:
    r = RolloutResult(outcome="promoted", shadow=_ok_shadow())
    with pytest.raises(AttributeError):
        r.outcome = "rolled_back"  # type: ignore[misc]
