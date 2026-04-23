"""Unit tests for :mod:`src.deployment.canary` and :mod:`src.deployment.blue_green`."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

import pytest

from src.config.settings import DeploymentConfig, RollbackConfig
from src.deployment.blue_green import swap
from src.deployment.canary import (
    CanaryController,
    CanaryRunResult,
    MetricsProvider,
)
from src.promotion.registry import Registry, RegistryError


def _config(percents: tuple[int, ...] = (5, 25, 50, 100)) -> DeploymentConfig:
    return DeploymentConfig(
        shadow_duration_minutes=5,
        canary_traffic_percent=percents,
        canary_step_minutes=1,
        rollback_on=RollbackConfig(error_rate_pct=1.0, latency_p99_ms=250.0),
    )


class _ScriptedMetrics:
    """Yields a fixed sequence of (error_rate_pct, latency_p99_ms) per call."""

    def __init__(self, samples: Iterable[tuple[float, float]]) -> None:
        self._iter: Iterator[tuple[float, float]] = iter(samples)
        self.calls: list[int] = []

    def sample(self, *, percent: int) -> tuple[float, float]:
        self.calls.append(percent)
        return next(self._iter)


# --------------------------------------------------------------------------- #
# Canary controller                                                            #
# --------------------------------------------------------------------------- #


def test_canary_promotes_when_all_steps_healthy() -> None:
    metrics = _ScriptedMetrics([(0.1, 100.0)] * 4)
    result = CanaryController(_config(), metrics).run()

    assert result.outcome == "promoted"
    assert metrics.calls == [5, 25, 50, 100]
    assert all(s.passed for s in result.steps)
    assert result.aborted_at_percent is None


def test_canary_aborts_on_error_rate_breach() -> None:
    metrics = _ScriptedMetrics(
        [(0.5, 100.0), (5.0, 100.0)]  # second step exceeds error_rate_pct=1.0
    )
    result = CanaryController(_config(), metrics).run()

    assert result.outcome == "aborted"
    assert result.aborted_at_percent == 25
    assert metrics.calls == [5, 25]
    assert any("error_rate_pct" in r for r in result.reasons)


def test_canary_aborts_on_latency_breach() -> None:
    metrics = _ScriptedMetrics([(0.1, 500.0)])  # exceeds latency_p99_ms=250
    result = CanaryController(_config(), metrics).run()

    assert result.outcome == "aborted"
    assert result.aborted_at_percent == 5
    assert any("latency_p99_ms" in r for r in result.reasons)


def test_canary_aborts_with_both_reasons() -> None:
    metrics = _ScriptedMetrics([(5.0, 500.0)])
    result = CanaryController(_config(), metrics).run()
    assert result.outcome == "aborted"
    assert len(result.reasons) == 2


def test_canary_step_records_metrics_verbatim() -> None:
    metrics = _ScriptedMetrics([(0.42, 123.4)] * 4)
    result = CanaryController(_config(), metrics).run()
    assert result.steps[0].error_rate_pct == pytest.approx(0.42)
    assert result.steps[0].latency_p99_ms == pytest.approx(123.4)


def test_metrics_provider_protocol_is_runtime_checkable() -> None:
    metrics = _ScriptedMetrics([(0.0, 0.0)])
    assert isinstance(metrics, MetricsProvider)


def test_canary_run_result_is_frozen() -> None:
    r = CanaryRunResult(outcome="promoted")
    with pytest.raises(AttributeError):
        r.outcome = "aborted"  # type: ignore[misc]


# --------------------------------------------------------------------------- #
# Blue-green                                                                   #
# --------------------------------------------------------------------------- #


@pytest.fixture
def artifact(tmp_path: Path) -> Path:
    p = tmp_path / "model.joblib"
    p.write_bytes(b"x")
    return p


def test_swap_promotes_challenger(tmp_path: Path, artifact: Path) -> None:
    reg = Registry(tmp_path / "reg", "m")
    old = reg.register(artifact, stage="champion")
    new = reg.register(artifact, stage="challenger")

    result = swap(reg, to_version=new.version)
    assert result.new_champion.version == new.version
    assert result.previous_champion is not None
    assert result.previous_champion.version == old.version
    assert reg.champion is not None and reg.champion.version == new.version


def test_swap_first_promotion_records_no_previous(
    tmp_path: Path, artifact: Path
) -> None:
    reg = Registry(tmp_path / "reg", "m")
    v = reg.register(artifact, stage="challenger")

    result = swap(reg, to_version=v.version)
    assert result.previous_champion is None
    assert reg.champion is not None and reg.champion.version == v.version


def test_swap_to_already_champion_is_idempotent(
    tmp_path: Path, artifact: Path
) -> None:
    reg = Registry(tmp_path / "reg", "m")
    v = reg.register(artifact, stage="champion")
    result = swap(reg, to_version=v.version)
    assert result.new_champion.version == v.version


def test_swap_refuses_to_promote_archived(
    tmp_path: Path, artifact: Path
) -> None:
    reg = Registry(tmp_path / "reg", "m")
    v = reg.register(artifact, stage="archived")
    with pytest.raises(RegistryError, match="archived"):
        swap(reg, to_version=v.version)


def test_swap_unknown_version_raises(tmp_path: Path) -> None:
    reg = Registry(tmp_path / "reg", "m")
    with pytest.raises(RegistryError):
        swap(reg, to_version=42)
