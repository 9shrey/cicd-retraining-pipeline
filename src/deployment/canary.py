"""Canary deployment — stepped traffic ramp with SLO-gated promotion.

A :class:`CanaryController` walks through ``canary_traffic_percent`` (e.g.
``[5, 25, 50, 100]`` from ``params.yaml``). At each step it asks a
:class:`MetricsProvider` for the candidate's current ``error_rate_pct`` and
``latency_p99_ms``; if either breaches :class:`RollbackConfig`, the rollout
aborts.

Design notes
------------
- The SLO check is the only side effect of "advancing": this module never
  touches the registry. Real promotion is the orchestrator's job
  (:mod:`src.deployment.rollout`).
- ``MetricsProvider`` is a Protocol so tests can supply a stub and production
  can wire in Prometheus / CloudWatch / Datadog.
- Steps are *strictly increasing* and the final step is 100% — guaranteed by
  :class:`DeploymentConfig` validation. We re-assert at runtime as
  defence-in-depth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, Sequence, runtime_checkable

from src.config.settings import DeploymentConfig, RollbackConfig

CanaryOutcome = Literal["promoted", "aborted"]


@dataclass(frozen=True, slots=True)
class CanaryStepResult:
    """Outcome of a single traffic-percent step."""

    percent: int
    error_rate_pct: float
    latency_p99_ms: float
    passed: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CanaryRunResult:
    """Outcome of an end-to-end canary rollout."""

    outcome: CanaryOutcome
    steps: tuple[CanaryStepResult, ...] = ()
    aborted_at_percent: int | None = None
    reasons: tuple[str, ...] = ()


@runtime_checkable
class MetricsProvider(Protocol):
    """Source of canary health metrics for a given traffic percent."""

    def sample(self, *, percent: int) -> tuple[float, float]:
        """Return ``(error_rate_pct, latency_p99_ms)`` at this traffic share."""


# --------------------------------------------------------------------------- #
# Controller                                                                   #
# --------------------------------------------------------------------------- #


class CanaryController:
    """Drive a stepped canary rollout against a :class:`MetricsProvider`."""

    def __init__(
        self,
        config: DeploymentConfig,
        metrics: MetricsProvider,
    ) -> None:
        self._steps: tuple[int, ...] = tuple(config.canary_traffic_percent)
        self._rollback: RollbackConfig = config.rollback_on
        self._metrics = metrics
        self._validate_steps(self._steps)

    # ----- main loop ----------------------------------------------------- #

    def run(self) -> CanaryRunResult:
        results: list[CanaryStepResult] = []
        for percent in self._steps:
            err, p99 = self._metrics.sample(percent=percent)
            step = self._evaluate(percent=percent, error_rate_pct=err, latency_p99_ms=p99)
            results.append(step)
            if not step.passed:
                return CanaryRunResult(
                    outcome="aborted",
                    steps=tuple(results),
                    aborted_at_percent=percent,
                    reasons=step.reasons,
                )
        return CanaryRunResult(outcome="promoted", steps=tuple(results))

    # ----- helpers ------------------------------------------------------- #

    def _evaluate(
        self, *, percent: int, error_rate_pct: float, latency_p99_ms: float
    ) -> CanaryStepResult:
        reasons: list[str] = []
        if error_rate_pct > self._rollback.error_rate_pct:
            reasons.append(
                f"error_rate_pct={error_rate_pct:.3f} > "
                f"max {self._rollback.error_rate_pct:.3f}"
            )
        if latency_p99_ms > self._rollback.latency_p99_ms:
            reasons.append(
                f"latency_p99_ms={latency_p99_ms:.1f} > "
                f"max {self._rollback.latency_p99_ms:.1f}"
            )
        return CanaryStepResult(
            percent=percent,
            error_rate_pct=float(error_rate_pct),
            latency_p99_ms=float(latency_p99_ms),
            passed=not reasons,
            reasons=tuple(reasons),
        )

    @staticmethod
    def _validate_steps(steps: Sequence[int]) -> None:
        if not steps:
            raise ValueError("canary_traffic_percent must not be empty")
        if list(steps) != sorted(steps):
            raise ValueError(f"canary steps must be increasing, got {list(steps)}")
        if steps[-1] != 100:
            raise ValueError(f"final canary step must be 100, got {steps[-1]}")
        if any(p <= 0 or p > 100 for p in steps):
            raise ValueError(f"each step must be in (0, 100], got {list(steps)}")

