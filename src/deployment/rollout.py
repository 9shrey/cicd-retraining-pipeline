"""Rollout orchestrator: shadow → canary → blue-green, with auto-rollback.

The flow:

1. **Shadow** — caller has already run :class:`ShadowEvaluator` on a sample
   batch and supplies the result. If the shadow check failed, the rollout
   never starts.
2. **Canary** — :class:`CanaryController` walks the configured traffic
   percentages. SLO breach at any step → ``rollback()`` is invoked on the
   registry and the rollout terminates with ``outcome="rolled_back"``.
3. **Blue-green** — once canary reaches 100% successfully, the registry's
   champion pointer flips to the candidate version.

This module owns *no* metrics state, *no* HTTP traffic and *no* sleeps. It's
a pure orchestration step over already-built primitives so it stays unit-
testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.config.settings import DeploymentConfig
from src.deployment.blue_green import SwapResult, swap
from src.deployment.canary import CanaryController, CanaryRunResult, MetricsProvider
from src.deployment.shadow import ShadowResult
from src.promotion.champion_challenger import rollback
from src.promotion.registry import Registry, RegistryError

RolloutOutcome = Literal["promoted", "shadow_failed", "rolled_back"]


@dataclass(frozen=True, slots=True)
class RolloutResult:
    """End-to-end outcome of a candidate rollout."""

    outcome: RolloutOutcome
    shadow: ShadowResult
    canary: CanaryRunResult | None = None
    swap: SwapResult | None = None
    reasons: tuple[str, ...] = ()


def run_rollout(
    *,
    registry: Registry,
    candidate_version: int,
    shadow_result: ShadowResult,
    deployment_config: DeploymentConfig,
    metrics: MetricsProvider,
) -> RolloutResult:
    """Drive shadow → canary → blue-green, rolling back on any SLO breach."""
    # 1) Shadow gate.
    if not shadow_result.passed:
        return RolloutResult(
            outcome="shadow_failed",
            shadow=shadow_result,
            reasons=shadow_result.reasons,
        )

    # 2) Canary ramp.
    canary = CanaryController(deployment_config, metrics).run()
    if canary.outcome == "aborted":
        # Auto-rollback if there is anything to roll back to.
        try:
            rollback(registry)
        except RegistryError:
            # First-ever deploy: no archived version. Leave registry untouched.
            pass
        return RolloutResult(
            outcome="rolled_back",
            shadow=shadow_result,
            canary=canary,
            reasons=canary.reasons,
        )

    # 3) Blue-green swap.
    swap_result = swap(registry, to_version=candidate_version)
    return RolloutResult(
        outcome="promoted",
        shadow=shadow_result,
        canary=canary,
        swap=swap_result,
    )

