"""Deployment patterns: shadow, canary, blue-green, and rollout orchestrator."""

from src.deployment.blue_green import SwapResult, swap
from src.deployment.canary import (
    CanaryController,
    CanaryRunResult,
    CanaryStepResult,
    MetricsProvider,
)
from src.deployment.rollout import RolloutResult, run_rollout
from src.deployment.shadow import ShadowEvaluator, ShadowResult

__all__ = [
    "CanaryController",
    "CanaryRunResult",
    "CanaryStepResult",
    "MetricsProvider",
    "RolloutResult",
    "ShadowEvaluator",
    "ShadowResult",
    "SwapResult",
    "run_rollout",
    "swap",
]

