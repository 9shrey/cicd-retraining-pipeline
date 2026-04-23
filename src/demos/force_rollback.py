"""Demo CLI: force a canary SLO breach and observe auto-rollback.

Usage::

    python -m src.demos.force_rollback \
        [--registry-root .demo/registry] \
        [--model adult] \
        [--metric error_rate|latency]

Builds a self-contained registry with a champion (v1) and a challenger (v2),
then drives :func:`src.deployment.rollout.run_rollout` with a metrics
provider that **deliberately breaches** the configured SLO at the second
canary step (25% traffic). The orchestrator should:

1. Pass the shadow gate (we feed a synthetic ``ShadowResult(passed=True)``).
2. Abort the canary at the breach step.
3. Call :func:`src.promotion.champion_challenger.rollback` to restore v1
   as champion and archive v2.

The CLI prints a JSON summary of what happened (outcome, breach step,
champion-before/after) and exits 0 on a clean rollback, 1 on any error.

This is the script behind ``make demo-rollback``. Pure stdlib + the existing
deployment + promotion primitives — no Docker, no network, no real model
artifacts (the registry stores tiny placeholder bytes).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Literal

from src.config import load_settings
from src.deployment.rollout import RolloutResult, run_rollout
from src.deployment.shadow import ShadowResult
from src.promotion.registry import Registry

BreachMetric = Literal["error_rate", "latency"]


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


def _seed_registry(root: Path, model: str) -> tuple[Registry, int]:
    """Write a registry with a champion (v1) and a challenger (v2).

    Returns ``(registry, candidate_version)`` where ``candidate_version`` is
    the challenger that the rollout will attempt to promote.
    """
    root.mkdir(parents=True, exist_ok=True)
    reg = Registry(root, model)

    # Tiny placeholder artifacts — registry only checks existence + copies bytes.
    artifact_dir = Path(tempfile.mkdtemp(prefix="demo-rb-"))
    try:
        champ_art = artifact_dir / "champion.bin"
        chall_art = artifact_dir / "challenger.bin"
        champ_art.write_bytes(b"champion-v1")
        chall_art.write_bytes(b"challenger-v2")

        v1 = reg.register(champ_art, stage="champion", metrics={"auc": 0.85})
        v2 = reg.register(chall_art, stage="challenger", metrics={"auc": 0.86})
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)

    return reg, v2.version


class _BreachingMetrics:
    """Metrics provider that breaches the SLO at the second canary step.

    The first step reports healthy numbers; from the second step onward it
    returns values guaranteed to exceed ``rollback_on`` thresholds, so the
    canary controller aborts and the orchestrator rolls back.
    """

    def __init__(
        self,
        *,
        breach_metric: BreachMetric,
        error_threshold_pct: float,
        latency_threshold_ms: float,
    ) -> None:
        self._breach_metric = breach_metric
        self._error_threshold = float(error_threshold_pct)
        self._latency_threshold = float(latency_threshold_ms)
        self._calls = 0

    def sample(self, *, percent: int) -> tuple[float, float]:
        self._calls += 1
        if self._calls == 1:
            # Healthy at the first ramp step (e.g. 5%).
            return (0.0, max(self._latency_threshold * 0.1, 1.0))

        # Breach exactly one metric so the test is unambiguous.
        if self._breach_metric == "error_rate":
            return (self._error_threshold * 5.0, self._latency_threshold * 0.1)
        return (0.0, self._latency_threshold * 5.0)


def _shadow_pass(n: int = 64) -> ShadowResult:
    """Synthetic 'shadow passed' so the rollout reaches the canary step."""
    return ShadowResult(
        n=n,
        agreement_rate=1.0,
        mean_abs_proba_diff=0.0,
        champion_mean=0.5,
        challenger_mean=0.5,
        passed=True,
    )


def _summarise(result: RolloutResult, *, registry: Registry) -> dict[str, object]:
    champion = registry.champion
    return {
        "outcome": result.outcome,
        "shadow_passed": result.shadow.passed,
        "canary_outcome": result.canary.outcome if result.canary else None,
        "aborted_at_percent": (
            result.canary.aborted_at_percent if result.canary else None
        ),
        "reasons": list(result.reasons),
        "champion_after": champion.version if champion else None,
    }


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Force a canary SLO breach and demonstrate auto-rollback."
    )
    p.add_argument(
        "--registry-root",
        type=Path,
        default=Path(".demo/registry"),
        help="Where the demo registry is materialised (created fresh each run).",
    )
    p.add_argument("--model", default="adult", help="Registry model name.")
    p.add_argument(
        "--metric",
        choices=["error_rate", "latency"],
        default="error_rate",
        help="Which SLO to breach. Both produce a rolled_back outcome.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        settings = load_settings()
    except Exception as exc:
        print(f"error loading settings: {exc}", file=sys.stderr)
        return 1

    # Always start from a clean registry root so the demo is reproducible.
    if args.registry_root.exists():
        shutil.rmtree(args.registry_root)

    registry, candidate_version = _seed_registry(args.registry_root, args.model)

    metrics = _BreachingMetrics(
        breach_metric=args.metric,
        error_threshold_pct=settings.deployment.rollback_on.error_rate_pct,
        latency_threshold_ms=settings.deployment.rollback_on.latency_p99_ms,
    )

    result = run_rollout(
        registry=registry,
        candidate_version=candidate_version,
        shadow_result=_shadow_pass(),
        deployment_config=settings.deployment,
        metrics=metrics,
    )

    summary = _summarise(result, registry=registry)
    print(json.dumps(summary, indent=2, sort_keys=True))

    return 0 if result.outcome == "rolled_back" else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
