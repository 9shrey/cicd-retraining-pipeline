"""Champion–challenger promotion decisions.

Wires together :mod:`src.evaluation.gates` and :mod:`src.promotion.registry`:
given a freshly-trained challenger artifact and its evaluation metrics, decide
whether to register + promote it, register-only, or reject it outright.

Decision matrix
---------------
=================  ===========================================  ========
Gate result        Action                                       Outcome
=================  ===========================================  ========
passed=True        register challenger; transition to champion  PROMOTED
passed=False       no registry mutation                         REJECTED
=================  ===========================================  ========

Rollback (:func:`rollback`) is a separate, explicit operation: it picks the
most recent ``archived`` version and restores it as champion. It must never
be implicit — rollbacks are loud and audited.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping

from src.config.settings import ChallengerDeltas, GatesConfig
from src.evaluation.gates import GateResult, evaluate_promotion
from src.promotion.registry import ModelVersion, Registry, RegistryError

Outcome = Literal["promoted", "rejected", "rolled_back"]


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    """Result of a promotion attempt."""

    outcome: Outcome
    gate_result: GateResult
    challenger_version: ModelVersion | None = None
    new_champion: ModelVersion | None = None
    previous_champion: ModelVersion | None = None


# --------------------------------------------------------------------------- #
# Promotion                                                                    #
# --------------------------------------------------------------------------- #


def decide_and_promote(
    *,
    registry: Registry,
    challenger_artifact: Path,
    challenger_metrics: Mapping[str, float],
    gates_config: GatesConfig,
    challenger_deltas: ChallengerDeltas,
    per_slice_aucs: Mapping[str, float] | None = None,
    tags: Mapping[str, str] | None = None,
) -> PromotionDecision:
    """Evaluate gates, register the challenger and promote on pass.

    No registry mutation happens when the gate fails — fail loudly and leave
    the production state untouched.
    """
    champion = registry.champion
    champion_metrics = dict(champion.metrics) if champion is not None else None

    gate_result = evaluate_promotion(
        challenger_metrics=challenger_metrics,
        gates_config=gates_config,
        challenger_deltas=challenger_deltas,
        champion_metrics=champion_metrics,
        per_slice_aucs=per_slice_aucs,
    )

    if not gate_result.passed:
        return PromotionDecision(outcome="rejected", gate_result=gate_result)

    # Make room for a new challenger if one already occupies the slot.
    existing_challenger = registry.challenger
    if existing_challenger is not None:
        registry.archive(existing_challenger.version)

    challenger_version = registry.register(
        challenger_artifact,
        stage="challenger",
        metrics=dict(challenger_metrics),
        tags=dict(tags or {}),
    )
    new_champion = registry.transition(challenger_version.version, to="champion")
    # ``new_champion`` is the same row as ``challenger_version`` but with stage
    # updated; refresh ``previous_champion`` from the pre-transition state.
    return PromotionDecision(
        outcome="promoted",
        gate_result=gate_result,
        challenger_version=challenger_version,
        new_champion=new_champion,
        previous_champion=champion,
    )


# --------------------------------------------------------------------------- #
# Rollback                                                                     #
# --------------------------------------------------------------------------- #


def rollback(registry: Registry, *, to_version: int | None = None) -> PromotionDecision:
    """Restore an ``archived`` version as the new champion.

    Picks the most recently created archived version when ``to_version`` is
    ``None``. The current champion (if any) is moved to ``archived``.
    """
    archived = [v for v in registry.list_versions() if v.stage == "archived"]
    if not archived:
        raise RegistryError(
            f"no archived versions to roll back to for model {registry.name!r}"
        )

    if to_version is None:
        target = max(archived, key=lambda v: v.created_at)
    else:
        candidates = [v for v in archived if v.version == to_version]
        if not candidates:
            raise RegistryError(
                f"version {to_version} is not archived for model {registry.name!r}"
            )
        target = candidates[0]

    previous_champion = registry.champion
    new_champion = registry.transition(target.version, to="champion")
    return PromotionDecision(
        outcome="rolled_back",
        gate_result=GateResult(passed=True, reasons=("manual rollback",)),
        new_champion=new_champion,
        previous_champion=previous_champion,
    )
