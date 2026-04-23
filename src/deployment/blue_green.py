"""Blue-green pointer flip backed by the model registry.

Once a canary completes successfully, the registry's ``champion`` pointer
must move from the old (blue) version to the new (green) version. This is a
single registry transition; we wrap it in a tiny helper so the orchestrator
doesn't have to know about :mod:`src.promotion.registry` internals.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.promotion.registry import ModelVersion, Registry, RegistryError


@dataclass(frozen=True, slots=True)
class SwapResult:
    """Outcome of a blue-green pointer flip."""

    new_champion: ModelVersion
    previous_champion: ModelVersion | None


def swap(registry: Registry, *, to_version: int) -> SwapResult:
    """Atomically promote ``to_version`` to ``champion``.

    Raises :class:`RegistryError` when the version is unknown. The previous
    champion is automatically moved to ``archived`` by the registry.
    """
    target = registry.get_version(to_version)
    if target.stage == "champion":
        # Already serving — no-op but still record the prior state for the caller.
        return SwapResult(new_champion=target, previous_champion=target)
    if target.stage == "archived":
        raise RegistryError(
            f"refusing to promote archived version {to_version}; "
            "use src.promotion.rollback for explicit rollbacks"
        )

    previous = registry.champion
    new_champion = registry.transition(to_version, to="champion")
    return SwapResult(new_champion=new_champion, previous_champion=previous)

