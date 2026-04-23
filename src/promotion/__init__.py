"""Promotion package: champion–challenger logic and MLflow registry transitions."""

from src.promotion.champion_challenger import (
    PromotionDecision,
    decide_and_promote,
    rollback,
)
from src.promotion.registry import (
    AUDIT_LOG_FILENAME,
    MODEL_FILENAME,
    REGISTRY_FILENAME,
    ModelVersion,
    Registry,
    RegistryError,
    Stage,
)

__all__ = [
    "AUDIT_LOG_FILENAME",
    "MODEL_FILENAME",
    "ModelVersion",
    "PromotionDecision",
    "REGISTRY_FILENAME",
    "Registry",
    "RegistryError",
    "Stage",
    "decide_and_promote",
    "rollback",
]

