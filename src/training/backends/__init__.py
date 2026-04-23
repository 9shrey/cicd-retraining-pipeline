"""Compute backends for the trainer (local / sagemaker / vertex).

All backends implement the :class:`TrainingBackend` Protocol defined in
:mod:`~src.training.backends.base` so the orchestrator is backend-agnostic.
"""

from src.training.backends.base import RunResult, TrainingBackend, TrainingJob
from src.training.backends.local import LocalBackend
from src.training.backends.sagemaker import (
    SageMakerBackend,
    SageMakerConfig,
    SageMakerError,
)
from src.training.backends.vertex import VertexBackend

__all__ = [
    "LocalBackend",
    "RunResult",
    "SageMakerBackend",
    "SageMakerConfig",
    "SageMakerError",
    "TrainingBackend",
    "TrainingJob",
    "VertexBackend",
]

