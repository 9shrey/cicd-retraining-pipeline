"""Training-backend abstractions.

A :class:`TrainingBackend` is anything that can take a :class:`TrainingJob`
and return a :class:`RunResult`. The trainer logic lives in
:mod:`src.training.trainer` and is compute-agnostic; backends only decide
*where* the training runs (in-process, SageMaker, Vertex, ...).

Design notes
------------
- The protocol is intentionally tiny: one method, one input, one output.
  Concrete backends are free to add their own configuration.
- :class:`TrainingJob` and :class:`RunResult` are frozen so a submitted job
  cannot be mutated mid-flight and results are safe to pass around.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class TrainingJob:
    """Compute-agnostic description of a training job."""

    train_path: Path
    val_path: Path
    output_dir: Path
    seed: int
    params: Mapping[str, Any] = field(default_factory=dict)
    run_name: str = "training-run"


@dataclass(frozen=True, slots=True)
class RunResult:
    """Outcome of a training job."""

    model_path: Path
    metrics: Mapping[str, float]
    run_id: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class TrainingBackend(Protocol):
    """Minimal interface every backend must implement."""

    def submit(self, job: TrainingJob) -> RunResult:  # pragma: no cover - protocol
        ...
