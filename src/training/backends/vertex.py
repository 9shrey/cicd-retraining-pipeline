"""GCP Vertex AI compute backend (stub).

Not implemented. Real impl should submit a Vertex ``CustomJob`` with a
container that invokes :mod:`src.training.trainer` and writes artifacts to the
job's GCS staging bucket. Use Workload Identity Federation for auth.
"""

from __future__ import annotations

from src.training.backends.base import RunResult, TrainingJob


class VertexBackend:
    """Placeholder; raises :class:`NotImplementedError` on submission."""

    def submit(self, job: TrainingJob) -> RunResult:  # pragma: no cover - stub
        raise NotImplementedError(
            "VertexBackend is not yet implemented. Use LocalBackend or "
            "implement Vertex CustomJob submission + GCS artifact retrieval."
        )

