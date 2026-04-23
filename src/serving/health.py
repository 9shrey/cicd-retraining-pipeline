"""Health endpoints.

- ``/healthz`` — liveness; returns 200 as long as the process is responsive.
- ``/readyz``  — readiness; returns 200 only when a model is loaded. Used by
  Kubernetes / load balancers to gate traffic at startup and during reloads.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from src.serving.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/healthz", response_model=HealthResponse)
def healthz(request: Request) -> HealthResponse:
    store = request.app.state.model_store
    return HealthResponse(
        status="ok",
        model_loaded=store.is_loaded,
        model_version=store.version,
    )


@router.get("/readyz", response_model=HealthResponse)
def readyz(request: Request) -> HealthResponse:
    store = request.app.state.model_store
    if not store.is_loaded:
        # 503 is the canonical "not ready" signal for orchestrators.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="model not loaded",
        )
    return HealthResponse(
        status="ready",
        model_loaded=True,
        model_version=store.version,
    )
