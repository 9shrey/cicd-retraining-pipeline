"""Prediction endpoint.

Converts a validated :class:`PredictRequest` into a pandas DataFrame in the
exact column order the trained pipeline expects, calls ``predict_proba``,
and returns per-record probabilities + thresholded labels.

The endpoint is intentionally batch-oriented (request body is always a list);
single-record callers pass a one-element list. This keeps the contract
uniform and makes vectorised inference easy.
"""

from __future__ import annotations

import uuid

import pandas as pd
from fastapi import APIRouter, HTTPException, Request, status

from src.data.schema import ADULT_CATEGORICAL, ADULT_NUMERIC
from src.serving.schemas import PredictRequest, PredictResponse, Prediction

router = APIRouter(tags=["predict"])

_FEATURE_ORDER: tuple[str, ...] = ADULT_NUMERIC + ADULT_CATEGORICAL


def _records_to_frame(req: PredictRequest) -> pd.DataFrame:
    rows = [r.model_dump() for r in req.records]
    df = pd.DataFrame(rows)
    # Reorder columns deterministically; fail loudly on missing fields.
    missing = [c for c in _FEATURE_ORDER if c not in df.columns]
    if missing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"missing feature columns: {missing}",
        )
    return df[list(_FEATURE_ORDER)]


@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request) -> PredictResponse:
    store = request.app.state.model_store
    if not store.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="model not loaded",
        )

    pipeline = store.pipeline
    frame = _records_to_frame(req)
    try:
        probas = pipeline.predict_proba(frame)[:, 1]
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"inference failed: {exc}",
        ) from exc

    threshold = req.threshold
    predictions = [
        Prediction(proba=float(p), label=int(p >= threshold)) for p in probas
    ]

    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex
    return PredictResponse(
        model_version=store.version,
        request_id=request_id,
        predictions=predictions,
    )
