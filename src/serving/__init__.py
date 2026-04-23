"""FastAPI model server + traffic router."""

from src.serving.app import create_app
from src.serving.router import ModelStore
from src.serving.schemas import (
    AdultRecord,
    HealthResponse,
    Prediction,
    PredictRequest,
    PredictResponse,
)

__all__ = [
    "AdultRecord",
    "HealthResponse",
    "ModelStore",
    "Prediction",
    "PredictRequest",
    "PredictResponse",
    "create_app",
]

