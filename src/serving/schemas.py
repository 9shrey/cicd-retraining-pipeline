"""Pydantic request / response models for the inference API.

The schema mirrors the UCI Adult feature set used by the trained pipeline.
Validation lives at the API boundary so the inference path can assume
well-formed inputs and stays cheap.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from src.data.schema import ADULT_CATEGORICAL, ADULT_NUMERIC


_FROZEN = ConfigDict(frozen=True, extra="forbid")


class AdultRecord(BaseModel):
    """A single Adult record. Field order matches the trained pipeline."""

    model_config = _FROZEN

    age: Annotated[int, Field(ge=0, le=120)]
    workclass: str
    fnlwgt: Annotated[int, Field(ge=0)]
    education: str
    education_num: Annotated[int, Field(ge=0, le=20)]
    marital_status: str
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: Annotated[int, Field(ge=0)]
    capital_loss: Annotated[int, Field(ge=0)]
    hours_per_week: Annotated[int, Field(ge=0, le=168)]
    native_country: str


class PredictRequest(BaseModel):
    """Batch prediction request. ``records`` may be a single-element list."""

    model_config = _FROZEN

    records: Annotated[list[AdultRecord], Field(min_length=1, max_length=1024)]
    threshold: Annotated[float, Field(ge=0.0, le=1.0)] = 0.5


class Prediction(BaseModel):
    model_config = _FROZEN

    proba: Annotated[float, Field(ge=0.0, le=1.0)]
    label: Annotated[int, Field(ge=0, le=1)]


class PredictResponse(BaseModel):
    model_config = _FROZEN

    model_version: int | None
    request_id: str
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    model_config = _FROZEN

    status: str
    model_loaded: bool
    model_version: int | None = None


# Re-export for tests / docs.
EXPECTED_FEATURES: tuple[str, ...] = ADULT_NUMERIC + ADULT_CATEGORICAL
