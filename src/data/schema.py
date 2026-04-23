"""Pandera schemas for the UCI Adult Income dataset.

Schema is the contract between data ingestion and every downstream stage.
Anything that violates this schema must fail fast at the data-loading boundary
so trainers / drift / serving never see ill-formed inputs.

Public surface
--------------
- :data:`ADULT_RAW_SCHEMA`     — schema for raw Adult records (target ``income_gt_50k`` int 0/1).
- :data:`ADULT_FEATURES`       — ordered list of feature column names.
- :data:`ADULT_NUMERIC`        — numeric feature names.
- :data:`ADULT_CATEGORICAL`    — categorical feature names.
- :data:`TARGET_COLUMN`        — name of the binary target.
- :func:`validate`             — convenience wrapper that returns the validated frame.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

TARGET_COLUMN = "income_gt_50k"

ADULT_NUMERIC: tuple[str, ...] = (
    "age",
    "fnlwgt",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
)

ADULT_CATEGORICAL: tuple[str, ...] = (
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
)

ADULT_FEATURES: tuple[str, ...] = ADULT_NUMERIC + ADULT_CATEGORICAL


def _str_col(*, nullable: bool = False) -> Column:
    return Column(str, nullable=nullable, coerce=True)


ADULT_RAW_SCHEMA: DataFrameSchema = DataFrameSchema(
    columns={
        # Numeric features — bounds are sanity caps, not domain truth.
        "age": Column(int, Check.in_range(0, 120), coerce=True),
        "fnlwgt": Column(int, Check.greater_than_or_equal_to(0), coerce=True),
        "education_num": Column(int, Check.in_range(0, 20), coerce=True),
        "capital_gain": Column(int, Check.greater_than_or_equal_to(0), coerce=True),
        "capital_loss": Column(int, Check.greater_than_or_equal_to(0), coerce=True),
        "hours_per_week": Column(int, Check.in_range(0, 168), coerce=True),
        # Categorical features — open vocab; we just enforce non-null strings.
        "workclass": _str_col(),
        "education": _str_col(),
        "marital_status": _str_col(),
        "occupation": _str_col(),
        "relationship": _str_col(),
        "race": _str_col(),
        "sex": Column(str, Check.isin(["Male", "Female"]), coerce=True),
        "native_country": _str_col(),
        # Target — strict 0/1 int.
        TARGET_COLUMN: Column(int, Check.isin([0, 1]), coerce=True),
    },
    strict=True,  # reject unexpected columns
    coerce=True,
)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Validate ``df`` against :data:`ADULT_RAW_SCHEMA` and return the coerced frame.

    Raises
    ------
    pandera.errors.SchemaError
        If any column is missing, has wrong dtype that cannot be coerced, or
        violates a check.
    """
    return ADULT_RAW_SCHEMA.validate(df, lazy=False)
