"""Unit tests for :mod:`src.data.schema`."""

from __future__ import annotations

import pandas as pd
import pytest
from pandera.errors import SchemaError, SchemaErrors

from src.data.schema import (
    ADULT_CATEGORICAL,
    ADULT_FEATURES,
    ADULT_NUMERIC,
    ADULT_RAW_SCHEMA,
    TARGET_COLUMN,
    validate,
)


def test_features_partition_into_numeric_and_categorical() -> None:
    assert set(ADULT_FEATURES) == set(ADULT_NUMERIC) | set(ADULT_CATEGORICAL)
    assert set(ADULT_NUMERIC).isdisjoint(ADULT_CATEGORICAL)


def test_target_not_in_feature_lists() -> None:
    assert TARGET_COLUMN not in ADULT_FEATURES


def test_valid_dataframe_passes(adult_like_df: pd.DataFrame) -> None:
    out = validate(adult_like_df)
    assert isinstance(out, pd.DataFrame)
    assert len(out) == len(adult_like_df)


def test_missing_column_fails(adult_like_df: pd.DataFrame) -> None:
    with pytest.raises(SchemaError):
        validate(adult_like_df.drop(columns=["age"]))


def test_extra_column_fails(adult_like_df: pd.DataFrame) -> None:
    df = adult_like_df.assign(unexpected=1)
    with pytest.raises((SchemaError, SchemaErrors)):
        validate(df)


def test_target_must_be_binary(adult_like_df: pd.DataFrame) -> None:
    df = adult_like_df.copy()
    df.loc[0, TARGET_COLUMN] = 5
    with pytest.raises(SchemaError):
        validate(df)


def test_age_out_of_range_fails(adult_like_df: pd.DataFrame) -> None:
    df = adult_like_df.copy()
    df.loc[0, "age"] = 999
    with pytest.raises(SchemaError):
        validate(df)


def test_sex_restricted_vocabulary(adult_like_df: pd.DataFrame) -> None:
    df = adult_like_df.copy()
    df.loc[0, "sex"] = "Other"
    with pytest.raises(SchemaError):
        validate(df)


def test_schema_is_strict() -> None:
    assert ADULT_RAW_SCHEMA.strict is True
