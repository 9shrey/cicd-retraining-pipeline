"""Unit tests for :mod:`src.data.hashing`."""

from __future__ import annotations

import pandas as pd

from src.data.hashing import dataset_hash


def test_hash_is_deterministic(adult_like_df: pd.DataFrame) -> None:
    assert dataset_hash(adult_like_df) == dataset_hash(adult_like_df.copy())


def test_hash_invariant_to_row_order(adult_like_df: pd.DataFrame) -> None:
    shuffled = adult_like_df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    assert dataset_hash(adult_like_df) == dataset_hash(shuffled)


def test_hash_invariant_to_column_order(adult_like_df: pd.DataFrame) -> None:
    cols = list(adult_like_df.columns)[::-1]
    assert dataset_hash(adult_like_df) == dataset_hash(adult_like_df[cols])


def test_hash_invariant_to_index(adult_like_df: pd.DataFrame) -> None:
    reindexed = adult_like_df.copy()
    reindexed.index = reindexed.index + 1_000_000
    assert dataset_hash(adult_like_df) == dataset_hash(reindexed)


def test_hash_changes_when_value_changes(adult_like_df: pd.DataFrame) -> None:
    mutated = adult_like_df.copy()
    mutated.loc[0, "age"] = int(mutated.loc[0, "age"]) + 1
    assert dataset_hash(adult_like_df) != dataset_hash(mutated)


def test_hash_changes_when_row_added(adult_like_df: pd.DataFrame) -> None:
    extra = pd.concat([adult_like_df, adult_like_df.iloc[[0]]], ignore_index=True)
    assert dataset_hash(adult_like_df) != dataset_hash(extra)


def test_empty_dataframe_has_stable_hash() -> None:
    a = dataset_hash(pd.DataFrame())
    b = dataset_hash(pd.DataFrame())
    assert a == b
    assert len(a) == 64


def test_hash_is_hex_sha256(adult_like_df: pd.DataFrame) -> None:
    digest = dataset_hash(adult_like_df)
    assert len(digest) == 64
    int(digest, 16)  # raises if not hex
