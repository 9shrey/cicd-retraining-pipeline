"""Unit tests for :mod:`src.data.splitters`."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.schema import TARGET_COLUMN
from src.data.splitters import Splits, make_splits


def test_splits_are_disjoint_and_cover_all_rows(adult_like_df: pd.DataFrame) -> None:
    df = adult_like_df.assign(_uid=range(len(adult_like_df)))
    splits = make_splits(df, target=TARGET_COLUMN, seed=0)

    train_ids = set(splits.train["_uid"])
    val_ids = set(splits.val["_uid"])
    holdout_ids = set(splits.holdout["_uid"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(holdout_ids)
    assert val_ids.isdisjoint(holdout_ids)
    assert train_ids | val_ids | holdout_ids == set(df["_uid"])


def test_splits_are_deterministic(adult_like_df: pd.DataFrame) -> None:
    a = make_splits(adult_like_df, target=TARGET_COLUMN, seed=42)
    b = make_splits(adult_like_df, target=TARGET_COLUMN, seed=42)
    pd.testing.assert_frame_equal(a.train, b.train)
    pd.testing.assert_frame_equal(a.val, b.val)
    pd.testing.assert_frame_equal(a.holdout, b.holdout)


def test_different_seeds_produce_different_splits(adult_like_df: pd.DataFrame) -> None:
    a = make_splits(adult_like_df, target=TARGET_COLUMN, seed=1)
    b = make_splits(adult_like_df, target=TARGET_COLUMN, seed=2)
    # Train sets must differ at least somewhere.
    assert not a.train.equals(b.train)


def test_stratification_preserves_class_balance(adult_like_df: pd.DataFrame) -> None:
    overall = adult_like_df[TARGET_COLUMN].mean()
    splits = make_splits(adult_like_df, target=TARGET_COLUMN, seed=0)
    for part in (splits.train, splits.val, splits.holdout):
        assert abs(part[TARGET_COLUMN].mean() - overall) < 0.05


def test_sizes_property_matches_lengths(adult_like_df: pd.DataFrame) -> None:
    splits = make_splits(adult_like_df, target=TARGET_COLUMN, seed=0)
    assert splits.sizes == {
        "train": len(splits.train),
        "val": len(splits.val),
        "holdout": len(splits.holdout),
    }


def test_indices_are_reset(adult_like_df: pd.DataFrame) -> None:
    splits = make_splits(adult_like_df, target=TARGET_COLUMN, seed=0)
    for part in (splits.train, splits.val, splits.holdout):
        assert list(part.index) == list(range(len(part)))


def test_splits_is_frozen(adult_like_df: pd.DataFrame) -> None:
    splits = make_splits(adult_like_df, target=TARGET_COLUMN, seed=0)
    with pytest.raises((AttributeError, Exception)):
        splits.train = pd.DataFrame()  # type: ignore[misc]


def test_missing_target_raises(adult_like_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="target"):
        make_splits(adult_like_df.drop(columns=[TARGET_COLUMN]), target=TARGET_COLUMN, seed=0)


@pytest.mark.parametrize("frac", [0.0, 1.0, -0.1, 1.5])
def test_invalid_holdout_fraction_raises(adult_like_df: pd.DataFrame, frac: float) -> None:
    with pytest.raises(ValueError, match="holdout_frac"):
        make_splits(adult_like_df, target=TARGET_COLUMN, seed=0, holdout_frac=frac)


def test_too_few_rows_raises() -> None:
    tiny = pd.DataFrame({TARGET_COLUMN: [0, 1, 0]})
    with pytest.raises(ValueError, match="at least 10 rows"):
        make_splits(tiny, target=TARGET_COLUMN, seed=0)


def test_returns_splits_dataclass(adult_like_df: pd.DataFrame) -> None:
    out = make_splits(adult_like_df, target=TARGET_COLUMN, seed=0)
    assert isinstance(out, Splits)
