"""Deterministic, stratified train/val/holdout splitter.

The same ``(df, seed)`` pair always yields the same indices. Holdout is split
off first and never used for hyperparameter selection — it is reserved for
the evaluation gates and per-slice metrics.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Splits:
    """Three disjoint partitions of a dataset."""

    train: pd.DataFrame
    val: pd.DataFrame
    holdout: pd.DataFrame

    @property
    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "holdout": len(self.holdout)}


def make_splits(
    df: pd.DataFrame,
    *,
    target: str,
    seed: int,
    holdout_frac: float = 0.2,
    val_frac: float = 0.2,
) -> Splits:
    """Split ``df`` into train/val/holdout, stratified on ``target``.

    Parameters
    ----------
    df
        Source frame. Must contain ``target``.
    target
        Column to stratify on (binary classification target).
    seed
        Random seed; same value → same split.
    holdout_frac
        Fraction of ``df`` reserved as holdout (gates only).
    val_frac
        Fraction *of the remainder* used for validation.

    Returns
    -------
    Splits
        Frozen container with three disjoint DataFrames.

    Raises
    ------
    ValueError
        If ``target`` is missing, fractions are out of range, or any split
        would be empty.
    """
    if target not in df.columns:
        raise ValueError(f"target column {target!r} not found in dataframe")
    if not 0 < holdout_frac < 1:
        raise ValueError(f"holdout_frac must be in (0, 1), got {holdout_frac}")
    if not 0 < val_frac < 1:
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")
    if len(df) < 10:
        raise ValueError(f"need at least 10 rows to split, got {len(df)}")

    y = df[target]
    train_val, holdout = train_test_split(
        df, test_size=holdout_frac, stratify=y, random_state=seed, shuffle=True
    )
    train, val = train_test_split(
        train_val,
        test_size=val_frac,
        stratify=train_val[target],
        random_state=seed,
        shuffle=True,
    )

    train = train.reset_index(drop=True)
    val = val.reset_index(drop=True)
    holdout = holdout.reset_index(drop=True)

    if min(len(train), len(val), len(holdout)) == 0:
        raise ValueError(
            f"empty split produced: sizes={ {'train': len(train), 'val': len(val), 'holdout': len(holdout)} }"
        )
    return Splits(train=train, val=val, holdout=holdout)
