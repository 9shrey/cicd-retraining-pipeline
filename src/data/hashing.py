"""Stable, content-addressable hashing for DataFrames.

Used to tag every training run, drift report, and promotion record with the
exact dataset version that produced it. The hash MUST be invariant to:

* row order
* column order
* the pandas index

…and MUST change when any cell value or dtype changes.

We achieve this by sorting columns, sorting rows by all columns, resetting
the index, then hashing the canonical CSV bytes. CSV is chosen over parquet
because parquet output is non-deterministic across versions (timestamps,
compression metadata).
"""

from __future__ import annotations

import hashlib
import io

import pandas as pd


def dataset_hash(df: pd.DataFrame) -> str:
    """Return a SHA-256 hex digest of ``df``'s canonical content."""
    if df.empty:
        return hashlib.sha256(b"").hexdigest()

    cols_sorted = sorted(df.columns)
    canonical = (
        df.loc[:, cols_sorted]
        .sort_values(by=cols_sorted, kind="mergesort")
        .reset_index(drop=True)
    )

    buf = io.StringIO()
    canonical.to_csv(buf, index=False, lineterminator="\n", float_format="%.12g")
    return hashlib.sha256(buf.getvalue().encode("utf-8")).hexdigest()
