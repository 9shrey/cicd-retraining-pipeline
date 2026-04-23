"""Shared binning primitives for drift detectors.

Both PSI and JSD need the same reference-anchored binning. Keeping the logic
here means changing the binning strategy (e.g. swapping quantile for a
decision-tree-based binner) only touches one file.

Not part of the public API — module is underscore-prefixed and re-imported by
:mod:`src.drift.psi` and :mod:`src.drift.jsd`.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

BinStrategy = Literal["quantile", "uniform", "categorical"]
ArrayLike = npt.NDArray[np.float64] | pd.Series  # type: ignore[type-arg]


def to_numpy_1d(x: ArrayLike) -> np.ndarray:
    """Coerce input to a 1-D numpy array, dropping NaNs."""
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D input, got shape {arr.shape}")
    if arr.dtype.kind in ("f", "i", "u"):
        arr = arr[~pd.isna(arr)]
    else:
        mask = pd.notna(arr)
        arr = arr[mask]
    return arr


def resolve_strategy(reference: np.ndarray, strategy: BinStrategy | None) -> BinStrategy:
    """Pick a strategy when the caller passed ``None``.

    Object / string / bool dtypes → ``categorical``; numeric → ``quantile``.
    """
    if strategy is not None:
        return strategy
    if reference.dtype.kind in ("O", "U", "S", "b"):
        return "categorical"
    return "quantile"


def numeric_bin_edges(
    reference: np.ndarray, bins: int, strategy: BinStrategy
) -> npt.NDArray[np.float64]:
    """Compute frozen bin edges from the reference distribution.

    Outer edges extended to ±∞ so out-of-range current-side values are captured
    in tail bins rather than dropped.
    """
    if strategy == "quantile":
        quantiles = np.linspace(0.0, 1.0, bins + 1)
        raw = np.unique(np.quantile(reference, quantiles))
    elif strategy == "uniform":
        lo, hi = float(np.min(reference)), float(np.max(reference))
        raw = np.array([lo, hi]) if lo == hi else np.linspace(lo, hi, bins + 1)
    else:  # pragma: no cover — guarded by caller
        raise ValueError(f"Not a numeric strategy: {strategy}")

    raw = raw.astype(np.float64, copy=False)
    if raw.size == 1:
        interior = raw
    elif raw.size == 2:
        interior = np.array([(raw[0] + raw[1]) / 2.0])
    else:
        interior = raw[1:-1]
    return np.concatenate([[-np.inf], interior, [np.inf]])


def numeric_proportions(
    values: np.ndarray, edges: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Bucket ``values`` into ``edges`` and return raw proportions (sum to 1)."""
    counts, _ = np.histogram(values, bins=edges)
    total = counts.sum()
    if total == 0:
        return np.zeros_like(counts, dtype=np.float64)
    return counts.astype(np.float64) / float(total)


def categorical_proportions(
    reference: np.ndarray, current: np.ndarray
) -> tuple[list[str], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Proportions over the union of observed categories (sorted for determinism)."""
    categories = sorted({*map(str, reference.tolist()), *map(str, current.tolist())})
    ref_str = np.asarray([str(v) for v in reference])
    cur_str = np.asarray([str(v) for v in current])

    ref_counts = np.array([(ref_str == c).sum() for c in categories], dtype=np.float64)
    cur_counts = np.array([(cur_str == c).sum() for c in categories], dtype=np.float64)
    ref_total, cur_total = ref_counts.sum(), cur_counts.sum()
    ref_props = ref_counts / ref_total if ref_total > 0 else ref_counts
    cur_props = cur_counts / cur_total if cur_total > 0 else cur_counts
    return categories, ref_props, cur_props


def interval_labels(edges: npt.NDArray[np.float64]) -> list[str]:
    """Render bin edges as ``(lo, hi]`` style labels."""
    labels: list[str] = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        lo_s = "-inf" if np.isneginf(lo) else f"{lo:.6g}"
        hi_s = "inf" if np.isposinf(hi) else f"{hi:.6g}"
        labels.append(f"({lo_s}, {hi_s}]")
    return labels


def compute_proportions(
    reference: ArrayLike,
    current: ArrayLike,
    *,
    bins: int,
    strategy: BinStrategy | None,
) -> tuple[
    BinStrategy,
    list[str],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    int,
    int,
]:
    """End-to-end pipeline: coerce → resolve strategy → bin → return proportions.

    Returns ``(resolved_strategy, bin_labels, ref_props, cur_props, n_ref, n_cur)``.
    Raises :class:`ValueError` on empty inputs or strategy/dtype mismatch.
    """
    ref = to_numpy_1d(reference)
    cur = to_numpy_1d(current)
    if ref.size == 0:
        raise ValueError("`reference` is empty after NaN removal")
    if cur.size == 0:
        raise ValueError("`current` is empty after NaN removal")

    resolved = resolve_strategy(ref, strategy)
    if resolved == "categorical":
        labels, ref_props, cur_props = categorical_proportions(ref, cur)
    else:
        if ref.dtype.kind not in ("f", "i", "u"):
            raise ValueError(
                f"Numeric strategy {resolved!r} requires numeric dtype, got {ref.dtype}"
            )
        edges = numeric_bin_edges(ref.astype(np.float64), bins, resolved)
        ref_props = numeric_proportions(ref.astype(np.float64), edges)
        cur_props = numeric_proportions(cur.astype(np.float64), edges)
        labels = interval_labels(edges)
    return resolved, labels, ref_props, cur_props, int(ref.size), int(cur.size)
