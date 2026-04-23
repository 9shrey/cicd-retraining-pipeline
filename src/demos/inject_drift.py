"""Demo CLI: inject a drifted batch into ``data/incoming/``.

Usage::

    python -m src.demos.inject_drift \
        [--reference data/reference/reference.parquet] \
        [--out data/incoming/current.parquet] \
        [--n 2000] [--seed 0] \
        [--severity mild|severe]

The point is to give the drift workflow a deterministic, schema-valid
"current" partition that *will* trigger the configured PSI/KS/JSD thresholds
in :mod:`src.config.settings.DriftConfig`. Used by ``make demo-drift`` and
the integration smoke test for the retraining pipeline.

What "drift" means here
-----------------------
We resample rows from the reference partition and apply targeted, controlled
shifts on a handful of features so the drift report fires more than
``drift.min_features_drifted`` detectors *and* the target distribution moves
past ``drift.target_drift_psi``:

* ``age``            — additive shift of +5 (mild) / +12 (severe) years, clipped to schema bounds
* ``hours_per_week`` — additive shift of +5 / +15 hours
* ``capital_gain``   — multiplicative scale of 2x / 5x
* ``education``      — bias the categorical mix toward ``"Masters"`` (replace 25% / 60% of rows)
* ``income_gt_50k``  — flip a fraction of negative labels to positive (10% / 30%)

The output is validated against the schema before being written, so any
clipping/conversion mistakes fail loudly here rather than in the drift runner.

Exits 0 on success, 1 on any error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src.data.hashing import dataset_hash
from src.data.loaders import load_partition, save_partition
from src.data.schema import TARGET_COLUMN, validate

Severity = Literal["mild", "severe"]

# Severity-tuned shift parameters.
_SHIFTS: dict[Severity, dict[str, float]] = {
    "mild": {
        "age_add": 5,
        "hours_add": 5,
        "capital_scale": 2.0,
        "education_bias_frac": 0.25,
        "label_flip_frac": 0.10,
    },
    "severe": {
        "age_add": 12,
        "hours_add": 15,
        "capital_scale": 5.0,
        "education_bias_frac": 0.60,
        "label_flip_frac": 0.30,
    },
}


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inject a drifted batch for demos.")
    p.add_argument(
        "--reference",
        type=Path,
        default=Path("data/reference/reference.parquet"),
    )
    p.add_argument(
        "--out", type=Path, default=Path("data/incoming/current.parquet")
    )
    p.add_argument("--n", type=int, default=2000, help="Output row count.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--severity",
        choices=["mild", "severe"],
        default="severe",
        help="How aggressive the shift is. 'severe' is what demo-drift uses.",
    )
    return p.parse_args(argv)


def inject_drift(
    reference: pd.DataFrame,
    *,
    n: int,
    seed: int,
    severity: Severity = "severe",
) -> pd.DataFrame:
    """Return a drifted resample of ``reference`` of length ``n``.

    Pure function — no I/O. Tests pin behaviour against this surface.
    """
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    if reference.empty:
        raise ValueError("reference dataframe is empty")

    params = _SHIFTS[severity]
    rng = np.random.default_rng(seed)

    sampled = reference.sample(n=n, replace=True, random_state=seed).reset_index(
        drop=True
    )

    # Numeric shifts (clipped to schema bounds).
    sampled["age"] = np.clip(
        sampled["age"].to_numpy() + int(params["age_add"]), 0, 120
    ).astype(int)
    sampled["hours_per_week"] = np.clip(
        sampled["hours_per_week"].to_numpy() + int(params["hours_add"]), 0, 168
    ).astype(int)
    sampled["capital_gain"] = np.clip(
        (sampled["capital_gain"].to_numpy() * params["capital_scale"]).round(),
        0, None,
    ).astype(int)

    # Categorical bias toward "Masters".
    bias_n = int(params["education_bias_frac"] * len(sampled))
    if bias_n:
        idx = rng.choice(len(sampled), size=bias_n, replace=False)
        sampled.loc[idx, "education"] = "Masters"

    # Target drift: flip a fraction of negatives to positives.
    flip_frac = float(params["label_flip_frac"])
    if flip_frac > 0:
        neg_idx = sampled.index[sampled[TARGET_COLUMN] == 0].to_numpy()
        flip_n = int(flip_frac * len(neg_idx))
        if flip_n:
            chosen = rng.choice(neg_idx, size=flip_n, replace=False)
            sampled.loc[chosen, TARGET_COLUMN] = 1

    return validate(sampled)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        reference = load_partition(args.reference)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"error loading reference: {exc}", file=sys.stderr)
        return 1

    try:
        drifted = inject_drift(
            reference, n=args.n, seed=args.seed, severity=args.severity
        )
    except ValueError as exc:
        print(f"error injecting drift: {exc}", file=sys.stderr)
        return 1

    out_path = save_partition(drifted, args.out)
    print(
        f"wrote {out_path} ({len(drifted):,} rows) "
        f"severity={args.severity} sha256={dataset_hash(drifted)}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
