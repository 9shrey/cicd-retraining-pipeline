"""CLI: split a reference parquet into train / val / holdout partitions.

Usage::

    python -m src.data.split \
        --in data/reference/reference.parquet \
        --out data/processed \
        [--seed 42] [--holdout-frac 0.2] [--val-frac 0.2]

Writes ``train.parquet``, ``val.parquet``, ``holdout.parquet`` under ``--out``
plus a ``split_manifest.json`` recording sizes, seed, and the input dataset
hash for reproducibility / DVC dependency tracking.

Exits 0 on success, 1 on any error (missing input, invalid fractions, etc.).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import load_settings
from src.data.hashing import dataset_hash
from src.data.loaders import load_partition, save_partition
from src.data.splitters import make_splits

MANIFEST_FILENAME = "split_manifest.json"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Split reference data into train/val/holdout.")
    p.add_argument(
        "--in",
        dest="input",
        type=Path,
        default=Path("data/reference/reference.parquet"),
        help="Input parquet partition (validated against the schema).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed"),
        help="Directory to write {train,val,holdout}.parquet into.",
    )
    p.add_argument("--seed", type=int, default=None, help="Override training.seed from params.yaml.")
    p.add_argument("--holdout-frac", type=float, default=0.2)
    p.add_argument("--val-frac", type=float, default=0.2)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        settings = load_settings()
        df = load_partition(args.input)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # schema, etc.
        print(f"error loading input: {exc}", file=sys.stderr)
        return 1

    seed = args.seed if args.seed is not None else settings.training.seed
    target = settings.data.target

    try:
        splits = make_splits(
            df,
            target=target,
            seed=seed,
            holdout_frac=args.holdout_frac,
            val_frac=args.val_frac,
        )
    except ValueError as exc:
        print(f"error splitting: {exc}", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    train_path = save_partition(splits.train, args.out / "train.parquet")
    val_path = save_partition(splits.val, args.out / "val.parquet")
    holdout_path = save_partition(splits.holdout, args.out / "holdout.parquet")

    manifest = {
        "input": str(args.input),
        "input_sha256": dataset_hash(df),
        "seed": int(seed),
        "target": target,
        "holdout_frac": float(args.holdout_frac),
        "val_frac": float(args.val_frac),
        "sizes": splits.sizes,
        "outputs": {
            "train": str(train_path),
            "val": str(val_path),
            "holdout": str(holdout_path),
        },
    }
    manifest_path = args.out / MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {train_path}, {val_path}, {holdout_path} "
        f"(sizes={splits.sizes}) seed={seed}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
