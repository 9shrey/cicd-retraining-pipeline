"""CLI: snapshot a baseline reference distribution.

Usage::

    python -m src.data.seed_reference [--cache-dir data/raw] [--out data/reference]

Idempotent: if ``<out>/reference.parquet`` already exists, exits 0 without work
unless ``--force`` is passed. The stored hash is logged so downstream tooling
can pin to a specific reference snapshot.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.data.hashing import dataset_hash
from src.data.loaders import load_adult, save_partition

REFERENCE_FILENAME = "reference.parquet"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Snapshot reference data partition.")
    p.add_argument("--cache-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/reference"))
    p.add_argument("--force", action="store_true", help="Overwrite an existing snapshot.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    target = args.out / REFERENCE_FILENAME

    if target.exists() and not args.force:
        print(f"reference snapshot already exists: {target} (use --force to overwrite)")
        return 0

    df = load_adult(cache_dir=args.cache_dir)
    save_partition(df, target)
    digest = dataset_hash(df)
    print(f"wrote {target} ({len(df):,} rows) sha256={digest}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
