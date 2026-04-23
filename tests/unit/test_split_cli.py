"""CLI tests for the `python -m src.data.split` shim."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.data.loaders import save_partition
from src.data.schema import TARGET_COLUMN
from src.data.split import main as split_main


@pytest.fixture
def reference_parquet(tmp_path: Path, adult_like_df: pd.DataFrame) -> Path:
    p = tmp_path / "reference.parquet"
    save_partition(adult_like_df, p)
    return p


def test_split_writes_three_partitions_and_manifest(
    tmp_path: Path, reference_parquet: Path
) -> None:
    out = tmp_path / "processed"
    rc = split_main(["--in", str(reference_parquet), "--out", str(out), "--seed", "7"])
    assert rc == 0

    train = pd.read_parquet(out / "train.parquet")
    val = pd.read_parquet(out / "val.parquet")
    holdout = pd.read_parquet(out / "holdout.parquet")
    manifest = json.loads((out / "split_manifest.json").read_text(encoding="utf-8"))

    # Disjoint sums to original size.
    assert len(train) + len(val) + len(holdout) == 200
    assert manifest["seed"] == 7
    assert manifest["target"] == TARGET_COLUMN
    assert set(manifest["sizes"]) == {"train", "val", "holdout"}
    assert manifest["sizes"]["train"] == len(train)
    assert "input_sha256" in manifest
    # Stratification preserves the positive rate within tolerance.
    pos_rate = train[TARGET_COLUMN].mean()
    assert 0.15 < pos_rate < 0.35


def test_split_is_deterministic_under_same_seed(
    tmp_path: Path, reference_parquet: Path
) -> None:
    a = tmp_path / "a"
    b = tmp_path / "b"
    assert split_main(["--in", str(reference_parquet), "--out", str(a), "--seed", "11"]) == 0
    assert split_main(["--in", str(reference_parquet), "--out", str(b), "--seed", "11"]) == 0

    pd.testing.assert_frame_equal(
        pd.read_parquet(a / "train.parquet").reset_index(drop=True),
        pd.read_parquet(b / "train.parquet").reset_index(drop=True),
    )


def test_split_missing_input_returns_1(tmp_path: Path) -> None:
    rc = split_main(
        ["--in", str(tmp_path / "nope.parquet"), "--out", str(tmp_path / "out")]
    )
    assert rc == 1


def test_split_module_is_runnable(tmp_path: Path, reference_parquet: Path) -> None:
    """`python -m src.data.split` resolves and executes (smoke)."""
    out = tmp_path / "processed"
    proc = subprocess.run(
        [sys.executable, "-m", "src.data.split",
         "--in", str(reference_parquet), "--out", str(out), "--seed", "3"],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out / "train.parquet").exists()
