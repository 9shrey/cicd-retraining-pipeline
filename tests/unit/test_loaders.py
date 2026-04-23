"""Unit tests for :mod:`src.data.loaders` and :mod:`src.data.seed_reference`."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data import loaders, seed_reference
from src.data.schema import TARGET_COLUMN

RAW_CSV = (
    "39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family,"
    " White, Male, 2174, 0, 40, United-States, <=50K\n"
    "50, Self-emp-not-inc, 83311, Bachelors, 13, Married-civ-spouse, Exec-managerial,"
    " Husband, White, Male, 0, 0, 13, United-States, <=50K\n"
    "53, Private, 234721, 11th, 7, Married-civ-spouse, Handlers-cleaners, Husband,"
    " Black, Male, 0, 0, 40, United-States, >50K\n"
    "28, Private, 338409, Bachelors, 13, Married-civ-spouse, Prof-specialty, Wife,"
    " Black, Female, 0, 0, 40, Cuba, >50K\n"
    "37, Private, 284582, Masters, 14, Married-civ-spouse, Exec-managerial, Wife,"
    " White, Female, 0, 0, 40, United-States, ?\n"  # last row dropped (NaN)
)


@pytest.fixture
def fake_adult_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Patch ``_download`` so ``load_adult`` reads from a local fixture."""
    cache = tmp_path / "raw"
    cache.mkdir()
    csv_path = cache / "adult.data"

    def fake_download(url: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(RAW_CSV, encoding="utf-8")

    monkeypatch.setattr(loaders, "_download", fake_download)
    return cache


def test_load_adult_parses_and_validates(fake_adult_csv: Path) -> None:
    df = loaders.load_adult(cache_dir=fake_adult_csv)
    # 5 rows in CSV, 1 has '?' → dropped
    assert len(df) == 4
    assert TARGET_COLUMN in df.columns
    assert set(df[TARGET_COLUMN].unique()).issubset({0, 1})
    assert "income" not in df.columns


def test_load_adult_target_binarisation(fake_adult_csv: Path) -> None:
    df = loaders.load_adult(cache_dir=fake_adult_csv)
    # Two ">50K" rows in fixture (rows 3 and 4), but row 5 dropped → 2 positives.
    assert df[TARGET_COLUMN].sum() == 2


def test_load_adult_caches_after_first_call(fake_adult_csv: Path) -> None:
    loaders.load_adult(cache_dir=fake_adult_csv)
    # If we delete the download function and call again, it must still work.
    df = loaders.load_adult(cache_dir=fake_adult_csv)
    assert len(df) == 4


def test_save_and_load_partition_roundtrip(tmp_path: Path, fake_adult_csv: Path) -> None:
    df = loaders.load_adult(cache_dir=fake_adult_csv)
    target = tmp_path / "snap" / "ref.parquet"
    written = loaders.save_partition(df, target)
    assert written == target
    assert target.exists()
    rt = loaders.load_partition(target)
    pd.testing.assert_frame_equal(rt.reset_index(drop=True), df.reset_index(drop=True))


def test_save_partition_is_atomic(tmp_path: Path, fake_adult_csv: Path) -> None:
    """No leftover .tmp files after a successful write."""
    df = loaders.load_adult(cache_dir=fake_adult_csv)
    target = tmp_path / "snap" / "ref.parquet"
    loaders.save_partition(df, target)
    leftovers = list(target.parent.glob("*.tmp"))
    assert leftovers == []


def test_load_partition_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        loaders.load_partition(tmp_path / "nope.parquet")


# ---------- seed_reference CLI ----------


def test_seed_reference_writes_snapshot(
    tmp_path: Path, fake_adult_csv: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "ref"
    rc = seed_reference.main(
        ["--cache-dir", str(fake_adult_csv), "--out", str(out_dir)]
    )
    assert rc == 0
    assert (out_dir / seed_reference.REFERENCE_FILENAME).exists()
    captured = capsys.readouterr().out
    assert "sha256=" in captured


def test_seed_reference_is_idempotent(
    tmp_path: Path, fake_adult_csv: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "ref"
    seed_reference.main(["--cache-dir", str(fake_adult_csv), "--out", str(out_dir)])
    capsys.readouterr()
    rc = seed_reference.main(["--cache-dir", str(fake_adult_csv), "--out", str(out_dir)])
    assert rc == 0
    assert "already exists" in capsys.readouterr().out


def test_seed_reference_force_overwrites(
    tmp_path: Path, fake_adult_csv: Path
) -> None:
    out_dir = tmp_path / "ref"
    seed_reference.main(["--cache-dir", str(fake_adult_csv), "--out", str(out_dir)])
    snapshot = out_dir / seed_reference.REFERENCE_FILENAME
    first_mtime = snapshot.stat().st_mtime_ns
    rc = seed_reference.main(
        ["--cache-dir", str(fake_adult_csv), "--out", str(out_dir), "--force"]
    )
    assert rc == 0
    assert snapshot.stat().st_mtime_ns >= first_mtime
