"""Unit tests for :mod:`src.drift.runner`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_settings, reload_settings
from src.data import TARGET_COLUMN, save_partition
from src.data.schema import ADULT_CATEGORICAL, ADULT_NUMERIC
from src.drift import runner
from src.drift.runner import (
    EXIT_DRIFT,
    EXIT_ERROR,
    EXIT_OK,
    REPORT_FILENAME,
    run_drift,
)


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> None:
    reload_settings()
    yield
    reload_settings()


@pytest.fixture
def settings_obj():
    return load_settings()


# --------------------------------------------------------------------------- #
# Core orchestration                                                           #
# --------------------------------------------------------------------------- #


def test_no_drift_when_frames_are_identical(
    adult_like_df: pd.DataFrame, settings_obj
) -> None:
    report = run_drift(adult_like_df, adult_like_df.copy(), settings=settings_obj)

    assert report["summary"]["drift_triggered"] is False
    assert report["summary"]["n_features_drifted"] == 0
    assert report["summary"]["target_drifted"] is False
    assert report["reference_hash"] == report["current_hash"]


def test_each_feature_has_expected_detectors(
    adult_like_df: pd.DataFrame, settings_obj
) -> None:
    report = run_drift(adult_like_df, adult_like_df, settings=settings_obj)

    for name in ADULT_NUMERIC:
        detectors = report["features"][name]["detectors"]
        assert set(detectors) == {"psi", "ks", "jsd"}
        assert report["features"][name]["dtype"] == "numeric"

    for name in ADULT_CATEGORICAL:
        detectors = report["features"][name]["detectors"]
        assert set(detectors) == {"psi", "jsd"}
        assert report["features"][name]["dtype"] == "categorical"


def test_numeric_shift_triggers_feature_drift(
    adult_like_df: pd.DataFrame, settings_obj
) -> None:
    shifted = adult_like_df.copy()
    shifted["age"] = shifted["age"] + 30  # large shift

    report = run_drift(adult_like_df, shifted, settings=settings_obj)
    assert report["features"]["age"]["any_drifted"] is True
    assert "age" in report["summary"]["drifted_features"]


def test_categorical_new_category_triggers_feature_drift(
    adult_like_df: pd.DataFrame, settings_obj
) -> None:
    mutated = adult_like_df.copy()
    # Flip a large fraction of `workclass` values to a previously-unseen category.
    mutated.loc[mutated.index[:100], "workclass"] = "Astronaut"

    report = run_drift(adult_like_df, mutated, settings=settings_obj)
    assert report["features"]["workclass"]["any_drifted"] is True


def test_target_drift_alone_triggers_retrain(
    adult_like_df: pd.DataFrame, settings_obj
) -> None:
    """Even a single target-drift event must trigger the pipeline."""
    mutated = adult_like_df.copy()
    # Flip every row's target; massive target shift.
    mutated[TARGET_COLUMN] = 1 - mutated[TARGET_COLUMN]

    report = run_drift(adult_like_df, mutated, settings=settings_obj)
    assert report["target"]["drifted"] is True
    assert report["summary"]["drift_triggered"] is True


def test_min_features_drifted_threshold_respected(
    adult_like_df: pd.DataFrame, settings_obj
) -> None:
    """A single drifted feature must NOT trigger when the config requires >=3."""
    shifted = adult_like_df.copy()
    shifted["age"] = shifted["age"] + 30

    report = run_drift(adult_like_df, shifted, settings=settings_obj)
    assert report["summary"]["n_features_drifted"] >= 1
    # params.yaml sets min_features_drifted=3 and target unchanged → no trigger.
    assert report["summary"]["target_drifted"] is False
    assert report["summary"]["drift_triggered"] is False


def test_many_features_drift_triggers_retrain(
    adult_like_df: pd.DataFrame, settings_obj
) -> None:
    shifted = adult_like_df.copy()
    for col in ("age", "hours_per_week", "capital_gain", "education_num"):
        shifted[col] = shifted[col] + int(shifted[col].std() * 5 + 1)

    report = run_drift(adult_like_df, shifted, settings=settings_obj)
    assert report["summary"]["n_features_drifted"] >= settings_obj.drift.min_features_drifted
    assert report["summary"]["drift_triggered"] is True


def test_missing_target_raises(adult_like_df: pd.DataFrame, settings_obj) -> None:
    with pytest.raises(ValueError, match="target column"):
        run_drift(
            adult_like_df.drop(columns=[TARGET_COLUMN]),
            adult_like_df,
            settings=settings_obj,
        )


def test_report_is_byte_reproducible(
    adult_like_df: pd.DataFrame, settings_obj, tmp_path: Path
) -> None:
    """Two runs with identical inputs produce identical JSON (modulo timestamp)."""
    a = run_drift(adult_like_df, adult_like_df.copy(), settings=settings_obj)
    b = run_drift(adult_like_df, adult_like_df.copy(), settings=settings_obj)
    a.pop("timestamp")
    b.pop("timestamp")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_report_records_config_snapshot(
    adult_like_df: pd.DataFrame, settings_obj
) -> None:
    report = run_drift(adult_like_df, adult_like_df, settings=settings_obj)
    assert report["config"]["psi_threshold"] == settings_obj.drift.psi_threshold
    assert report["config"]["ks_pvalue"] == settings_obj.drift.ks_pvalue
    assert report["config"]["min_features_drifted"] == settings_obj.drift.min_features_drifted


def test_evidently_skipped_by_default(adult_like_df: pd.DataFrame, settings_obj) -> None:
    report = run_drift(adult_like_df, adult_like_df, settings=settings_obj)
    assert report["evidently"]["status"] == "skipped"


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #


@pytest.fixture
def partition_paths(tmp_path: Path, adult_like_df: pd.DataFrame) -> tuple[Path, Path, Path]:
    ref = tmp_path / "ref.parquet"
    cur = tmp_path / "cur.parquet"
    save_partition(adult_like_df, ref)
    save_partition(adult_like_df.copy(), cur)
    return ref, cur, tmp_path / "out"


def test_cli_exits_zero_when_no_drift(
    partition_paths: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    ref, cur, out = partition_paths
    rc = runner.main(["--reference", str(ref), "--current", str(cur), "--out", str(out)])
    assert rc == EXIT_OK
    assert (out / REPORT_FILENAME).exists()
    assert "triggered=False" in capsys.readouterr().out


def test_cli_exits_two_on_drift(
    tmp_path: Path, adult_like_df: pd.DataFrame, capsys: pytest.CaptureFixture[str]
) -> None:
    ref = tmp_path / "ref.parquet"
    cur = tmp_path / "cur.parquet"
    save_partition(adult_like_df, ref)

    shifted = adult_like_df.copy()
    shifted[TARGET_COLUMN] = 1 - shifted[TARGET_COLUMN]  # guaranteed target drift
    save_partition(shifted, cur)

    out = tmp_path / "out"
    rc = runner.main(["--reference", str(ref), "--current", str(cur), "--out", str(out)])
    assert rc == EXIT_DRIFT

    report = json.loads((out / REPORT_FILENAME).read_text(encoding="utf-8"))
    assert report["summary"]["drift_triggered"] is True


def test_cli_exits_one_when_input_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = runner.main(
        [
            "--reference",
            str(tmp_path / "nope_ref.parquet"),
            "--current",
            str(tmp_path / "nope_cur.parquet"),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert rc == EXIT_ERROR
    err = capsys.readouterr().err
    assert "error" in err.lower()


def test_cli_writes_valid_json(
    partition_paths: tuple[Path, Path, Path],
) -> None:
    ref, cur, out = partition_paths
    runner.main(["--reference", str(ref), "--current", str(cur), "--out", str(out)])
    report = json.loads((out / REPORT_FILENAME).read_text(encoding="utf-8"))

    assert {"timestamp", "reference_hash", "current_hash", "features", "target", "summary"} <= set(
        report
    )
    assert len(report["features"]) >= 1
    assert "any_drifted" in next(iter(report["features"].values()))
