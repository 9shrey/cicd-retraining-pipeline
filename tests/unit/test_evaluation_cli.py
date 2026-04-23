"""CLI tests for `python -m src.evaluation.run`."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

from src.data.loaders import save_partition
from src.evaluation.run import main as eval_main
from src.training.trainer import save_model, train


@pytest.fixture
def trained_model_artifacts(
    tmp_path: Path, adult_like_df: pd.DataFrame
) -> tuple[Path, Path]:
    """Train a tiny model and write a holdout partition; return their paths."""
    df = adult_like_df.copy()
    train_df = df.iloc[:140].reset_index(drop=True)
    val_df = df.iloc[140:170].reset_index(drop=True)
    holdout_df = df.iloc[170:].reset_index(drop=True)

    model = train(train_df, val_df, seed=0)
    out_dir = tmp_path / "model"
    model_path, _ = save_model(model, out_dir)

    holdout_path = tmp_path / "holdout.parquet"
    save_partition(holdout_df, holdout_path)
    return model_path, holdout_path


def test_eval_writes_report_with_metrics_and_gate(
    tmp_path: Path, trained_model_artifacts: tuple[Path, Path]
) -> None:
    model_path, holdout_path = trained_model_artifacts
    out = tmp_path / "eval"
    rc = eval_main(
        ["--model", str(model_path), "--holdout", str(holdout_path), "--out", str(out)]
    )
    assert rc == 0

    report = json.loads((out / "eval_report.json").read_text(encoding="utf-8"))
    assert report["n_holdout"] == 30
    for key in ("auc", "f1", "brier", "ece", "logloss"):
        assert key in report["metrics"]
    assert isinstance(report["gate"]["passed"], bool)
    assert isinstance(report["gate"]["reasons"], list)
    # Joblib model can be re-loaded — sanity check artifact compatibility.
    assert joblib.load(model_path) is not None


def test_eval_includes_per_slice_for_protected_columns(
    tmp_path: Path, trained_model_artifacts: tuple[Path, Path]
) -> None:
    model_path, holdout_path = trained_model_artifacts
    out = tmp_path / "eval"
    assert eval_main(
        ["--model", str(model_path), "--holdout", str(holdout_path), "--out", str(out)]
    ) == 0
    report = json.loads((out / "eval_report.json").read_text(encoding="utf-8"))
    # `data.protected_slices` defaults to ['sex', 'race']; both present in fixture.
    assert "sex" in report["per_slice"]
    assert "race" in report["per_slice"]


def test_eval_missing_model_returns_1(tmp_path: Path) -> None:
    rc = eval_main(
        ["--model", str(tmp_path / "nope.joblib"),
         "--holdout", str(tmp_path / "nope.parquet"),
         "--out", str(tmp_path / "out")]
    )
    assert rc == 1
