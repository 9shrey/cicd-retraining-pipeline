"""Unit tests for :mod:`src.training.trainer`."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data import TARGET_COLUMN
from src.training.trainer import (
    METRICS_FILENAME,
    MODEL_FILENAME,
    build_pipeline,
    save_model,
    train,
)

# Keep trainer tests fast: tiny forests, no subsampling quirks.
FAST_PARAMS = {"n_estimators": 20, "max_depth": 3}


@pytest.fixture
def split(adult_like_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Deterministic 80/20 split on a shuffled copy.
    df = adult_like_df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    cut = int(len(df) * 0.8)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


# --------------------------------------------------------------------------- #
# Pipeline factory                                                             #
# --------------------------------------------------------------------------- #


def test_build_pipeline_has_preprocessor_and_classifier() -> None:
    pipe = build_pipeline(seed=42, params=FAST_PARAMS)
    assert [name for name, _ in pipe.steps] == ["preprocessor", "classifier"]


def test_build_pipeline_params_override_defaults() -> None:
    pipe = build_pipeline(seed=42, params={"n_estimators": 7})
    assert pipe.named_steps["classifier"].get_params()["n_estimators"] == 7


# --------------------------------------------------------------------------- #
# Train                                                                        #
# --------------------------------------------------------------------------- #


def test_train_returns_metrics_in_valid_ranges(
    split: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    tr, va = split
    model = train(tr, va, seed=42, params=FAST_PARAMS)
    m = model.metrics
    assert 0.0 <= m["auc"] <= 1.0
    assert 0.0 <= m["f1"] <= 1.0
    assert 0.0 <= m["brier"] <= 1.0
    assert m["logloss"] >= 0.0


def test_train_records_split_sizes(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    tr, va = split
    model = train(tr, va, seed=42, params=FAST_PARAMS)
    assert model.n_train == len(tr)
    assert model.n_val == len(va)


def test_train_is_deterministic(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    tr, va = split
    a = train(tr, va, seed=42, params=FAST_PARAMS)
    b = train(tr, va, seed=42, params=FAST_PARAMS)
    assert a.metrics == b.metrics

    Xv = va.drop(columns=[TARGET_COLUMN])
    np.testing.assert_array_equal(
        a.pipeline.predict_proba(Xv)[:, 1],
        b.pipeline.predict_proba(Xv)[:, 1],
    )


def test_different_seeds_produce_different_models(
    split: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    tr, va = split
    a = train(tr, va, seed=1, params=FAST_PARAMS)
    b = train(tr, va, seed=2, params=FAST_PARAMS)
    Xv = va.drop(columns=[TARGET_COLUMN])
    assert not np.array_equal(
        a.pipeline.predict_proba(Xv)[:, 1],
        b.pipeline.predict_proba(Xv)[:, 1],
    )


def test_train_raises_without_target(
    split: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    tr, va = split
    with pytest.raises(ValueError, match="target column"):
        train(tr.drop(columns=[TARGET_COLUMN]), va, seed=42, params=FAST_PARAMS)


# --------------------------------------------------------------------------- #
# Persistence                                                                  #
# --------------------------------------------------------------------------- #


def test_save_model_round_trip(
    split: tuple[pd.DataFrame, pd.DataFrame], tmp_path: Path
) -> None:
    tr, va = split
    model = train(tr, va, seed=42, params=FAST_PARAMS)
    model_path, metrics_path = save_model(model, tmp_path)

    assert model_path == tmp_path / MODEL_FILENAME
    assert metrics_path == tmp_path / METRICS_FILENAME

    loaded = joblib.load(model_path)
    Xv = va.drop(columns=[TARGET_COLUMN])
    np.testing.assert_array_equal(
        loaded.predict_proba(Xv)[:, 1],
        model.pipeline.predict_proba(Xv)[:, 1],
    )

    meta = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert set(meta) == {"metrics", "seed", "n_train", "n_val"}
    assert meta["seed"] == 42
