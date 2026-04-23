"""Deterministic XGBoost trainer for the UCI Adult task.

Public surface
--------------
- :func:`build_pipeline`  — sklearn :class:`Pipeline` wrapping a
  :class:`ColumnTransformer` preprocessor and an :class:`XGBClassifier`.
- :func:`train`           — fit on a training partition, evaluate on a
  validation partition, return a :class:`TrainedModel`.
- :func:`save_model`      — atomic joblib dump of the fitted pipeline.
- :func:`main`            — CLI wrapper suitable for subprocess-based backends.

Design notes
------------
- A single ``sklearn.Pipeline`` is the artifact. Preprocessing is baked in so
  the inference path cannot accidentally drift from the training preprocessor
  (a common MLOps outage source).
- The classifier is :class:`XGBClassifier` (sklearn API), not a raw booster,
  so ``predict_proba`` is available and joblib round-trips cleanly.
- Determinism: we set ``random_state`` on the classifier, fix
  ``np.random.seed``, and use single-threaded XGBoost
  (``n_jobs=1`` + ``tree_method="hist"``). Multi-threaded hist is non-
  deterministic across CPU counts.
- Metrics computed on the validation split: AUC, F1 @ 0.5, Brier, log-loss.
  Calibration / slice metrics live in :mod:`src.evaluation` — keep concerns
  separate.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from src.data import TARGET_COLUMN
from src.data.schema import ADULT_CATEGORICAL, ADULT_NUMERIC

MODEL_FILENAME = "model.joblib"
METRICS_FILENAME = "metrics.json"


# --------------------------------------------------------------------------- #
# Containers                                                                   #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class TrainedModel:
    """Fitted pipeline plus validation metrics."""

    pipeline: Pipeline
    metrics: Mapping[str, float]
    seed: int
    n_train: int
    n_val: int


# --------------------------------------------------------------------------- #
# Pipeline factory                                                             #
# --------------------------------------------------------------------------- #


def _default_xgb_params(seed: int) -> dict[str, Any]:
    return {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.1,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 1,
        "reg_lambda": 1.0,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "n_jobs": 1,  # determinism over speed
        "random_state": seed,
    }


def build_pipeline(
    *,
    seed: int,
    params: Mapping[str, Any] | None = None,
    numeric: tuple[str, ...] = ADULT_NUMERIC,
    categorical: tuple[str, ...] = ADULT_CATEGORICAL,
) -> Pipeline:
    """Construct the preprocessing + classifier pipeline.

    ``params`` overrides any keys in the default XGBoost config.
    """
    xgb_params = {**_default_xgb_params(seed), **(params or {})}

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(numeric)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(categorical),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    classifier = XGBClassifier(**xgb_params)
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


# --------------------------------------------------------------------------- #
# Fit                                                                          #
# --------------------------------------------------------------------------- #


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"partition missing target column {TARGET_COLUMN!r}")
    y = df[TARGET_COLUMN].to_numpy().astype(int)
    X = df.drop(columns=[TARGET_COLUMN])
    return X, y


def _validation_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    y_pred = (y_proba >= 0.5).astype(int)
    return {
        "auc": float(roc_auc_score(y_true, y_proba)),
        "f1": float(f1_score(y_true, y_pred)),
        "brier": float(brier_score_loss(y_true, y_proba)),
        "logloss": float(log_loss(y_true, y_proba, labels=[0, 1])),
    }


def train(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    seed: int,
    params: Mapping[str, Any] | None = None,
) -> TrainedModel:
    """Fit a pipeline on ``train_df`` and score it on ``val_df``.

    Both frames must contain the target column :data:`TARGET_COLUMN`.
    """
    _seed_everything(seed)

    X_train, y_train = _split_xy(train_df)
    X_val, y_val = _split_xy(val_df)

    pipeline = build_pipeline(seed=seed, params=params)
    pipeline.fit(X_train, y_train)

    y_proba = pipeline.predict_proba(X_val)[:, 1]
    metrics = _validation_metrics(y_val, y_proba)

    return TrainedModel(
        pipeline=pipeline,
        metrics=metrics,
        seed=seed,
        n_train=int(len(train_df)),
        n_val=int(len(val_df)),
    )


# --------------------------------------------------------------------------- #
# Persistence                                                                  #
# --------------------------------------------------------------------------- #


def save_model(model: TrainedModel, out_dir: Path) -> tuple[Path, Path]:
    """Atomically write ``model.joblib`` and ``metrics.json`` under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / MODEL_FILENAME
    metrics_path = out_dir / METRICS_FILENAME

    tmp_model = model_path.with_suffix(model_path.suffix + ".tmp")
    tmp_metrics = metrics_path.with_suffix(metrics_path.suffix + ".tmp")

    joblib.dump(model.pipeline, tmp_model)
    tmp_metrics.write_text(
        json.dumps(
            {
                "metrics": dict(model.metrics),
                "seed": model.seed,
                "n_train": model.n_train,
                "n_val": model.n_val,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    os.replace(tmp_model, model_path)
    os.replace(tmp_metrics, metrics_path)
    return model_path, metrics_path


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train UCI-Adult XGBoost model")
    p.add_argument("--train", type=Path, required=True, help="Path to training parquet")
    p.add_argument("--val", type=Path, required=True, help="Path to validation parquet")
    p.add_argument("--out", type=Path, required=True, help="Output directory")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        train_df = pd.read_parquet(args.train)
        val_df = pd.read_parquet(args.val)
    except FileNotFoundError as exc:
        print(f"error loading inputs: {exc}", file=sys.stderr)
        return 1

    model = train(train_df, val_df, seed=args.seed)
    model_path, metrics_path = save_model(model, args.out)
    print(f"wrote {model_path} and {metrics_path}; metrics={dict(model.metrics)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
