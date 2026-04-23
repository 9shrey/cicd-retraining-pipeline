"""Unit tests for :mod:`src.training.backends`."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data import save_partition
from src.training.backends import (
    LocalBackend,
    RunResult,
    SageMakerBackend,
    TrainingBackend,
    TrainingJob,
    VertexBackend,
)

FAST_PARAMS = {"n_estimators": 20, "max_depth": 3}


@pytest.fixture
def job(adult_like_df: pd.DataFrame, tmp_path: Path) -> TrainingJob:
    train_path = tmp_path / "train.parquet"
    val_path = tmp_path / "val.parquet"
    save_partition(adult_like_df.iloc[:160].copy(), train_path)
    save_partition(adult_like_df.iloc[160:].copy(), val_path)
    return TrainingJob(
        train_path=train_path,
        val_path=val_path,
        output_dir=tmp_path / "out",
        seed=42,
        params=FAST_PARAMS,
        run_name="unit-test",
    )


def test_every_backend_satisfies_protocol() -> None:
    for backend_cls in (LocalBackend, SageMakerBackend, VertexBackend):
        assert isinstance(backend_cls(), TrainingBackend)


def test_local_backend_round_trip(job: TrainingJob) -> None:
    result = LocalBackend().submit(job)

    assert isinstance(result, RunResult)
    assert result.model_path.exists()
    assert result.model_path.name == "model.joblib"
    assert {"auc", "f1", "brier", "logloss"} <= set(result.metrics)
    assert result.extra["seed"] == 42
    assert result.extra["n_train"] == 160


def test_training_job_is_frozen(job: TrainingJob) -> None:
    with pytest.raises(AttributeError):
        job.seed = 7  # type: ignore[misc]


def test_sagemaker_backend_requires_config(job: TrainingJob) -> None:
    from src.training.backends import SageMakerError

    backend = SageMakerBackend(
        sagemaker_client=object(), s3_client=object()
    )
    with pytest.raises(SageMakerError, match="requires a SageMakerConfig"):
        backend.submit(job)


def test_vertex_backend_is_not_implemented(job: TrainingJob) -> None:
    with pytest.raises(NotImplementedError):
        VertexBackend().submit(job)
