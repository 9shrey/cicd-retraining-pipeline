"""Training package.

- `trainer.py`        : sklearn/xgboost trainer with deterministic seeds.
- `mlflow_logger.py`  : MLflow run helpers (params, metrics, dataset hash, git SHA).
- `backends/`         : compute backends (local / sagemaker / vertex).
"""

from src.training.backends import (
    LocalBackend,
    RunResult,
    TrainingBackend,
    TrainingJob,
)
from src.training.trainer import (
    METRICS_FILENAME,
    MODEL_FILENAME,
    TrainedModel,
    build_pipeline,
    save_model,
    train,
)

__all__ = [
    "LocalBackend",
    "METRICS_FILENAME",
    "MODEL_FILENAME",
    "RunResult",
    "TrainedModel",
    "TrainingBackend",
    "TrainingJob",
    "build_pipeline",
    "save_model",
    "train",
]

