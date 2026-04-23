"""Local compute backend — runs the trainer in-process.

Use for unit tests, local development, and single-node CI runners. For
multi-node or managed compute, swap in :mod:`src.training.backends.sagemaker`
or :mod:`src.training.backends.vertex`.
"""

from __future__ import annotations

import pandas as pd

from src.training.backends.base import RunResult, TrainingJob
from src.training.trainer import save_model, train


class LocalBackend:
    """Executes a :class:`TrainingJob` synchronously in the current process."""

    def submit(self, job: TrainingJob) -> RunResult:
        train_df = pd.read_parquet(job.train_path)
        val_df = pd.read_parquet(job.val_path)

        model = train(train_df, val_df, seed=job.seed, params=job.params)
        model_path, _ = save_model(model, job.output_dir)

        return RunResult(
            model_path=model_path,
            metrics=dict(model.metrics),
            run_id=None,
            extra={"n_train": model.n_train, "n_val": model.n_val, "seed": model.seed},
        )

