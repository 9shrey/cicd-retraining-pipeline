"""Optional MLflow logging helpers.

MLflow is a *secondary* concern: every training run must still produce a
usable artifact + metrics file locally, whether or not MLflow is reachable.
The functions here therefore *never raise* on MLflow failures — they return
``None`` and log a warning instead.

Public surface
--------------
- :func:`is_available`      — is the ``mlflow`` package importable?
- :func:`get_git_sha`       — current HEAD sha, or ``None`` if not a repo.
- :func:`log_run`           — log params, metrics, artifacts, tags. Returns
  the MLflow run id, or ``None`` when skipped.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

_LOG = logging.getLogger(__name__)


def is_available() -> bool:
    """Return True iff the ``mlflow`` package is importable in this env."""
    try:
        import mlflow  # noqa: F401
    except Exception:  # pragma: no cover - exercised via monkeypatch
        return False
    return True


def get_git_sha(repo_root: Path | None = None) -> str | None:
    """Best-effort ``git rev-parse HEAD``. Returns ``None`` outside a repo."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=str(repo_root) if repo_root else None,
            check=False,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    sha = out.stdout.strip()
    return sha or None


def log_run(
    *,
    run_name: str,
    params: Mapping[str, Any],
    metrics: Mapping[str, float],
    artifacts: Sequence[Path] = (),
    tags: Mapping[str, str] | None = None,
    tracking_uri: str | None = None,
    experiment: str = "retraining",
) -> str | None:
    """Log a run to MLflow. Returns the run id, or ``None`` if MLflow is absent
    or the log call fails.

    The function is wrapped in a broad ``try`` because MLflow errors (bad
    tracking URI, network outage, permission issues) must never break a
    training run — the local model + metrics.json are the source of truth.
    """
    if not is_available():
        _LOG.info("mlflow not available; skipping run logging")
        return None

    try:
        import mlflow  # local import so missing dep is non-fatal

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(dict(params))
            for name, value in metrics.items():
                mlflow.log_metric(name, float(value))
            if tags:
                mlflow.set_tags(dict(tags))
            for artifact in artifacts:
                if artifact.exists():
                    mlflow.log_artifact(str(artifact))
            return run.info.run_id
    except Exception as exc:  # pragma: no cover - guard, not logic
        _LOG.warning("mlflow logging failed: %s", exc)
        return None

