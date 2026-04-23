"""Optional Weights & Biases mirror.

W&B is a *secondary* mirror of the MLflow log: every training run still
produces a usable artifact + metrics.json locally, and MLflow is the primary
tracking backend. The functions here therefore *never raise* on W&B failures
— they return ``None`` and log a warning instead.

Public surface
--------------
- :func:`is_available`  — is the ``wandb`` package importable?
- :func:`is_enabled`    — is W&B mirroring on (env opt-in + package present)?
- :func:`log_run`       — log params, metrics, artifacts, tags. Returns the
  W&B run id, or ``None`` when skipped.

Opt-in is explicit: set ``WANDB_MIRROR_ENABLED=1`` (or pass ``enabled=True``)
to actually contact W&B. The default is off so MLflow stays the single source
of truth in CI and local dev — no surprise network calls.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

_LOG = logging.getLogger(__name__)

ENABLE_ENV = "WANDB_MIRROR_ENABLED"
PROJECT_ENV = "WANDB_PROJECT"
DEFAULT_PROJECT = "mlops-retraining"


def is_available() -> bool:
    """Return ``True`` iff the ``wandb`` package is importable."""
    try:
        import wandb  # noqa: F401
    except Exception:
        return False
    return True


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def is_enabled(*, enabled: bool | None = None) -> bool:
    """Resolve mirror state.

    Precedence: explicit ``enabled`` arg > ``WANDB_MIRROR_ENABLED`` env >
    ``False``. Always ``False`` when ``wandb`` is not importable.
    """
    if not is_available():
        return False
    if enabled is not None:
        return bool(enabled)
    return _env_truthy(ENABLE_ENV)


def log_run(
    *,
    run_name: str,
    params: Mapping[str, Any],
    metrics: Mapping[str, float],
    artifacts: Sequence[Path] = (),
    tags: Mapping[str, str] | None = None,
    project: str | None = None,
    enabled: bool | None = None,
) -> str | None:
    """Mirror a run to W&B. Returns the run id, or ``None`` if skipped/failed.

    The function is wrapped in a broad ``try`` because W&B errors (auth, bad
    project name, network outage) must never break a training run.

    Tags are forwarded as a list (W&B's API), with ``key=value`` joins for
    parity with the MLflow tag schema.
    """
    if not is_enabled(enabled=enabled):
        _LOG.info("wandb mirror disabled; skipping run logging")
        return None

    try:
        import wandb  # local import so missing dep is non-fatal

        resolved_project = (
            project
            or os.environ.get(PROJECT_ENV, "").strip()
            or DEFAULT_PROJECT
        )
        tag_list = (
            [f"{k}={v}" for k, v in dict(tags).items()] if tags else []
        )

        run = wandb.init(
            project=resolved_project,
            name=run_name,
            config=dict(params),
            tags=tag_list,
            reinit=True,
        )
        try:
            wandb.log({name: float(value) for name, value in metrics.items()})
            for artifact in artifacts:
                if Path(artifact).exists():
                    wandb.save(str(artifact))
            run_id = getattr(run, "id", None)
        finally:
            wandb.finish()
        return run_id
    except Exception as exc:
        _LOG.warning("wandb mirror failed: %s", exc)
        return None
