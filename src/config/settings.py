"""Typed configuration loaded from ``params.yaml`` with environment overrides.

Public surface
--------------
- :class:`Settings`   — root, frozen, strict.
- :func:`load_settings` — cached loader; pass an explicit path for tests.
- :func:`reload_settings` — clear the cache (test helper).

Design notes
------------
- ``params.yaml`` is the canonical source of truth. Env vars override at runtime
  using the prefix ``MLOPS_`` and ``__`` as the nested-key delimiter, e.g.
  ``MLOPS_DRIFT__PSI_THRESHOLD=0.3``.
- Every model is ``frozen=True`` so config cannot be mutated mid-run.
- ``extra="forbid"`` on every model so typos in ``params.yaml`` fail loudly
  instead of silently being ignored.
- No defaults on numeric thresholds — yaml must supply them. This prevents the
  "invisible default that nobody updates" failure mode.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

DEFAULT_PARAMS_PATH = Path(__file__).resolve().parents[2] / "params.yaml"
_PARAMS_PATH_ENV = "MLOPS_PARAMS_PATH"

# Process-local override set by ``load_settings(path)``; checked by
# ``_YamlSource`` *before* the env var so tests never mutate the environment.
_PATH_OVERRIDE: Path | None = None


def _resolve_params_path() -> Path:
    if _PATH_OVERRIDE is not None:
        return _PATH_OVERRIDE
    return Path(os.environ.get(_PARAMS_PATH_ENV, DEFAULT_PARAMS_PATH))

# Note: strict=False (default) so YAML lists coerce to tuples and YAML ints to floats.
# extra="forbid" still catches typos in params.yaml.
_FROZEN = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------- #
# Sub-models                                                                   #
# --------------------------------------------------------------------------- #


class DataConfig(BaseModel):
    model_config = _FROZEN

    target: str
    protected_slices: tuple[str, ...]
    reference_window_days: int = Field(gt=0)


class DriftConfig(BaseModel):
    model_config = _FROZEN

    psi_threshold: float = Field(gt=0)
    ks_pvalue: float = Field(gt=0, lt=1)
    jsd_threshold: float = Field(gt=0)
    min_features_drifted: int = Field(ge=1)
    target_drift_psi: float = Field(gt=0)


class TrainingConfig(BaseModel):
    model_config = _FROZEN

    seed: int
    model: str
    cv_folds: int = Field(ge=2)
    search_budget_minutes: int = Field(gt=0)


class GatesConfig(BaseModel):
    model_config = _FROZEN

    auc_min: float = Field(ge=0, le=1)
    f1_min: float = Field(ge=0, le=1)
    brier_max: float = Field(ge=0, le=1)
    calibration_ece_max: float = Field(ge=0, le=1)
    per_slice_auc_min: float = Field(ge=0, le=1)


class ChallengerDeltas(BaseModel):
    model_config = _FROZEN

    auc: float = Field(ge=0)
    f1: float = Field(ge=0)


class EvaluationConfig(BaseModel):
    model_config = _FROZEN

    gates: GatesConfig
    challenger_must_beat_champion_by: ChallengerDeltas


class RollbackConfig(BaseModel):
    model_config = _FROZEN

    error_rate_pct: float = Field(ge=0, le=100)
    latency_p99_ms: float = Field(gt=0)


class DeploymentConfig(BaseModel):
    model_config = _FROZEN

    shadow_duration_minutes: int = Field(gt=0)
    canary_traffic_percent: tuple[int, ...]
    canary_step_minutes: int = Field(gt=0)
    rollback_on: RollbackConfig

    @field_validator("canary_traffic_percent")
    @classmethod
    def _validate_canary_steps(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if not v:
            raise ValueError("canary_traffic_percent must not be empty")
        if any(p <= 0 or p > 100 for p in v):
            raise ValueError(f"each step must be in (0, 100], got {v}")
        if list(v) != sorted(v):
            raise ValueError(f"canary_traffic_percent must be monotonically increasing, got {v}")
        if v[-1] != 100:
            raise ValueError(f"final canary step must be 100, got {v[-1]}")
        return v


class AlertingConfig(BaseModel):
    model_config = _FROZEN

    slack_webhook_env: str
    pagerduty_routing_key_env: str


# --------------------------------------------------------------------------- #
# Root settings                                                                #
# --------------------------------------------------------------------------- #


class Settings(BaseSettings):
    """Root configuration object.

    Source precedence (high → low):
      1. constructor kwargs / ``init`` source
      2. environment variables (prefix ``MLOPS_``, nested via ``__``)
      3. ``params.yaml`` (path resolved at construction time)
    """

    model_config = SettingsConfigDict(
        env_prefix="MLOPS_",
        env_nested_delimiter="__",
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    data: DataConfig
    drift: DriftConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    deployment: DeploymentConfig
    alerting: AlertingConfig

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings, env_settings, _YamlSource(settings_cls))


class _YamlSource(PydanticBaseSettingsSource):
    """Pydantic-settings source that reads a YAML file at construction time.

    Sits at the *bottom* of the precedence chain so env vars and explicit
    constructor kwargs always win.
    """

    def __init__(self, settings_cls: type[BaseSettings]) -> None:
        super().__init__(settings_cls)
        self._data: dict[str, Any] | None = None

    def _load(self) -> dict[str, Any]:
        if self._data is None:
            self._data = _read_yaml(_resolve_params_path())
        return self._data

    def get_field_value(  # type: ignore[override]
        self, field: Any, field_name: str
    ) -> tuple[Any, str, bool]:
        value = self._load().get(field_name)
        return value, field_name, False

    def __call__(self) -> dict[str, Any]:
        return self._load()


# --------------------------------------------------------------------------- #
# Loading                                                                      #
# --------------------------------------------------------------------------- #


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"params file not found: {path}. Set MLOPS_PARAMS_PATH or pass an explicit path."
        )
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level, got {type(loaded)}")
    return loaded


@lru_cache(maxsize=4)
def load_settings(path: Path | None = None) -> Settings:
    """Load and validate :class:`Settings`.

    Parameters
    ----------
    path
        Optional explicit path to a ``params.yaml``-style file. When omitted,
        falls back to the env var ``MLOPS_PARAMS_PATH`` and finally to the
        repository-root ``params.yaml``. Passing ``path`` does NOT mutate the
        process environment — the override is process-local and cleared with
        :func:`reload_settings`.

    Returns
    -------
    Settings
        A frozen, validated settings object. Cached per-path.
    """
    global _PATH_OVERRIDE
    if path is not None:
        _PATH_OVERRIDE = Path(path)
    resolved = _resolve_params_path()
    _read_yaml(resolved)  # eager existence check
    return Settings()


def reload_settings() -> None:
    """Drop the :func:`load_settings` cache and the path override. Test helper."""
    global _PATH_OVERRIDE
    _PATH_OVERRIDE = None
    load_settings.cache_clear()
