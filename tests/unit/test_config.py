"""Unit tests for :mod:`src.config.settings`."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pytest
import yaml
from pydantic import ValidationError

from src.config import Settings, load_settings, reload_settings
from src.config.settings import DEFAULT_PARAMS_PATH


VALID_YAML = dedent(
    """
    data:
      target: "income_gt_50k"
      protected_slices: ["sex", "race"]
      reference_window_days: 30
    drift:
      psi_threshold: 0.2
      ks_pvalue: 0.01
      jsd_threshold: 0.1
      min_features_drifted: 3
      target_drift_psi: 0.1
    training:
      seed: 42
      model: "xgboost"
      cv_folds: 5
      search_budget_minutes: 15
    evaluation:
      gates:
        auc_min: 0.82
        f1_min: 0.70
        brier_max: 0.18
        calibration_ece_max: 0.05
        per_slice_auc_min: 0.78
      challenger_must_beat_champion_by:
        auc: 0.005
        f1: 0.005
    deployment:
      shadow_duration_minutes: 30
      canary_traffic_percent: [5, 25, 50, 100]
      canary_step_minutes: 15
      rollback_on:
        error_rate_pct: 1.0
        latency_p99_ms: 250
    alerting:
      slack_webhook_env: "SLACK_WEBHOOK_URL"
      pagerduty_routing_key_env: "PAGERDUTY_ROUTING_KEY"
    """
)


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    reload_settings()
    yield
    reload_settings()


@pytest.fixture
def yaml_path(tmp_path: Path) -> Path:
    p = tmp_path / "params.yaml"
    p.write_text(VALID_YAML, encoding="utf-8")
    return p


# ---------- repository params.yaml ----------


def test_repo_params_yaml_loads() -> None:
    """The committed params.yaml must always satisfy the schema."""
    s = load_settings(DEFAULT_PARAMS_PATH)
    assert s.data.target == "income_gt_50k"
    assert s.drift.psi_threshold == 0.2
    assert s.deployment.canary_traffic_percent[-1] == 100


# ---------- happy path ----------


def test_loads_valid_yaml(yaml_path: Path) -> None:
    s = load_settings(yaml_path)
    assert isinstance(s, Settings)
    assert s.data.protected_slices == ("sex", "race")
    assert s.evaluation.gates.auc_min == 0.82
    assert s.deployment.rollback_on.latency_p99_ms == 250


def test_settings_are_frozen(yaml_path: Path) -> None:
    s = load_settings(yaml_path)
    with pytest.raises(ValidationError):
        s.drift.psi_threshold = 0.5  # type: ignore[misc]


def test_load_is_cached(yaml_path: Path) -> None:
    a = load_settings(yaml_path)
    b = load_settings(yaml_path)
    assert a is b


def test_reload_clears_cache(yaml_path: Path) -> None:
    a = load_settings(yaml_path)
    reload_settings()
    b = load_settings(yaml_path)
    assert a is not b


# ---------- env overrides ----------


def test_env_overrides_nested_value(yaml_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLOPS_DRIFT__PSI_THRESHOLD", "0.42")
    reload_settings()
    s = load_settings(yaml_path)
    assert s.drift.psi_threshold == 0.42


def test_mlops_params_path_env_var(
    yaml_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLOPS_PARAMS_PATH", str(yaml_path))
    reload_settings()
    s = load_settings()
    assert s.data.target == "income_gt_50k"


# ---------- validation failures ----------


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="params file not found"):
        load_settings(tmp_path / "nope.yaml")


def test_non_mapping_yaml_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML mapping"):
        load_settings(bad)


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load(VALID_YAML)
    raw["drift"]["mystery_threshold"] = 0.5
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError, match="mystery_threshold"):
        load_settings(bad)


def test_canary_must_end_at_100(tmp_path: Path) -> None:
    raw = yaml.safe_load(VALID_YAML)
    raw["deployment"]["canary_traffic_percent"] = [5, 25, 50]
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError, match="final canary step must be 100"):
        load_settings(bad)


def test_canary_must_be_monotonic(tmp_path: Path) -> None:
    raw = yaml.safe_load(VALID_YAML)
    raw["deployment"]["canary_traffic_percent"] = [50, 25, 100]
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError, match="monotonically increasing"):
        load_settings(bad)


def test_psi_threshold_must_be_positive(tmp_path: Path) -> None:
    raw = yaml.safe_load(VALID_YAML)
    raw["drift"]["psi_threshold"] = 0.0
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_settings(bad)


def test_auc_min_bounded_to_unit_interval(tmp_path: Path) -> None:
    raw = yaml.safe_load(VALID_YAML)
    raw["evaluation"]["gates"]["auc_min"] = 1.5
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_settings(bad)
