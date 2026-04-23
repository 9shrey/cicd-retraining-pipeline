"""Static validation of the DVC pipeline definition.

DVC isn't required to run these tests — we only parse `dvc.yaml` as YAML and
assert structural invariants. This catches typos in stage wiring before they
reach a CI runner that would actually invoke `dvc repro`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DVC_YAML = REPO_ROOT / "dvc.yaml"
PARAMS_YAML = REPO_ROOT / "params.yaml"

EXPECTED_STAGES = {"ingest", "split", "train", "evaluate", "drift"}


@pytest.fixture(scope="module")
def dvc() -> dict:
    return yaml.safe_load(DVC_YAML.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def params() -> dict:
    return yaml.safe_load(PARAMS_YAML.read_text(encoding="utf-8"))


def test_dvc_yaml_parses_and_contains_expected_stages(dvc: dict) -> None:
    assert "stages" in dvc
    assert set(dvc["stages"]) == EXPECTED_STAGES


@pytest.mark.parametrize("stage", sorted(EXPECTED_STAGES))
def test_every_stage_has_cmd_and_deps(dvc: dict, stage: str) -> None:
    s = dvc["stages"][stage]
    assert isinstance(s.get("cmd"), str) and s["cmd"].strip()
    assert isinstance(s.get("deps"), list) and s["deps"], f"{stage} missing deps"


def test_linear_dag_outputs_feed_next_stage_inputs(dvc: dict) -> None:
    """ingest.outs ⊂ split.deps ⊂ ... so `dvc repro evaluate` triggers all."""
    stages = dvc["stages"]
    ingest_outs = set(stages["ingest"]["outs"])
    split_deps = set(stages["split"]["deps"])
    train_deps = set(stages["train"]["deps"])
    eval_deps = set(stages["evaluate"]["deps"])
    split_outs = set(stages["split"]["outs"])

    assert "data/reference/reference.parquet" in ingest_outs
    assert "data/reference/reference.parquet" in split_deps
    assert {"data/processed/train.parquet", "data/processed/val.parquet"} <= split_outs
    assert {"data/processed/train.parquet", "data/processed/val.parquet"} <= train_deps
    assert "artifacts/model/model.joblib" in eval_deps
    assert "data/processed/holdout.parquet" in eval_deps


def test_train_produces_model_and_metrics(dvc: dict) -> None:
    train = dvc["stages"]["train"]
    assert "artifacts/model/model.joblib" in train["outs"]
    metrics_paths = [next(iter(m)) if isinstance(m, dict) else m for m in train["metrics"]]
    assert "artifacts/model/metrics.json" in metrics_paths


def test_evaluate_produces_eval_report(dvc: dict) -> None:
    ev = dvc["stages"]["evaluate"]
    metrics_paths = [next(iter(m)) if isinstance(m, dict) else m for m in ev["metrics"]]
    assert "artifacts/eval/eval_report.json" in metrics_paths


def test_params_keys_resolve_against_params_yaml(dvc: dict, params: dict) -> None:
    """Every `params:` entry in dvc.yaml must point at a real key in params.yaml."""
    def has_key(root: dict, dotted: str) -> bool:
        node = root
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return False
            node = node[part]
        return True

    for stage_name, stage in dvc["stages"].items():
        for entry in stage.get("params", []):
            assert has_key(params, entry), (
                f"stage {stage_name!r} references unknown params key {entry!r}"
            )


def test_drift_stage_is_independent(dvc: dict) -> None:
    """Drift must not depend on any non-drift stage's outputs."""
    drift_deps = set(dvc["stages"]["drift"]["deps"])
    pipeline_outputs: set[str] = set()
    for name in ("ingest", "split", "train", "evaluate"):
        if name == "ingest":
            # Reference parquet is shared and intentional; allow it.
            pipeline_outputs.update(
                o for o in dvc["stages"][name].get("outs", [])
                if o != "data/reference/reference.parquet"
            )
        else:
            pipeline_outputs.update(dvc["stages"][name].get("outs", []))
    assert drift_deps.isdisjoint(pipeline_outputs)
