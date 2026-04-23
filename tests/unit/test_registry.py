"""Unit tests for :mod:`src.promotion.registry`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.promotion.registry import (
    AUDIT_LOG_FILENAME,
    REGISTRY_FILENAME,
    ModelVersion,
    Registry,
    RegistryError,
)


@pytest.fixture
def artifact(tmp_path: Path) -> Path:
    p = tmp_path / "model.joblib"
    p.write_bytes(b"fake-model-bytes")
    return p


@pytest.fixture
def registry(tmp_path: Path) -> Registry:
    return Registry(tmp_path / "registry", "income_model")


# --------------------------------------------------------------------------- #
# Construction                                                                 #
# --------------------------------------------------------------------------- #


def test_invalid_model_name_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Registry(tmp_path, "")
    with pytest.raises(ValueError):
        Registry(tmp_path, "bad/name")


def test_empty_registry_lists_no_versions(registry: Registry) -> None:
    assert registry.list_versions() == []
    assert registry.champion is None
    assert registry.challenger is None


# --------------------------------------------------------------------------- #
# Register                                                                     #
# --------------------------------------------------------------------------- #


def test_register_creates_version_one(registry: Registry, artifact: Path) -> None:
    v = registry.register(artifact, stage="challenger", metrics={"auc": 0.9})
    assert v.version == 1
    assert v.stage == "challenger"
    assert v.path.exists()
    assert v.path.read_bytes() == b"fake-model-bytes"
    assert v.metrics == {"auc": 0.9}


def test_register_increments_version(registry: Registry, artifact: Path) -> None:
    registry.register(artifact, stage="champion")
    v2 = registry.register(artifact, stage="archived")
    assert v2.version == 2


def test_register_rejects_missing_artifact(registry: Registry, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        registry.register(tmp_path / "nope.joblib", stage="challenger")


def test_register_invalid_stage(registry: Registry, artifact: Path) -> None:
    with pytest.raises(ValueError):
        registry.register(artifact, stage="staging")  # type: ignore[arg-type]


def test_register_duplicate_champion_rejected(
    registry: Registry, artifact: Path
) -> None:
    registry.register(artifact, stage="champion")
    with pytest.raises(RegistryError, match="already has a champion"):
        registry.register(artifact, stage="champion")


def test_register_duplicate_challenger_rejected(
    registry: Registry, artifact: Path
) -> None:
    registry.register(artifact, stage="challenger")
    with pytest.raises(RegistryError, match="already has a challenger"):
        registry.register(artifact, stage="challenger")


def test_register_multiple_archived_allowed(
    registry: Registry, artifact: Path
) -> None:
    registry.register(artifact, stage="archived")
    registry.register(artifact, stage="archived")
    assert len([v for v in registry.list_versions() if v.stage == "archived"]) == 2


# --------------------------------------------------------------------------- #
# Transition                                                                   #
# --------------------------------------------------------------------------- #


def test_promote_challenger_archives_old_champion(
    registry: Registry, artifact: Path
) -> None:
    old = registry.register(artifact, stage="champion")
    new = registry.register(artifact, stage="challenger")
    promoted = registry.transition(new.version, to="champion")

    assert promoted.stage == "champion"
    archived_versions = [v for v in registry.list_versions() if v.stage == "archived"]
    assert [v.version for v in archived_versions] == [old.version]
    assert registry.champion is not None and registry.champion.version == new.version
    assert registry.challenger is None


def test_transition_unknown_version_raises(registry: Registry) -> None:
    with pytest.raises(RegistryError, match="unknown version"):
        registry.transition(99, to="champion")


def test_transition_to_same_stage_is_noop(registry: Registry, artifact: Path) -> None:
    v = registry.register(artifact, stage="champion")
    again = registry.transition(v.version, to="champion")
    assert again.version == v.version
    assert again.stage == "champion"
    assert len(registry.list_versions()) == 1


def test_archive_helper(registry: Registry, artifact: Path) -> None:
    v = registry.register(artifact, stage="champion")
    archived = registry.archive(v.version)
    assert archived.stage == "archived"
    assert registry.champion is None


# --------------------------------------------------------------------------- #
# Persistence + audit log                                                      #
# --------------------------------------------------------------------------- #


def test_manifest_round_trips(registry: Registry, artifact: Path) -> None:
    registry.register(artifact, stage="champion", metrics={"auc": 0.84})
    raw = json.loads((registry.dir / REGISTRY_FILENAME).read_text(encoding="utf-8"))
    assert raw["name"] == "income_model"
    assert raw["versions"][0]["stage"] == "champion"


def test_audit_log_records_each_action(registry: Registry, artifact: Path) -> None:
    v = registry.register(artifact, stage="challenger")
    registry.transition(v.version, to="champion")
    lines = (registry.dir / AUDIT_LOG_FILENAME).read_text(encoding="utf-8").splitlines()
    actions = [json.loads(line)["action"] for line in lines]
    assert actions == ["register", "transition"]


def test_two_registry_instances_share_state(tmp_path: Path, artifact: Path) -> None:
    a = Registry(tmp_path / "r", "m")
    a.register(artifact, stage="champion")
    b = Registry(tmp_path / "r", "m")
    assert b.champion is not None and b.champion.version == 1


def test_modelversion_is_frozen() -> None:
    v = ModelVersion(version=1, stage="champion", path=Path("x"), created_at=0.0)
    with pytest.raises(AttributeError):
        v.version = 2  # type: ignore[misc]
