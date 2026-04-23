"""End-to-end registry lifecycle: register → promote → rollback.

Mirrors what evaluate-and-promote.yml + a manual rollback command do in
production. Uses real disk so the manifest, audit log, and atomic-rename
behaviour are all under test.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.promotion.registry import Registry


def _dummy_artifact(p: Path) -> Path:
    """A non-empty file we can `register` without actually loading."""
    p.write_bytes(b"PIPELINE_PLACEHOLDER")
    return p


def test_register_promote_archive_lifecycle(tmp_registry: Path,
                                            tmp_path: Path) -> None:
    reg = Registry(tmp_registry, "income_model")

    # v1 lands as champion.
    a1 = _dummy_artifact(tmp_path / "m1.joblib")
    v1 = reg.register(a1, stage="champion", metrics={"auc": 0.80})
    assert v1.version == 1
    assert reg.champion is not None and reg.champion.version == 1
    assert reg.challenger is None

    # v2 trained later -> registered as challenger.
    a2 = _dummy_artifact(tmp_path / "m2.joblib")
    v2 = reg.register(a2, stage="challenger", metrics={"auc": 0.83})
    assert v2.version == 2

    # Promote: challenger -> champion. Old champion auto-archived.
    reg.transition(v2.version, to="champion")
    assert reg.champion is not None and reg.champion.version == 2
    archived = [v for v in reg.list_versions() if v.stage == "archived"]
    assert {v.version for v in archived} == {1}

    # Rollback path: archived v1 promoted back to champion.
    reg.transition(1, to="champion")
    assert reg.champion is not None and reg.champion.version == 1

    # Audit log captured every mutation, in order, append-only.
    log_path = tmp_registry / "income_model" / "promotions.log"
    actions = [json.loads(line)["action"] for line in log_path.read_text().splitlines()]
    assert actions == ["register", "register", "transition", "transition"]


def test_artifacts_are_copied_not_moved(tmp_registry: Path,
                                        tmp_path: Path) -> None:
    """The source artifact must remain on disk after register().

    A previous draft used os.replace and that broke `dvc add` workflows where
    the artifact source is read-only.
    """
    src = _dummy_artifact(tmp_path / "src.joblib")
    Registry(tmp_registry, "m").register(src, stage="champion")
    assert src.exists(), "source artifact should not be moved away"
