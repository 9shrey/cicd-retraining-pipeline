"""Local-FS model registry with append-only audit log.

The registry is the source of truth for which model is currently serving
("champion") and which one is being evaluated ("challenger"). It is
deliberately filesystem-backed so CI runs and local dev work without an
external MLflow server; the contract is shaped to match MLflow Model Registry
stages so we can swap implementations later.

Layout
------
::

    models/<name>/
        registry.json        # manifest (atomic via tmp+rename)
        promotions.log       # append-only JSONL audit trail
        v1/model.joblib      # version directories — never mutated
        v2/model.joblib
        ...

Stages
------
- ``champion``  — currently serving in production. At most one per model.
- ``challenger`` — under evaluation / shadow. At most one per model.
- ``archived``  — retained for rollback or audit.

All transitions go through :class:`Registry` so the manifest, audit log and
pointer files stay consistent.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal

Stage = Literal["champion", "challenger", "archived"]
_VALID_STAGES: tuple[Stage, ...] = ("champion", "challenger", "archived")

REGISTRY_FILENAME = "registry.json"
AUDIT_LOG_FILENAME = "promotions.log"
MODEL_FILENAME = "model.joblib"


# --------------------------------------------------------------------------- #
# Errors                                                                       #
# --------------------------------------------------------------------------- #


class RegistryError(RuntimeError):
    """Raised on invalid registry operations (unknown version, bad stage, ...)."""


# --------------------------------------------------------------------------- #
# Data classes                                                                 #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class ModelVersion:
    """Immutable record of a registered model version."""

    version: int
    stage: Stage
    path: Path
    created_at: float
    metrics: dict[str, float] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "stage": self.stage,
            "path": str(self.path),
            "created_at": self.created_at,
            "metrics": dict(self.metrics),
            "tags": dict(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "ModelVersion":
        return cls(
            version=int(data["version"]),  # type: ignore[arg-type]
            stage=data["stage"],  # type: ignore[arg-type]
            path=Path(str(data["path"])),
            created_at=float(data["created_at"]),  # type: ignore[arg-type]
            metrics=dict(data.get("metrics", {})),  # type: ignore[arg-type]
            tags=dict(data.get("tags", {})),  # type: ignore[arg-type]
        )


# --------------------------------------------------------------------------- #
# Registry                                                                     #
# --------------------------------------------------------------------------- #


class Registry:
    """Filesystem-backed model registry for a single model name."""

    def __init__(self, root: Path, name: str) -> None:
        if not name or "/" in name or "\\" in name:
            raise ValueError(f"invalid model name: {name!r}")
        self._name = name
        self._dir = Path(root) / name
        self._manifest_path = self._dir / REGISTRY_FILENAME
        self._audit_path = self._dir / AUDIT_LOG_FILENAME

    # ----- properties ---------------------------------------------------- #

    @property
    def name(self) -> str:
        return self._name

    @property
    def dir(self) -> Path:
        return self._dir

    # ----- manifest I/O -------------------------------------------------- #

    def _load(self) -> list[ModelVersion]:
        if not self._manifest_path.exists():
            return []
        raw = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        return [ModelVersion.from_dict(item) for item in raw["versions"]]

    def _save(self, versions: Iterable[ModelVersion]) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self._name,
            "versions": [v.to_dict() for v in versions],
        }
        tmp = self._manifest_path.with_suffix(self._manifest_path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
        )
        os.replace(tmp, self._manifest_path)

    def _audit(self, action: str, **fields: object) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        record = {"ts": time.time(), "action": action, **fields}
        with self._audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")

    # ----- queries ------------------------------------------------------- #

    def list_versions(self) -> list[ModelVersion]:
        return self._load()

    def get_version(self, version: int) -> ModelVersion:
        for v in self._load():
            if v.version == version:
                return v
        raise RegistryError(f"unknown version {version} for model {self._name!r}")

    def get_by_stage(self, stage: Stage) -> ModelVersion | None:
        if stage not in _VALID_STAGES:
            raise ValueError(f"invalid stage: {stage!r}")
        for v in self._load():
            if v.stage == stage:
                return v
        return None

    @property
    def champion(self) -> ModelVersion | None:
        return self.get_by_stage("champion")

    @property
    def challenger(self) -> ModelVersion | None:
        return self.get_by_stage("challenger")

    # ----- mutations ----------------------------------------------------- #

    def register(
        self,
        artifact: Path,
        *,
        stage: Stage = "challenger",
        metrics: dict[str, float] | None = None,
        tags: dict[str, str] | None = None,
    ) -> ModelVersion:
        """Register ``artifact`` as a new version. Copies into the registry dir."""
        if stage not in _VALID_STAGES:
            raise ValueError(f"invalid stage: {stage!r}")
        if not artifact.exists():
            raise FileNotFoundError(f"artifact not found: {artifact}")

        versions = self._load()

        # Enforce single-occupant invariant for champion/challenger.
        if stage in ("champion", "challenger"):
            if any(v.stage == stage for v in versions):
                raise RegistryError(
                    f"model {self._name!r} already has a {stage}; "
                    "promote or archive it first"
                )

        next_version = (max((v.version for v in versions), default=0)) + 1
        version_dir = self._dir / f"v{next_version}"
        version_dir.mkdir(parents=True, exist_ok=True)
        dest = version_dir / MODEL_FILENAME
        shutil.copy2(artifact, dest)

        record = ModelVersion(
            version=next_version,
            stage=stage,
            path=dest,
            created_at=time.time(),
            metrics=dict(metrics or {}),
            tags=dict(tags or {}),
        )
        versions.append(record)
        self._save(versions)
        self._audit("register", version=next_version, stage=stage)
        return record

    def transition(self, version: int, *, to: Stage) -> ModelVersion:
        """Move ``version`` to stage ``to``, archiving any prior occupant."""
        if to not in _VALID_STAGES:
            raise ValueError(f"invalid stage: {to!r}")
        versions = self._load()

        target = next((v for v in versions if v.version == version), None)
        if target is None:
            raise RegistryError(
                f"unknown version {version} for model {self._name!r}"
            )
        if target.stage == to:
            return target

        new_versions: list[ModelVersion] = []
        for v in versions:
            if v.version == version:
                new_versions.append(_replace(v, stage=to))
            elif to in ("champion", "challenger") and v.stage == to:
                # Existing occupant of the target stage gets archived.
                new_versions.append(_replace(v, stage="archived"))
            else:
                new_versions.append(v)

        self._save(new_versions)
        self._audit(
            "transition",
            version=version,
            from_stage=target.stage,
            to_stage=to,
        )
        return next(v for v in new_versions if v.version == version)

    def archive(self, version: int) -> ModelVersion:
        """Convenience: move ``version`` to ``archived``."""
        return self.transition(version, to="archived")


# --------------------------------------------------------------------------- #
# Internal                                                                     #
# --------------------------------------------------------------------------- #


def _replace(v: ModelVersion, *, stage: Stage) -> ModelVersion:
    """Return a copy of ``v`` with a new stage (``ModelVersion`` is frozen)."""
    return ModelVersion(
        version=v.version,
        stage=stage,
        path=v.path,
        created_at=v.created_at,
        metrics=dict(v.metrics),
        tags=dict(v.tags),
    )

