"""In-process model holder shared by the API and tests.

A single :class:`ModelStore` is attached to ``app.state`` at startup. Tests can
inject a fitted pipeline directly via :meth:`ModelStore.set` without spinning
up a registry on disk.

The loader is registry-aware: when ``model_root`` points at a populated
:mod:`src.promotion.registry`, the current ``champion`` version is loaded.
When it doesn't, the store stays empty and ``/readyz`` returns 503 — fail
loudly rather than serving a phantom model.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import joblib

from src.promotion.registry import Registry

_LOG = logging.getLogger(__name__)


class ModelStore:
    """Thread-safe holder for the currently-served pipeline + version."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pipeline: Any | None = None
        self._version: int | None = None

    # ----- accessors ----------------------------------------------------- #

    @property
    def pipeline(self) -> Any | None:
        with self._lock:
            return self._pipeline

    @property
    def version(self) -> int | None:
        with self._lock:
            return self._version

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._pipeline is not None

    # ----- mutators ------------------------------------------------------ #

    def set(self, pipeline: Any, *, version: int | None = None) -> None:
        with self._lock:
            self._pipeline = pipeline
            self._version = version

    def clear(self) -> None:
        with self._lock:
            self._pipeline = None
            self._version = None

    # ----- loading ------------------------------------------------------- #

    def load_from_registry(self, root: Path, name: str) -> bool:
        """Load the current champion. Returns True iff a model was loaded."""
        try:
            registry = Registry(root, name)
            champion = registry.champion
        except Exception as exc:
            _LOG.warning("registry lookup failed at %s: %s", root, exc)
            return False

        if champion is None or not champion.path.exists():
            _LOG.warning("no champion available under %s/%s", root, name)
            return False

        try:
            pipeline = joblib.load(champion.path)
        except Exception as exc:
            _LOG.error("failed to load champion v%d: %s", champion.version, exc)
            return False

        self.set(pipeline, version=champion.version)
        _LOG.info("loaded model %s v%d", name, champion.version)
        return True

