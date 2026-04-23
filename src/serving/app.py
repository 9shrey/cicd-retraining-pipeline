"""FastAPI application factory.

The app exposes:

- ``POST /predict`` — batch inference.
- ``GET  /healthz`` — liveness.
- ``GET  /readyz``  — readiness (gates traffic until a model is loaded).

A :class:`ModelStore` is attached to ``app.state`` at startup. The default
:func:`create_app` reads ``MLOPS_MODEL_REGISTRY_DIR`` and
``MLOPS_MODEL_NAME`` to bootstrap the champion; tests can pass a pre-loaded
store directly to bypass disk I/O.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI

from src.serving.health import router as health_router
from src.serving.middleware import RequestIDMiddleware
from src.serving.predict import router as predict_router
from src.serving.router import ModelStore

_LOG = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "income_model"


def create_app(
    *,
    model_store: ModelStore | None = None,
    registry_dir: Path | None = None,
    model_name: str | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    Resolution order for the model:
      1. an explicit ``model_store`` (typically pre-loaded in tests).
      2. a registry under ``registry_dir`` / env ``MLOPS_MODEL_REGISTRY_DIR``.
      3. otherwise an empty store — ``/readyz`` will return 503 until something
         calls :meth:`ModelStore.set` or :meth:`load_from_registry`.
    """
    store = model_store if model_store is not None else ModelStore()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not store.is_loaded:
            root = registry_dir or _env_path("MLOPS_MODEL_REGISTRY_DIR")
            name = model_name or os.environ.get("MLOPS_MODEL_NAME", DEFAULT_MODEL_NAME)
            if root is not None:
                store.load_from_registry(root, name)
            else:
                _LOG.info("no registry configured; serving will start unready")
        yield
        store.clear()

    app = FastAPI(title="UCI Adult Income API", lifespan=lifespan)
    app.state.model_store = store

    app.add_middleware(RequestIDMiddleware)
    app.include_router(health_router)
    app.include_router(predict_router)
    return app


def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name)
    return Path(raw) if raw else None


# Module-level instance for ``uvicorn src.serving.app:app``.
app = create_app()

