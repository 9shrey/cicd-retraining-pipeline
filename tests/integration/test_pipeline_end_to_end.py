"""End-to-end pipeline test: train → register → serve → predict.

Exercises the real boundaries between modules without any mocks:
  1. Train an XGBoost pipeline on a synthetic Adult-shaped frame.
  2. Persist via :func:`src.training.trainer.save_model`.
  3. Register as champion in a fresh on-disk :class:`Registry`.
  4. Boot the FastAPI app pointing at that registry.
  5. Hit /healthz, /readyz, /predict via httpx + ASGITransport.

This is the test that catches "the pieces don't fit together" bugs that
unit tests miss by definition.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from src.data.schema import TARGET_COLUMN
from src.promotion.registry import Registry
from src.serving.app import create_app
from src.training.trainer import save_model, train


def _split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(
        df, test_size=0.25, random_state=0, stratify=df[TARGET_COLUMN]
    )


def _record_from_row(row: pd.Series) -> dict[str, object]:
    """A row -> the JSON shape the /predict endpoint accepts."""
    rec = row.drop(labels=[TARGET_COLUMN]).to_dict()
    # Normalise numpy scalars -> plain Python so json.dumps works.
    return {k: (int(v) if hasattr(v, "item") and not isinstance(v, str) else v)
            for k, v in rec.items()}


@pytest.fixture(scope="module")
def trained_artifact(tmp_path_factory: pytest.TempPathFactory,
                     reference_df: pd.DataFrame) -> Path:
    """Fit once per module — the model itself doesn't change between tests."""
    out_dir = tmp_path_factory.mktemp("trained")
    train_df, val_df = _split(reference_df)
    model = train(train_df, val_df, seed=0)
    # Sanity: the model is at least better than chance on the synthetic data.
    assert model.metrics["auc"] > 0.55, model.metrics
    model_path, _ = save_model(model, out_dir)
    return model_path


def test_full_train_register_serve_predict_round_trip(
    tmp_registry: Path,
    trained_artifact: Path,
    reference_df: pd.DataFrame,
) -> None:
    # ----- register as champion -------------------------------------------
    registry = Registry(tmp_registry, "income_model")
    version = registry.register(
        trained_artifact,
        stage="champion",
        metrics={"auc": 0.8},
        tags={"data_version": "v0"},
    )
    assert version.version == 1
    assert registry.champion is not None
    assert registry.champion.version == 1

    # ----- boot the app pointing at this registry -------------------------
    app = create_app(registry_dir=tmp_registry, model_name="income_model")

    # FastAPI's TestClient drives the full lifespan synchronously — the
    # startup hook loads the champion from disk before the first request.
    with TestClient(app) as client:
        h = client.get("/healthz")
        assert h.status_code == 200

        # /readyz must report 200 with model_version present once loaded.
        r = client.get("/readyz")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body.get("model_version") == 1

        # /predict against three real rows from the same distribution.
        sample_rows = reference_df.sample(3, random_state=42)
        records = [_record_from_row(row) for _, row in sample_rows.iterrows()]
        resp = client.post("/predict", json={"records": records})
        assert resp.status_code == 200, resp.text
        out = resp.json()

        assert "predictions" in out
        assert len(out["predictions"]) == 3
        for p in out["predictions"]:
            # 0/1 label and a calibrated-ish probability.
            assert p["label"] in (0, 1)
            assert 0.0 <= p["proba"] <= 1.0

        # request_id surfaces on every response for log correlation.
        assert "X-Request-ID" in resp.headers


def test_serve_returns_503_when_registry_empty(tmp_registry: Path) -> None:
    """No champion → /readyz must report 503 so the orchestrator routes away."""
    app = create_app(registry_dir=tmp_registry, model_name="income_model")
    with TestClient(app) as client:
        # /healthz still 200 — the process is alive, just unready.
        assert client.get("/healthz").status_code == 200
        r = client.get("/readyz")
        assert r.status_code == 503, r.text
