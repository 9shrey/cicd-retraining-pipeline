"""Unit tests for the FastAPI inference service."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.promotion.registry import Registry
from src.serving import ModelStore, create_app
from src.serving.middleware import REQUEST_ID_HEADER
from src.training.trainer import train

FAST_PARAMS = {"n_estimators": 20, "max_depth": 3}


# --------------------------------------------------------------------------- #
# Fixtures                                                                     #
# --------------------------------------------------------------------------- #


@pytest.fixture
def fitted_pipeline(adult_like_df: pd.DataFrame) -> object:
    df = adult_like_df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    cut = int(len(df) * 0.8)
    model = train(df.iloc[:cut].copy(), df.iloc[cut:].copy(), seed=42, params=FAST_PARAMS)
    return model.pipeline


@pytest.fixture
def loaded_client(fitted_pipeline: object) -> TestClient:
    store = ModelStore()
    store.set(fitted_pipeline, version=1)
    return TestClient(create_app(model_store=store))


@pytest.fixture
def empty_client() -> TestClient:
    return TestClient(create_app(model_store=ModelStore()))


@pytest.fixture
def sample_record(adult_like_df: pd.DataFrame) -> dict:
    record = adult_like_df.iloc[0].to_dict()
    record.pop("income_gt_50k", None)
    return record


# --------------------------------------------------------------------------- #
# Health                                                                       #
# --------------------------------------------------------------------------- #


def test_healthz_always_ok(empty_client: TestClient) -> None:
    r = empty_client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model_loaded"] is False


def test_readyz_503_when_no_model(empty_client: TestClient) -> None:
    r = empty_client.get("/readyz")
    assert r.status_code == 503


def test_readyz_200_when_loaded(loaded_client: TestClient) -> None:
    r = loaded_client.get("/readyz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ready"
    assert body["model_version"] == 1


# --------------------------------------------------------------------------- #
# Predict                                                                      #
# --------------------------------------------------------------------------- #


def test_predict_single_record(loaded_client: TestClient, sample_record: dict) -> None:
    r = loaded_client.post("/predict", json={"records": [sample_record]})
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == 1
    assert len(body["predictions"]) == 1
    p = body["predictions"][0]
    assert 0.0 <= p["proba"] <= 1.0
    assert p["label"] in (0, 1)


def test_predict_batch(loaded_client: TestClient, sample_record: dict) -> None:
    r = loaded_client.post(
        "/predict", json={"records": [sample_record] * 5, "threshold": 0.7}
    )
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 5
    # Same input + same threshold → identical labels.
    assert len({p["label"] for p in preds}) == 1


def test_predict_503_when_no_model(empty_client: TestClient, sample_record: dict) -> None:
    r = empty_client.post("/predict", json={"records": [sample_record]})
    assert r.status_code == 503


def test_predict_rejects_empty_records(loaded_client: TestClient) -> None:
    r = loaded_client.post("/predict", json={"records": []})
    assert r.status_code == 422


def test_predict_rejects_unknown_fields(
    loaded_client: TestClient, sample_record: dict
) -> None:
    bad = {**sample_record, "ssn": "123-45-6789"}
    r = loaded_client.post("/predict", json={"records": [bad]})
    assert r.status_code == 422


def test_predict_rejects_out_of_range(
    loaded_client: TestClient, sample_record: dict
) -> None:
    bad = {**sample_record, "age": 999}
    r = loaded_client.post("/predict", json={"records": [bad]})
    assert r.status_code == 422


def test_predict_rejects_bad_threshold(
    loaded_client: TestClient, sample_record: dict
) -> None:
    r = loaded_client.post(
        "/predict", json={"records": [sample_record], "threshold": 2.0}
    )
    assert r.status_code == 422


def test_threshold_controls_label(
    loaded_client: TestClient, sample_record: dict
) -> None:
    """Threshold=0 forces label=1; threshold=1 forces label=0."""
    low = loaded_client.post(
        "/predict", json={"records": [sample_record], "threshold": 0.0}
    ).json()["predictions"][0]["label"]
    high = loaded_client.post(
        "/predict", json={"records": [sample_record], "threshold": 1.0001}
    )
    # threshold>1.0 fails validation → use 1.0 with strict-equality probability < 1.
    high = loaded_client.post(
        "/predict", json={"records": [sample_record], "threshold": 1.0}
    ).json()["predictions"][0]["label"]
    assert low == 1
    assert high == 0


# --------------------------------------------------------------------------- #
# Middleware                                                                   #
# --------------------------------------------------------------------------- #


def test_request_id_generated_when_absent(loaded_client: TestClient) -> None:
    r = loaded_client.get("/healthz")
    assert REQUEST_ID_HEADER in r.headers
    assert len(r.headers[REQUEST_ID_HEADER]) >= 16


def test_request_id_echoed_when_present(loaded_client: TestClient) -> None:
    rid = "test-request-id-1234"
    r = loaded_client.get("/healthz", headers={REQUEST_ID_HEADER: rid})
    assert r.headers[REQUEST_ID_HEADER] == rid


def test_predict_response_includes_request_id(
    loaded_client: TestClient, sample_record: dict
) -> None:
    rid = "fixed-request-id"
    r = loaded_client.post(
        "/predict",
        json={"records": [sample_record]},
        headers={REQUEST_ID_HEADER: rid},
    )
    assert r.json()["request_id"] == rid


# --------------------------------------------------------------------------- #
# Registry-backed startup                                                      #
# --------------------------------------------------------------------------- #


def test_app_loads_champion_from_registry(
    tmp_path: Path, fitted_pipeline: object
) -> None:
    artifact = tmp_path / "model.joblib"
    joblib.dump(fitted_pipeline, artifact)

    registry = Registry(tmp_path / "registry", "income_model")
    registry.register(artifact, stage="champion", metrics={"auc": 0.8})

    app = create_app(registry_dir=tmp_path / "registry", model_name="income_model")
    with TestClient(app) as client:
        r = client.get("/readyz")
        assert r.status_code == 200
        assert r.json()["model_version"] == 1


def test_app_starts_unready_when_registry_empty(tmp_path: Path) -> None:
    app = create_app(registry_dir=tmp_path / "missing", model_name="income_model")
    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 503
        assert client.get("/healthz").status_code == 200
