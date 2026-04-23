"""Latency benchmarks for /predict.

Asserts that the *server-side* mean latency of a 32-record /predict batch
stays below a generous threshold (50 ms) on the slowest CI hardware we
care about. Adjust the thresholds based on the runner SKU, not by relaxing
the test indiscriminately.

Run:
    pytest -m perf --benchmark-only

The `pytest-benchmark` fixture handles warmup, statistics, and outlier
trimming. We only assert on the **mean** rather than the max so a single
GC pause doesn't flap the test.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from src.data.schema import ADULT_CATEGORICAL, ADULT_NUMERIC, TARGET_COLUMN
from src.promotion.registry import Registry
from src.serving.app import create_app

# The 50 ms ceiling is intentional: a logistic-regression fit on ~200 rows
# inferring a 32-row batch should be well under this on any modern x86. If
# this trips, something has regressed (preprocessor blow-up, lock
# contention in ModelStore, etc.) — investigate before raising.
P95_BUDGET_MS = 50.0


def _toy_pipeline_and_frame() -> tuple[Pipeline, pd.DataFrame]:
    """Cheap, deterministic pipeline + frame so the benchmark isolates the
    server hot path, not XGBoost training."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "age": rng.integers(18, 80, size=n),
        "workclass": rng.choice(["Private", "Self-emp"], size=n),
        "fnlwgt": rng.integers(10_000, 500_000, size=n),
        "education": rng.choice(["HS-grad", "Bachelors"], size=n),
        "education_num": rng.integers(1, 16, size=n),
        "marital_status": rng.choice(["Married", "Single"], size=n),
        "occupation": rng.choice(["Sales", "Exec"], size=n),
        "relationship": rng.choice(["Husband", "Wife"], size=n),
        "race": rng.choice(["White", "Black"], size=n),
        "sex": rng.choice(["Male", "Female"], size=n),
        "capital_gain": rng.integers(0, 5_000, size=n),
        "capital_loss": rng.integers(0, 2_000, size=n),
        "hours_per_week": rng.integers(1, 80, size=n),
        "native_country": rng.choice(["United-States", "Mexico"], size=n),
        TARGET_COLUMN: rng.integers(0, 2, size=n),
    })

    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(ADULT_NUMERIC)),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             list(ADULT_CATEGORICAL)),
        ],
        remainder="drop",
    )
    pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=200))])
    pipe.fit(df.drop(columns=[TARGET_COLUMN]), df[TARGET_COLUMN])
    return pipe, df


@pytest.fixture(scope="module")
def serving_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    pipe, _ = _toy_pipeline_and_frame()

    root = tmp_path_factory.mktemp("perf-registry")
    artifact = root / "model.joblib"
    joblib.dump(pipe, artifact)

    Registry(root, "m").register(artifact, stage="champion")

    app = create_app(registry_dir=root, model_name="m")
    client = TestClient(app)
    client.__enter__()  # drive lifespan once for the module
    try:
        yield client
    finally:
        client.__exit__(None, None, None)


def _payload(n: int = 32) -> dict[str, list[dict[str, object]]]:
    """A 32-record /predict body."""
    one = {
        "age": 40, "workclass": "Private", "fnlwgt": 200_000,
        "education": "Bachelors", "education_num": 13,
        "marital_status": "Married", "occupation": "Exec",
        "relationship": "Husband", "race": "White", "sex": "Male",
        "capital_gain": 0, "capital_loss": 0, "hours_per_week": 40,
        "native_country": "United-States",
    }
    return {"records": [one for _ in range(n)]}


def test_predict_batch32_latency(benchmark: object,           # pytest-benchmark
                                 serving_client: TestClient) -> None:
    body = _payload(32)

    def _call() -> int:
        r = serving_client.post("/predict", json=body)
        return r.status_code

    # `benchmark` runs warmup + multiple rounds and returns the last value.
    status = benchmark(_call)                                  # type: ignore[operator]
    assert status == 200

    stats = getattr(benchmark, "stats", None)                  # type: ignore[attr-defined]
    if stats is None:
        # --benchmark-disable was passed; skip the latency budget check.
        return
    mean_ms = stats["mean"] * 1000.0                           # type: ignore[index]
    assert mean_ms < P95_BUDGET_MS, (
        f"/predict mean latency {mean_ms:.1f} ms > budget {P95_BUDGET_MS} ms"
    )
