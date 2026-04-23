"""Integration-test fixtures.

These tests are slower (real model fits, real FS, real FastAPI lifespan).
They are gated behind the ``integration`` marker declared in pyproject.toml.

Run only the integration suite:
    pytest -m integration

Run unit tests excluding integration (default for CI's `unit` job):
    pytest tests/unit
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.schema import TARGET_COLUMN


def pytest_collection_modifyitems(config: pytest.Config,
                                  items: list[pytest.Item]) -> None:
    """Auto-apply the `integration` marker to every test in this directory."""
    for item in items:
        item.add_marker(pytest.mark.integration)


def _row(rng: np.random.Generator, *, shift: float = 0.0) -> dict[str, object]:
    """One Adult-shaped row.

    Target is generated from a logistic of (education_num, hours_per_week,
    capital_gain) plus noise so the trained model has real signal to learn —
    a purely uniform-random target produces AUC ~ 0.5 and flaps every gate.

    ``shift`` warps the categorical and numeric distributions so the same
    factory can produce a "reference" frame and a "drifted" frame.
    """
    age_lo, age_hi = (18, 80) if shift == 0.0 else (45, 80)        # older
    hours_lo, hours_hi = (1, 80) if shift == 0.0 else (40, 80)     # higher hours
    workclass_pool = (
        ["Private", "Self-emp", "Federal-gov"]
        if shift == 0.0
        else ["Self-emp", "Self-emp", "Federal-gov"]                # rare class spike
    )

    age = int(rng.integers(age_lo, age_hi))
    education_num = int(rng.integers(1, 16))
    hours_per_week = int(rng.integers(hours_lo, hours_hi))
    capital_gain = int(rng.integers(0, 5_000))

    # Hand-tuned coefficients land at AUC ~ 0.75 — comfortably above the
    # > 0.55 sanity gate in the e2e test.
    logit = (
        -3.5
        + 0.18 * education_num
        + 0.04 * hours_per_week
        + 0.0004 * capital_gain
        + (1.2 if shift > 0.0 else 0.0)              # label drift under shift
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    target = int(rng.random() < p)

    return {
        "age": age,
        "workclass": rng.choice(workclass_pool),
        "fnlwgt": int(rng.integers(10_000, 500_000)),
        "education": rng.choice(["HS-grad", "Bachelors", "Masters"]),
        "education_num": education_num,
        "marital_status": rng.choice(["Married", "Single"]),
        "occupation": rng.choice(["Sales", "Exec", "Tech-support"]),
        "relationship": rng.choice(["Husband", "Wife", "Not-in-family"]),
        "race": rng.choice(["White", "Black", "Asian"]),
        "sex": rng.choice(["Male", "Female"]),
        "capital_gain": capital_gain,
        "capital_loss": int(rng.integers(0, 2_000)),
        "hours_per_week": hours_per_week,
        "native_country": rng.choice(["United-States", "Mexico", "Canada"]),
        TARGET_COLUMN: target,
    }


def _make_frame(n: int, *, seed: int, shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame([_row(rng, shift=shift) for _ in range(n)])


@pytest.fixture(scope="session")
def reference_df() -> pd.DataFrame:
    return _make_frame(600, seed=0)


@pytest.fixture(scope="session")
def drifted_df() -> pd.DataFrame:
    return _make_frame(600, seed=1, shift=1.0)


@pytest.fixture
def tmp_registry(tmp_path: Path) -> Path:
    """Empty registry root the test owns exclusively."""
    root = tmp_path / "registry"
    root.mkdir()
    return root
