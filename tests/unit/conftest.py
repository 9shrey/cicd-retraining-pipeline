"""Shared fixtures for src.data unit tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.schema import TARGET_COLUMN


def _row(rng: np.random.Generator, target: int) -> dict[str, object]:
    return {
        "age": int(rng.integers(18, 80)),
        "workclass": rng.choice(["Private", "Self-emp", "Federal-gov"]),
        "fnlwgt": int(rng.integers(10_000, 500_000)),
        "education": rng.choice(["HS-grad", "Bachelors", "Masters"]),
        "education_num": int(rng.integers(1, 16)),
        "marital_status": rng.choice(["Married", "Single"]),
        "occupation": rng.choice(["Sales", "Exec", "Tech-support"]),
        "relationship": rng.choice(["Husband", "Wife", "Not-in-family"]),
        "race": rng.choice(["White", "Black", "Asian"]),
        "sex": rng.choice(["Male", "Female"]),
        "capital_gain": int(rng.integers(0, 5_000)),
        "capital_loss": int(rng.integers(0, 2_000)),
        "hours_per_week": int(rng.integers(1, 80)),
        "native_country": rng.choice(["United-States", "Mexico", "Canada"]),
        TARGET_COLUMN: target,
    }


@pytest.fixture
def adult_like_df() -> pd.DataFrame:
    """Synthetic Adult-shaped frame with ~25% positive class."""
    rng = np.random.default_rng(0)
    rows = [_row(rng, target=1 if i % 4 == 0 else 0) for i in range(200)]
    return pd.DataFrame(rows)
