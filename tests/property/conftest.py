"""Hypothesis-based property tests.

Auto-marked with `property` so they only run when explicitly requested:
    pytest -m property
"""

from __future__ import annotations

import pytest


def pytest_collection_modifyitems(config: pytest.Config,
                                  items: list[pytest.Item]) -> None:
    for item in items:
        item.add_marker(pytest.mark.property)
