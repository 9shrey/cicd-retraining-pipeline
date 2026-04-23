"""Tiny perf suite gated behind the `perf` marker.

Run only the perf suite:
    pytest -m perf

Run nothing else by default — perf in PR loops is noise.
"""

from __future__ import annotations

import pytest


def pytest_collection_modifyitems(config: pytest.Config,
                                  items: list[pytest.Item]) -> None:
    for item in items:
        item.add_marker(pytest.mark.perf)
