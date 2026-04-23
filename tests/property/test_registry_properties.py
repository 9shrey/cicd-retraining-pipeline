"""Property tests for the model registry under random operation sequences."""

from __future__ import annotations

import uuid
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.promotion.registry import Registry, RegistryError

_PROFILE = settings(
    max_examples=30,
    deadline=2_000,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


def _fresh_registry(tmp_path, name="m"):
    sub = tmp_path / f"reg-{uuid.uuid4().hex}"
    sub.mkdir()
    return Registry(sub, name), sub


def _artifact(parent, body=b"x"):
    p = parent / f"art-{uuid.uuid4().hex}.bin"
    p.write_bytes(body)
    return p


@_PROFILE
@given(n_register=st.integers(min_value=1, max_value=6))
def test_versions_are_monotonic_starting_at_one(tmp_path, n_register):
    reg, root = _fresh_registry(tmp_path)
    versions = []
    for i in range(n_register):
        if i == 0:
            stage = "champion"
        elif i == 1:
            stage = "challenger"
        else:
            stage = "archived"
        v = reg.register(_artifact(root), stage=stage)
        versions.append(v.version)
    assert versions == list(range(1, n_register + 1))


@_PROFILE
@given(st.data())
def test_at_most_one_champion_and_one_challenger(tmp_path, data):
    reg, root = _fresh_registry(tmp_path)
    reg.register(_artifact(root), stage="champion")
    reg.register(_artifact(root), stage="challenger")
    n_steps = data.draw(st.integers(min_value=0, max_value=4))
    for _ in range(n_steps):
        tv = data.draw(st.sampled_from([1, 2]))
        ts = data.draw(st.sampled_from(["champion", "challenger", "archived"]))
        try:
            reg.transition(tv, to=ts)
        except RegistryError:
            continue
        versions = reg.list_versions()
        champions = [v for v in versions if v.stage == "champion"]
        challengers = [v for v in versions if v.stage == "challenger"]
        assert len(champions) <= 1
        assert len(challengers) <= 1


@_PROFILE
@given(stage=st.sampled_from(["champion", "challenger", "archived"]))
def test_audit_log_is_append_only(tmp_path, stage):
    reg, root = _fresh_registry(tmp_path)
    reg.register(_artifact(root), stage=stage)
    log = (root / "m" / "promotions.log").read_text()
    assert log.count("\n") == 1
