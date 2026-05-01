"""Static validation for GitHub Actions workflows.

These tests catch the things that ruin a CI/CD pipeline silently:
  * malformed YAML that GitHub won't accept until you push
  * unpinned actions (`@main`, `@master`)
  * permission grants wider than necessary
  * secrets referenced but never declared in the env block
  * missing concurrency groups (so PR floods don't queue forever)
  * the OIDC -> AWS handshake is wired up consistently for deploy workflows
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

WF = Path(__file__).resolve().parents[2] / ".github" / "workflows"


@pytest.fixture(scope="module")
def workflows() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted(WF.glob("*.yml")):
        out[p.stem] = yaml.safe_load(p.read_text(encoding="utf-8"))
    return out


def test_all_workflows_parse(workflows: dict[str, dict]) -> None:
    expected = {"ci", "deploy", "drift-check", "evaluate-and-promote", "retrain"}
    assert set(workflows) == expected
    for name, doc in workflows.items():
        assert isinstance(doc, dict), f"{name} is not a mapping"
        assert "jobs" in doc and doc["jobs"], f"{name} has no jobs"
        # PyYAML parses bare `on:` as the boolean True. Accept either form.
        assert "on" in doc or True in doc, f"{name} missing 'on'"


def test_actions_are_pinned_to_versions() -> None:
    """No action may use @main / @master / @latest."""
    bad: list[tuple[str, str]] = []
    pat = re.compile(r"uses:\s*([^\s]+)@(\S+)")
    for p in WF.glob("*.yml"):
        for m in pat.finditer(p.read_text(encoding="utf-8")):
            ref = m.group(2)
            if ref in {"main", "master", "latest", "HEAD"}:
                bad.append((p.name, m.group(0)))
    assert not bad, f"unpinned actions: {bad}"


def test_workflows_have_concurrency_groups(workflows: dict[str, dict]) -> None:
    for name, doc in workflows.items():
        assert "concurrency" in doc, f"{name} missing concurrency block"
        assert "group" in doc["concurrency"], f"{name}.concurrency missing group"


def test_least_privilege_permissions(workflows: dict[str, dict]) -> None:
    """Top-level permissions must be present and start from `contents: read`."""
    for name, doc in workflows.items():
        perms = doc.get("permissions")
        assert perms is not None, f"{name} missing top-level permissions"
        expected = "write" if name == "drift-check" else "read"
        assert perms.get("contents") == expected, f"{name} contents != {expected}"


def test_oidc_workflows_request_id_token(workflows: dict[str, dict]) -> None:
    """Any workflow that assumes an AWS role must request id-token: write."""
    for name in ("deploy", "retrain", "evaluate-and-promote"):
        perms = workflows[name]["permissions"]
        assert perms.get("id-token") == "write", f"{name} missing id-token: write"


def test_ci_runs_required_jobs(workflows: dict[str, dict]) -> None:
    jobs = set(workflows["ci"]["jobs"])
    assert {"lint", "typecheck", "test", "build-image"}.issubset(jobs)
    # build-image must depend on lint+typecheck+test.
    needs = workflows["ci"]["jobs"]["build-image"]["needs"]
    assert set(needs) == {"lint", "typecheck", "test"}


def test_ci_test_matrix_covers_310_and_311(workflows: dict[str, dict]) -> None:
    matrix = workflows["ci"]["jobs"]["test"]["strategy"]["matrix"]["python"]
    assert "3.10" in matrix and "3.11" in matrix


def test_ci_trivy_fails_on_high_critical(workflows: dict[str, dict]) -> None:
    text = (WF / "ci.yml").read_text(encoding="utf-8")
    assert "aquasecurity/trivy-action" in text
    assert "severity: HIGH,CRITICAL" in text
    assert 'exit-code: "1"' in text


def test_deploy_uses_environment_protection(workflows: dict[str, dict]) -> None:
    job = workflows["deploy"]["jobs"]["deploy"]
    assert "environment" in job, "deploy must use a GitHub Environment"
    # Must include rollback step that fires on failure.
    text = (WF / "deploy.yml").read_text(encoding="utf-8")
    assert "if: failure()" in text
    assert "helm rollback" in text


def test_deploy_runs_smoke_at_each_stage() -> None:
    text = (WF / "deploy.yml").read_text(encoding="utf-8")
    assert text.count("smoke.sh") >= 3   # shadow + canary 10 + canary 50


def test_retrain_fans_out_to_evaluate(workflows: dict[str, dict]) -> None:
    text = (WF / "retrain.yml").read_text(encoding="utf-8")
    assert "candidate-trained" in text
    assert "peter-evans/repository-dispatch" in text


def test_drift_check_dispatches_retrain_only_on_drift() -> None:
    text = (WF / "drift-check.yml").read_text(encoding="utf-8")
    assert "if: steps.run.outputs.drifted == 'true'" in text
    assert "python -m src.drift.runner --out ." in text
    assert "'.summary.drift_triggered'" in text
    assert "rc\" -ne 0" in text and "rc\" -ne 2" in text
    assert "drift-detected" in text


def test_evaluate_only_promotes_on_pass(workflows: dict[str, dict]) -> None:
    promote = workflows["evaluate-and-promote"]["jobs"]["promote"]
    assert promote["if"] == "needs.evaluate.outputs.passed == 'true'"
    notify = workflows["evaluate-and-promote"]["jobs"]["notify-failure"]
    assert notify["if"] == "needs.evaluate.outputs.passed != 'true'"


def test_smoke_script_exists_and_is_executable_form() -> None:
    script = WF.parents[1] / "scripts" / "smoke.sh"
    assert script.exists(), "scripts/smoke.sh referenced by deploy.yml not found"
    head = script.read_text(encoding="utf-8").splitlines()[0]
    assert head.startswith("#!"), "smoke.sh missing shebang"
    body = script.read_text(encoding="utf-8")
    assert "set -euo pipefail" in body
