"""Static-validation tests for the on-call runbook.

The runbook is part of the deliverable per the master spec
("docs/runbook.md covers every alert with diagnosis + remediation"). These
tests pin the contract so the doc cannot silently rot:

* every alert from the routing table has a section + Diagnosis + Remediation
* the rollback procedure is present
* every link target inside the repo actually exists
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNBOOK = REPO_ROOT / "docs" / "runbook.md"

REQUIRED_ALERTS: tuple[str, ...] = (
    "Drift detected",
    "Retraining failure",
    "Evaluation gate failure",
    "Promotion",
    "Rollback",
    "SLA breach",
    "Smoke failure",
)

REQUIRED_TOP_SECTIONS: tuple[str, ...] = (
    "Triage",
    "Alerts",
    "Rollback procedure",
)


@pytest.fixture(scope="module")
def runbook_text() -> str:
    return RUNBOOK.read_text(encoding="utf-8")


def test_runbook_exists_and_is_substantial() -> None:
    assert RUNBOOK.exists(), f"missing {RUNBOOK}"
    # The TODO stub was 4 lines — anything under 80 lines is too thin.
    assert len(RUNBOOK.read_text(encoding="utf-8").splitlines()) >= 80


def test_runbook_has_no_todo_markers(runbook_text: str) -> None:
    # Catches the "TODO: one section per alert" placeholder regression.
    assert not re.search(r"\bTODO\b", runbook_text), \
        "runbook still contains TODO markers"


@pytest.mark.parametrize("section", REQUIRED_TOP_SECTIONS)
def test_top_section_present(runbook_text: str, section: str) -> None:
    assert re.search(rf"^##\s+{re.escape(section)}", runbook_text, re.MULTILINE), \
        f"missing top-level section: {section}"


@pytest.mark.parametrize("alert", REQUIRED_ALERTS)
def test_every_alert_has_section_with_diagnosis_and_remediation(
    runbook_text: str, alert: str
) -> None:
    # Section header present.
    section_pattern = rf"^###\s+{re.escape(alert)}"
    section_match = re.search(section_pattern, runbook_text, re.MULTILINE)
    assert section_match, f"missing alert section: {alert}"

    # Slice from the section header to the next ### (or EOF) and assert the
    # required subsections live inside it. Promotion is intentionally
    # diagnosis-only (no action required) so we relax the contract there.
    start = section_match.end()
    next_section = re.search(r"^###\s+", runbook_text[start:], re.MULTILINE)
    end = start + next_section.start() if next_section else len(runbook_text)
    body = runbook_text[start:end]

    if alert == "Promotion":
        assert "No action required" in body or "no action required" in body.lower(), (
            "Promotion section should explicitly call out no-action"
        )
    else:
        assert "**Diagnosis**" in body, f"{alert}: missing **Diagnosis** block"
        assert "**Remediation**" in body, f"{alert}: missing **Remediation** block"


def test_severity_routing_table_covers_three_levels(runbook_text: str) -> None:
    for sev in ("info", "warning", "critical"):
        assert f"`{sev}`" in runbook_text, f"runbook missing `{sev}` row"


def test_internal_links_resolve(runbook_text: str) -> None:
    """Every relative link of the form `(../foo)` or `(../foo#Lnn)` must exist."""
    pattern = re.compile(r"\]\((\.\./[^)#]+)(?:#[^)]+)?\)")
    missing: list[str] = []
    for relpath in pattern.findall(runbook_text):
        target = (RUNBOOK.parent / relpath).resolve()
        if not target.exists():
            missing.append(str(target.relative_to(REPO_ROOT)))
    assert not missing, f"runbook links to non-existent files: {missing}"
