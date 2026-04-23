"""Static-validation tests for README.md and docs/architecture.md.

Pin the documentation contract demanded by MASTER_PROMPT §9:

    * "README.md has a 60-second quickstart and an architecture diagram."
    * docs/architecture.md is the engineering reference (not a stub).

These tests catch the most common drift modes: a section being removed,
a link rotting, the diagram disappearing, or the doc reverting to a TODO.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
README = REPO_ROOT / "README.md"
ARCH = REPO_ROOT / "docs" / "architecture.md"


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def readme_text() -> str:
    return README.read_text(encoding="utf-8")


def test_readme_exists_and_substantial() -> None:
    assert README.exists()
    assert len(README.read_text(encoding="utf-8").splitlines()) >= 80


@pytest.mark.parametrize(
    "section",
    [
        "60-second quickstart",
        "Architecture",
        "Repository layout",
        "Configuration contract",
        "Development",
    ],
)
def test_readme_required_sections(readme_text: str, section: str) -> None:
    assert re.search(rf"^##\s+{re.escape(section)}", readme_text, re.MULTILINE), \
        f"README missing section: {section}"


def test_readme_quickstart_lists_every_demo(readme_text: str) -> None:
    # The quickstart must mention every demo make-target so reviewers see the
    # full happy path at a glance.
    for target in ("make bootstrap", "make demo-drift", "make demo-retrain",
                   "make demo-deploy", "make demo-rollback"):
        assert target in readme_text, f"README quickstart missing: {target}"


def test_readme_has_mermaid_diagram(readme_text: str) -> None:
    # MASTER_PROMPT §9: "README.md has ... an architecture diagram".
    assert "```mermaid" in readme_text, "README missing mermaid diagram"
    # Must reference the headline workflow files so the diagram is anchored
    # to real CI rather than abstract boxes.
    for ref in ("drift-check.yml", "retrain.yml",
                "evaluate-and-promote.yml", "deploy.yml"):
        assert ref in readme_text, f"diagram missing workflow ref: {ref}"


def test_readme_has_no_todo_or_scaffolding_marker(readme_text: str) -> None:
    assert "TODO" not in readme_text
    assert "Scaffolding in progress" not in readme_text


# ---------------------------------------------------------------------------
# docs/architecture.md
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def arch_text() -> str:
    return ARCH.read_text(encoding="utf-8")


def test_architecture_exists_and_substantial() -> None:
    assert ARCH.exists()
    assert len(ARCH.read_text(encoding="utf-8").splitlines()) >= 100, \
        "architecture.md looks like a stub"


def test_architecture_has_no_todo(arch_text: str) -> None:
    # The original file was 3 lines containing the word TODO. We allow TODO
    # *inside* the Vertex backend status row (a deliberate stub note) but
    # nowhere else — guard with a count.
    todos = [m for m in re.finditer(r"\bTODO\b", arch_text)]
    assert len(todos) <= 1, f"architecture.md has stray TODOs: {len(todos)}"


@pytest.mark.parametrize(
    "section",
    [
        "System overview",
        "Component contracts",
        "Data flow",
        "Failure modes",
        "SLOs",
        "Critical invariants",
        "Compute-backend abstraction",
        "Observability stack",
        "Local stack",
        "Out of scope",
    ],
)
def test_architecture_required_sections(arch_text: str, section: str) -> None:
    assert re.search(rf"^##\s+\d+\.\s+{re.escape(section)}",
                     arch_text, re.MULTILINE), \
        f"architecture.md missing section: {section}"


def test_architecture_has_mermaid_diagram(arch_text: str) -> None:
    assert "```mermaid" in arch_text


# ---------------------------------------------------------------------------
# Cross-cutting: every relative link in either doc must resolve
# ---------------------------------------------------------------------------


def _relative_links(text: str) -> list[str]:
    # Match (./foo), (../foo), (foo) — but skip http(s), mailto, anchors.
    pattern = re.compile(r"\]\(([^)#]+?)(?:#[^)]*)?\)")
    out: list[str] = []
    for raw in pattern.findall(text):
        if raw.startswith(("http://", "https://", "mailto:", "#")):
            continue
        out.append(raw)
    return out


@pytest.mark.parametrize("doc_path", [README, ARCH], ids=["README", "architecture"])
def test_all_relative_links_resolve(doc_path: Path) -> None:
    text = doc_path.read_text(encoding="utf-8")
    base = doc_path.parent
    missing: list[str] = []
    for rel in _relative_links(text):
        target = (base / rel).resolve()
        if not target.exists():
            missing.append(rel)
    assert not missing, f"{doc_path.name} links to non-existent paths: {missing}"
