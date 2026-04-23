"""Static-validation tests for Architecture Decision Records.

MASTER_PROMPT §9: "At least one ADR per major decision (drift method,
registry choice, rollout strategy)." This pins the ADR contract so the
record set cannot silently rot or lose its required entries.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ADR_DIR = REPO_ROOT / "docs" / "decisions"
INDEX = ADR_DIR / "README.md"

REQUIRED_ADRS: tuple[tuple[str, str], ...] = (
    # (number, slug-substring that must appear in filename)
    ("0001", "drift"),
    ("0002", "registry"),
    ("0003", "rollout"),
)

ADR_FILE_RE = re.compile(r"^\d{4}-[a-z0-9-]+\.md$")
REQUIRED_SECTIONS: tuple[str, ...] = (
    "Context",
    "Decision",
    "Consequences",
    "Alternatives considered",
)
REQUIRED_HEADER_FIELDS: tuple[str, ...] = (
    "Status",
    "Date",
    "Deciders",
)


def _adr_files() -> list[Path]:
    return sorted(p for p in ADR_DIR.iterdir()
                  if p.is_file() and ADR_FILE_RE.match(p.name))


def test_index_exists_and_is_not_a_todo() -> None:
    assert INDEX.exists()
    text = INDEX.read_text(encoding="utf-8")
    assert "TODO" not in text, "ADR index still contains TODO markers"


def test_at_least_three_adrs_present() -> None:
    files = _adr_files()
    assert len(files) >= 3, f"expected ≥3 ADRs, found {len(files)}: {files}"


@pytest.mark.parametrize("number,slug", REQUIRED_ADRS)
def test_required_adr_present(number: str, slug: str) -> None:
    matches = [p for p in _adr_files()
               if p.name.startswith(f"{number}-") and slug in p.name.lower()]
    assert matches, (
        f"missing required ADR {number}-*{slug}*.md "
        f"(found: {[p.name for p in _adr_files()]})"
    )


@pytest.mark.parametrize("adr_path", _adr_files(), ids=lambda p: p.name)
def test_adr_has_required_sections(adr_path: Path) -> None:
    text = adr_path.read_text(encoding="utf-8")
    for section in REQUIRED_SECTIONS:
        assert re.search(rf"^##\s+{re.escape(section)}", text, re.MULTILINE), \
            f"{adr_path.name}: missing ## {section}"
    for field in REQUIRED_HEADER_FIELDS:
        assert f"**{field}:**" in text, \
            f"{adr_path.name}: missing **{field}:** header field"


@pytest.mark.parametrize("adr_path", _adr_files(), ids=lambda p: p.name)
def test_adr_status_is_recognised(adr_path: Path) -> None:
    text = adr_path.read_text(encoding="utf-8")
    m = re.search(r"\*\*Status:\*\*\s+(\w+)", text)
    assert m, f"{adr_path.name}: no Status line"
    assert m.group(1) in {"Proposed", "Accepted", "Superseded", "Deprecated"}, \
        f"{adr_path.name}: unknown status {m.group(1)!r}"


@pytest.mark.parametrize("adr_path", _adr_files(), ids=lambda p: p.name)
def test_adr_internal_links_resolve(adr_path: Path) -> None:
    text = adr_path.read_text(encoding="utf-8")
    pattern = re.compile(r"\]\((\.\.[^)#]*?)(?:#[^)]*)?\)")
    missing: list[str] = []
    for rel in pattern.findall(text):
        target = (adr_path.parent / rel).resolve()
        if not target.exists():
            missing.append(rel)
    assert not missing, f"{adr_path.name}: dead links {missing}"


def test_index_lists_every_adr() -> None:
    index_text = INDEX.read_text(encoding="utf-8")
    for adr in _adr_files():
        assert adr.name in index_text, \
            f"ADR index does not link to {adr.name}"
