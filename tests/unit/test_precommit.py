"""Static-validation tests for `.pre-commit-config.yaml` and the LICENSE.

Pin the dev-hygiene contract:

* config parses as YAML and lists every required hook
* every repo entry has a pinned ``rev`` (no floating refs)
* hooks we depend on for safety (`gitleaks`, `detect-private-key`,
  `check-merge-conflict`, `check-added-large-files`) are present
* MIT LICENSE file exists and looks legitimate
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = REPO_ROOT / ".pre-commit-config.yaml"
LICENSE = REPO_ROOT / "LICENSE"


# ---------------------------------------------------------------------------
# pre-commit config
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cfg() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_config_exists() -> None:
    assert CONFIG.exists()


def test_config_parses_and_has_repos(cfg: dict) -> None:
    assert isinstance(cfg, dict)
    repos = cfg.get("repos")
    assert isinstance(repos, list) and repos, "repos: must be a non-empty list"


def test_default_python_pinned(cfg: dict) -> None:
    # Floating "python3" causes hook envs to drift between contributors.
    dlv = cfg.get("default_language_version", {})
    assert re.match(r"^python3\.\d+$", str(dlv.get("python", ""))), \
        f"default_language_version.python must be pinned, got {dlv!r}"


def test_every_repo_has_pinned_rev(cfg: dict) -> None:
    """No floating refs (HEAD, main, master) in production hook config."""
    bad: list[str] = []
    for repo in cfg["repos"]:
        rev = str(repo.get("rev", ""))
        if not rev or rev.lower() in {"head", "main", "master", "latest"}:
            bad.append(f"{repo.get('repo')}: rev={rev!r}")
    assert not bad, f"unpinned hook revs: {bad}"


REQUIRED_HOOK_IDS: tuple[str, ...] = (
    "ruff",
    "ruff-format",
    "trailing-whitespace",
    "end-of-file-fixer",
    "check-yaml",
    "check-toml",
    "check-merge-conflict",
    "check-added-large-files",
    "detect-private-key",
    "debug-statements",
    "mypy",
    "gitleaks",
)


@pytest.mark.parametrize("hook_id", REQUIRED_HOOK_IDS)
def test_required_hook_present(cfg: dict, hook_id: str) -> None:
    found = {
        h.get("id")
        for repo in cfg["repos"]
        for h in repo.get("hooks", [])
    }
    assert hook_id in found, \
        f"required hook missing: {hook_id} (have: {sorted(found)})"


def test_mypy_scoped_to_src(cfg: dict) -> None:
    """mypy is heavy — must not run on tests/ in the hook layer."""
    for repo in cfg["repos"]:
        for h in repo.get("hooks", []):
            if h.get("id") == "mypy":
                assert h.get("files") == "^src/", \
                    f"mypy hook should be scoped to ^src/, got {h.get('files')!r}"
                return
    pytest.fail("mypy hook not found")


def test_large_files_threshold_sane(cfg: dict) -> None:
    """A 500 KB cap keeps notebooks/datasets out of the repo."""
    for repo in cfg["repos"]:
        for h in repo.get("hooks", []):
            if h.get("id") == "check-added-large-files":
                args = h.get("args", [])
                joined = " ".join(args)
                m = re.search(r"--maxkb=(\d+)", joined)
                assert m, f"check-added-large-files missing --maxkb=, args={args}"
                assert int(m.group(1)) <= 1024, \
                    "large-files threshold should be ≤1 MB to block stray data files"
                return
    pytest.fail("check-added-large-files hook not found")


# ---------------------------------------------------------------------------
# LICENSE
# ---------------------------------------------------------------------------


def test_license_exists() -> None:
    assert LICENSE.exists(), "LICENSE file is missing"


def test_license_is_mit() -> None:
    text = LICENSE.read_text(encoding="utf-8")
    assert "MIT License" in text
    assert "Permission is hereby granted" in text
    assert 'WITHOUT WARRANTY OF ANY KIND' in text
