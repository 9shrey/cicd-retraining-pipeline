# ADR 0005 — Package manager: `uv` over `poetry`

* **Status:** Accepted
* **Date:** 2026-04-22
* **Deciders:** MLOps team
* **Supersedes:** —

## Context

We need a deterministic Python package manager for both local dev and CI.
Lock-file resolution speed matters: every CI run installs deps, and slow
resolution dominates cold-cache wall time.

## Decision

Use [`uv`](https://docs.astral.sh/uv/) with `pyproject.toml` + `uv.lock`.
The Makefile targets all delegate to `uv run` / `uv sync`.

## Consequences

* **Positive** — order-of-magnitude faster resolution and install vs
  poetry; native PEP 621 `pyproject.toml` (no `tool.poetry` block);
  one binary, no Python bootstrap problem.
* **Negative** — younger project; some niche features (build backends,
  groups) are still maturing.
* **Neutral** — `uv` understands poetry-style lockfiles enough that a
  future migration is feasible.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| poetry | Slow resolver; non-standard `pyproject.toml` shape. |
| pip-tools | Manual two-file workflow; no env management. |
| pipenv | Maintenance status uncertain. |
| conda | Heavier than needed; we have no native deps that require it. |
