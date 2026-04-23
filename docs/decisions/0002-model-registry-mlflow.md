# ADR 0002 — Model registry: MLflow Model Registry

* **Status:** Accepted
* **Date:** 2026-04-22
* **Deciders:** MLOps team
* **Supersedes:** —

## Context

Promotion from a candidate model to serving production must be **atomic,
auditable, and reversible**. We need a system of record for "what is in
production right now?" that survives operator turnover and can be queried
by both humans and CI.

## Decision

Use **MLflow Model Registry** as the single source of truth, with the
canonical lifecycle `Staging → Production → Archived`. Implementation in
[`src/promotion/registry.py`](../../src/promotion/registry.py) and
[`src/promotion/champion_challenger.py`](../../src/promotion/champion_challenger.py).

Every promotion appends a signed audit record (git SHA + dataset hash +
MLflow run ID + gate report digest + deploy event) to
[`docs/promotions.log`](../promotions.log) **and** writes the same record
as MLflow tags on the registered version.

## Consequences

* **Positive** — MLflow is already our tracking server, so no new
  infrastructure; tags + stages give a complete audit trail; rollback is
  a registry transition, not a rebuild.
* **Negative** — MLflow's stage model is being deprecated upstream in
  favor of "aliases"; we accept the migration debt and isolate the calls
  in `registry.py` (one place to change).
* **Neutral** — registry is backed by S3/MinIO via `infra/docker-compose.yml`
  for the local stack.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| SageMaker Model Registry | Couples us to AWS; we want backend-agnostic promotion. |
| Vertex Model Registry | Same coupling, opposite cloud. |
| Custom JSON in S3 | Reinvents stages, transitions, and audit; no UI. |
| W&B Artifacts | Excellent for tracking but stage model is weaker; kept as mirror only. |
