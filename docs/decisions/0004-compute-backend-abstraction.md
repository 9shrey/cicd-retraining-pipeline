# ADR 0004 — Compute backends: local + SageMaker, Vertex stub

* **Status:** Accepted
* **Date:** 2026-04-22
* **Deciders:** MLOps team
* **Supersedes:** —

## Context

The trainer must run in three environments: a developer laptop (fast
iteration), AWS (production), and GCP (DR / cost-arbitrage). Hard-coding
either cloud SDK leaks vendor concepts (job names, IAM, regions) into
training code and blocks the other path.

## Decision

Define one `Backend` Protocol in
[`src/training/backends/base.py`](../../src/training/backends/base.py)
with three methods (`submit`, `status`, `fetch_artifacts`). Provide:

* [`local.py`](../../src/training/backends/local.py) — in-process; used
  for tests and the demo pipeline.
* [`sagemaker.py`](../../src/training/backends/sagemaker.py) — fully
  wired against boto3, with `_ensure_clients()` lazy-init so import
  works without AWS creds.
* [`vertex.py`](../../src/training/backends/vertex.py) — documented stub.
  Glue to `aiplatform.CustomJob.run()` is a known TODO; not on critical
  path for v1.

## Consequences

* **Positive** — trainer code is cloud-agnostic; CI exercises both
  `local` and `sagemaker` (boto3 mocked); Vertex can be filled in
  without trainer changes.
* **Negative** — Vertex is not production-ready in v1. Documented as
  such in `README.md` and [`docs/architecture.md`](../architecture.md#7-compute-backend-abstraction).
* **Neutral** — Protocol-based abstraction is lighter than ABC and plays
  well with mypy.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Cloud-specific trainers | Code duplication; no shared eval/promotion. |
| Kubernetes Jobs / Argo | Adds a cluster requirement for laptops; v2 candidate. |
| Ray / Dask | Heavyweight for the single-node training jobs we run. |
