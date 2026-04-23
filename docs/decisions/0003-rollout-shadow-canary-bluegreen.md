# ADR 0003 — Rollout: shadow → canary → blue-green

* **Status:** Accepted
* **Date:** 2026-04-22
* **Deciders:** MLOps team
* **Supersedes:** —

## Context

A model that passes offline gates can still degrade on real traffic
(distribution skew, latency under load, infra wiring bugs). We need a
rollout that validates against production traffic shape **before** taking
any user-visible risk, with a fast rollback path.

## Decision

Three phases, orchestrated by
[`src/deployment/rollout.py`](../../src/deployment/rollout.py):

1. **Shadow** — challenger receives a copy of production traffic;
   responses are compared but never returned to users. Validates wiring,
   latency, and prediction agreement.
2. **Canary** — stepped traffic split per `deployment.canary_traffic_percent`
   (default `[5, 25, 50, 100]`), with hold time `canary_step_minutes` between
   steps. Auto-rollback on `error_rate_pct` or `latency_p99_ms` breach.
3. **Blue-Green** — once canary reaches 100 % cleanly, the router pointer
   flips atomically. Old version stays warm for `shadow_duration_minutes` so
   rollback is a single pointer flip back.

## Consequences

* **Positive** — three independent safety checks at increasing risk
  budgets; rollback is O(1) and never requires a rebuild; every transition
  emits a Slack message for traceability.
* **Negative** — three-phase rollout is slower than a direct cutover
  (~45 min on default config); operators must wait or override.
* **Neutral** — requires a router that supports weighted split; we ship
  an in-process weighted router in [`src/serving/router.py`](../../src/serving/router.py)
  and document Nginx as a production-grade alternative.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Direct cutover | No production validation; rollback requires rebuild. |
| Canary only | Misses wiring bugs that shadow would catch cheaply. |
| Blue-green only | All-or-nothing; first user to hit the new version is the canary. |
| Feature-flag style A/B | Adds a flag service; overkill for a single model swap. |
