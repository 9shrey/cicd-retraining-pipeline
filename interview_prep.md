Interview answer bank
These are the questions you'll get verbatim, with the answer you should give.

1. "Walk me through the architecture."
Six stages, each isolated behind a contract:

Drift detector runs on cron (every 6 h) — compares incoming batch against the reference window with PSI + KS + JSD per feature, plus a target-drift PSI on the label. Writes drift_report.json, exits 2 on trigger.
The exit code fires repository_dispatch → retraining workflow picks a backend (local / SageMaker / Vertex), trains, logs to MLflow, registers as Staging.
Evaluation gates pull champion + challenger, run AUC / F1 / Brier / ECE / per-slice metrics on a holdout, and write a markdown gate report.
On pass, promotion transitions challenger to Production, demotes the champion to Archived, and appends a signed audit record.
Deployer drives shadow → canary (5/25/50/100%) → blue-green pointer flip, with automatic rollback on SLO breach.
Alerting (Slack info/warning, PagerDuty critical) and observability (Prometheus + Grafana) wrap everything.
2. "Why combine PSI + KS + JSD instead of picking one?"
Each catches a different failure mode. PSI is great on binned distributions and gives interpretable thresholds (>0.2 = significant). KS catches shape changes that a histogram would smear out, and gives a p-value. JSD is bounded [0,1], symmetric, and behaves on categorical features where KS is undefined. We trigger on an any-of vote across min_features_drifted features, which reduces false positives versus single-method detection. Evidently is report-only — too opaque for a gate.

3. "Why gate on calibration and slices, not just AUC?"
A model can have higher AUC than the champion and still be worse in production. Two failure modes: (a) it ranks well but its probabilities are miscalibrated, so any downstream threshold-based decision degrades — caught by Brier + ECE; (b) it improves on the average but regresses on a protected slice — caught by per_slice_auc_min. Both are hard gates: better top-line metrics never override them.

4. "Why shadow → canary → blue-green? That's three phases."
Three independent safety checks at increasing risk budgets:

Shadow validates wiring + latency + prediction agreement at zero user impact.
Canary validates against real traffic at small slices (5 → 25 → 50 → 100%); auto-rollback if error_rate_pct or p99 latency_ms is breached.
Blue-green is the final atomic pointer flip — rollback is O(1) and never requires a rebuild.
A direct cutover skips the production-traffic-shape validation. Canary-only misses cheap wiring bugs that shadow catches for free. Blue-green-only makes the first user the canary.

5. "How do you guarantee atomic, idempotent promotion?"
Three things:

Promotions are content-addressed — keyed on (challenger_run_id, gate_report_digest). Re-running with the same inputs is a no-op.
The transition + audit-log append happen inside one logical unit; if either fails, we restore the prior Production pointer.
Every promotion writes git SHA + dataset hash + MLflow run ID + gate result digest + deploy event to both promotions.log and as MLflow tags. So the audit answers "what is in production right now and how did it get there?" without reading code.
6. "What are your safety rails?"
Refuse to auto-promote if:

Training data shrank > 20% (probably a pipeline bug, not real drift).
Any protected-slice metric regresses past the configured floor.
Calibration ECE worsens vs the champion.
Plus the rollout-time rails: error rate and p99 latency budgets per canary step.

7. "How is this testable without spinning up MLflow / S3 / SageMaker?"
Every external boundary is mocked at the SDK seam:

MLflow: a fake mlflow module injected via sys.modules; tests assert on log_params, log_metric, log_artifact calls.
boto3 SageMaker: lazy client init (_ensure_clients()) so import works without AWS creds; tests use a stub client.
Slack/PagerDuty: HTTP transport is a test double.
Evidently: optional secondary signal — module degrades to None if absent, so the rest of the pipeline still runs.
Result: the full suite (unit + integration + property + perf) runs in ~30 s with no network and no Docker.

8. "How do you prevent silent rot in docs and config?"
Static-validation tests pin every doc-shaped contract:

The runbook must have a section + Diagnosis + Remediation for every alert in the routing table.
README must contain the 60-second quickstart, the mermaid diagram, and links to all four workflow files.
Every ADR must have Status / Date / Deciders / Context / Decision / Consequences / Alternatives.
pre-commit-config.yaml must have every hook pinned (no floating HEAD/main).
Every relative link in any markdown file must resolve to a real path in the repo.
A doc that drifts from reality is a failing test, not just a stale page.

9. "What's not in the box, and why?"
Out-of-scope and documented in docs/architecture.md §10: feature store, online learning, multi-model ensembles, full Terraform IaC, multi-region. Vertex AI backend is a deliberate stub — the abstraction is in place; only the aiplatform.CustomJob.run() glue is missing. Knowing what you didn't build and why is more important than pretending coverage you don't have.

10. "If I gave you a week, what would you add next?"
Wire up Vertex AI to match SageMaker (same Backend Protocol, ~half a day of glue).
Migrate MLflow Staging/Production stages to aliases — the stage API is being deprecated and we already isolated the call site in registry.py.
Replace the in-process weighted router with Nginx weighted upstreams for production-grade canary; the abstraction supports it.
Add an adversarial validation classifier as a third drift signal.
Burn-rate alerts on SLO error budgets in Grafana, not just threshold alerts.
11. Quick pop-quiz answers (one-liners)
Q	A
Why uv over poetry?	Order-of-magnitude faster resolver; native PEP 621; one binary.
Why MLflow Registry over SageMaker Registry?	Cloud-agnostic; we want backend-portable promotion.
What's your rollback time?	O(1) — single pointer flip; old version stays warm for shadow_duration_minutes.
What if Slack is down?	Alerting logs and continues; never blocks the pipeline. Same for PagerDuty.
What if MLflow is down?	mlflow_logger.log_run swallows the error and returns None; the local model + metrics file are the source of truth.
Determinism story?	Fixed seeds; dataset hash logged per run; same inputs → same MLflow run.
Secrets?	OIDC for cloud auth (no long-lived keys); env / GitHub Secrets / cloud secret manager.
