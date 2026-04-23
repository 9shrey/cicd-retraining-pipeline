# On-Call Runbook

> **Audience:** the engineer who got paged. Skim the **Triage** section first;
> drill into the alert-specific section only if needed.

## Triage (read first)

1. **Confirm the alert is real.** Check
   [Grafana → MLOps Overview](http://localhost:3000/d/mlops-overview) for the
   relevant panel. If the panel disagrees with the alert, the alert source
   (Prometheus rule or workflow) is the bug — file an incident in the
   `#mlops-runbook` channel and silence the alert for 30 min.
2. **Check what changed in the last hour.** Most pages are caused by a recent
   deploy or a config push:
   ```bash
   git log --since "1 hour ago" --pretty="%h  %an  %s"
   gh run list --workflow=deploy.yml --limit 5
   ```
3. **Establish blast radius.** Hit `/healthz` and `/metrics` on every replica.
   If `predict_errors_total` is climbing on more than one replica, treat as
   **critical** (page on-call manager) regardless of the original severity.
4. **If user traffic is degraded, roll back first, investigate second.**
   See [Rollback procedure](#rollback-procedure).

| Severity | Channels | Expected response |
|---|---|---|
| `info` | Slack `#mlops-events` | none, FYI only |
| `warning` | Slack `#mlops-alerts` | acknowledge within 30 min, fix within business hours |
| `critical` | Slack `#mlops-alerts` + PagerDuty | acknowledge within 5 min, mitigate within 15 min |

Severity routing is enforced in [`src/alerting/notifier.py`](../src/alerting/notifier.py#L23) — do **not** bypass it from app code.

---

## Alerts

### Drift detected

* **Source:** `drift-check.yml` GitHub Actions workflow (cron) emits an `info`
  event when the drift runner exits 2.
* **What it means:** the current data partition triggered enough PSI / KS / JSD
  detectors past their thresholds in `params.yaml → drift:` to warrant a
  retrain. The `retrain.yml` workflow is auto-dispatched.

**Diagnosis**
1. Open the latest drift report in the workflow artifact:
   `artifacts/drift/drift_report.json`. The `summary` block tells you which
   features fired and whether the target drifted.
2. If `target_drifted=true`, this is real label drift — retraining is the right
   action. Skip to **Remediation**.
3. If only one or two non-critical features drifted, double-check the reference
   snapshot is current (`data/reference/reference.parquet` should be < 30 days
   old per `data.reference_window_days`). A stale reference will produce false
   positives.

**Remediation**
* **Happy path (no action):** the auto-dispatched retrain will run, gates will
  judge it, and `evaluate-and-promote.yml` will either promote or reject. You
  only need to act if a *follow-up* alert fires (gate failure, etc.).
* **Stale reference:** refresh the snapshot:
  ```bash
  uv run python -m src.data.seed_reference --force
  dvc add data/reference/reference.parquet && git commit -m "refresh ref snapshot"
  ```
* **False positive (known seasonality):** raise the relevant threshold in
  `params.yaml → drift:` via PR. Do **not** silence in code.

---

### Retraining failure

* **Source:** `retrain.yml` workflow exits non-zero.
* **What it means:** the trainer crashed before producing
  `artifacts/model/model.joblib`.

**Diagnosis**
1. Open the failed job and search the log for the first traceback. Common
   causes, in order of frequency:
   * **Schema violation** in the incoming partition — see
     `src/data/schema.py`. Pandera produces a structured error naming the
     offending column.
   * **OOM** on the runner — visible as `Killed` in the kernel log. Switch the
     job to a larger runner or downgrade `training.search_budget_minutes`.
   * **DVC pull failure** — expired credentials. Rotate via the workflow's
     OIDC role.
2. Cross-check the input dataset hash recorded by the trainer against the
   one in `data/incoming/`. A mismatch means the file was rewritten mid-run.

**Remediation**
* Schema violation: fix the upstream producer (do **not** loosen the schema).
* OOM: upgrade the runner. The trainer is single-threaded by design
  (`tree_method=hist`, `n_jobs=1`) for determinism, so vertical scale is the
  lever.
* If the model trained but the smoke `/predict` failed, see
  [Smoke failure](#smoke-failure).

---

### Evaluation gate failure

* **Source:** `evaluate-and-promote.yml` workflow; the eval report is at
  `artifacts/eval/eval_report.json`.
* **What it means:** the challenger trained successfully but did not clear an
  absolute threshold (`evaluation.gates.*`) or did not beat the champion by
  the required delta (`evaluation.challenger_must_beat_champion_by`).

**Diagnosis**
1. Open the eval report. Every failure is in `gate.reasons` with the metric,
   value, and threshold inline (e.g.
   `auc=0.7891 below minimum 0.8200`).
2. Check `per_slice` for fairness regressions — a per-slice AUC under
   `evaluation.gates.per_slice_auc_min` is a *blocking* failure even if the
   global AUC passed.
3. Compare against the previous successful run's eval report to see which
   metric moved. A sudden Brier-score jump usually points at calibration drift
   in a single feature.

**Remediation**
* Do **not** lower the gates to make a model pass. Either:
  1. Investigate why the challenger regressed (start with the
     `per_slice` block and the dataset hash) and fix the root cause, or
  2. Roll forward with the current champion (no action needed — the gate
     correctly blocked promotion).
* If the gates themselves are wrong (e.g. unrealistic AUC target after a
  domain shift), raise a PR against `params.yaml` with justification and
  champion + challenger metrics in the description.

---

### Promotion (info)

* **Source:** `champion_challenger.decide_and_promote()` writes a record to
  `docs/promotions.log` and emits an `info` event.
* **What it means:** a new champion was promoted. **No action required.**
* **If unexpected:** verify the audit record (git SHA, MLflow run ID, dataset
  hash) matches the workflow run that produced it. The registry log is at
  `<registry_root>/<model>/promotions.log` (JSONL, append-only).

---

### Rollback

* **Source:** `rollout.run_rollout` returns `outcome="rolled_back"` after a
  canary SLO breach; emits a `critical` event.
* **What it means:** a candidate version was promoted to the canary stage,
  breached either `deployment.rollback_on.error_rate_pct` or
  `deployment.rollback_on.latency_p99_ms`, and the orchestrator restored the
  previous champion.

**Diagnosis**
1. Open the rollout result printed at the end of the deploy job. The
   `aborted_at_percent` and `reasons` fields tell you which step failed and
   on which SLO.
2. Pull the canary-step metrics from Prometheus over the breach window:
   `rate(predict_errors_total[1m])` and
   `histogram_quantile(0.99, rate(predict_latency_ms_bucket[1m]))`.
3. Check the previous champion's baseline on the same query — a near-equal
   baseline suggests an *infra* problem (pod thrashing, cold cache), not a
   model regression.

**Remediation**
* **Real model regression:** the rollback already restored service. Open a
  postmortem; do not re-promote the same artifact.
* **Infra noise (cold cache, runner saturation):** wait one canary window
  and re-trigger `deploy.yml` manually. If it breaches again, treat as a
  real regression.
* **Recurring rollbacks of *every* candidate:** the SLO thresholds in
  `params.yaml → deployment.rollback_on:` may be too tight for the current
  baseline. Raise via PR with a week of p99 / error-rate data.

See [Rollback procedure](#rollback-procedure) below if you need to roll back
manually.

---

### SLA breach (latency or error-rate)

* **Source:** Prometheus alert rule on the FastAPI server. Two flavours:
  * **Latency:** `histogram_quantile(0.99, rate(predict_latency_ms_bucket[5m])) > deployment.rollback_on.latency_p99_ms`.
  * **Error rate:** `rate(predict_errors_total[5m]) / rate(predict_requests_total[5m]) > 0.01`.
* **What it means:** users are seeing degraded service *outside* of a canary
  window. This is unconditionally `critical`.

**Diagnosis**
1. `/metrics` on each replica — confirm the breach is global, not one bad pod.
2. Check the in-process router weights. A bad config push can split traffic
   100% to a stale model.
3. Tail server logs for `predict_errors_total` increment causes — most are
   schema validation failures from a new feature in the input payload.

**Remediation**
* If the spike correlates with the most recent deploy: **roll back** (see
  below) before further investigation.
* If schema validation is the cause: pin the offending feature in
  `src/data/schema.py` to non-strict, **only** as a temporary mitigation, and
  open a PR against the upstream producer to fix the contract.
* If only one replica is bad: bounce it
  (`kubectl rollout restart deploy/serving`) and watch metrics for 5 min.

---

### Smoke failure

* **Source:** `scripts/smoke.sh` returns non-zero in `deploy.yml`.
* **What it means:** the just-deployed `/predict` endpoint failed a one-record
  sanity check. Deploy is aborted before any traffic is routed.

**Diagnosis**
1. Check the smoke log for the actual response. A 503 means the pod is still
   coming up; a 400 means the model artifact is incompatible with the request
   schema.
2. Verify the artifact uploaded to the registry has the expected sha256.

**Remediation**
* If the pod is slow to come up: increase `readinessProbe.initialDelaySeconds`
  in the helm values rather than sleeping in the smoke script.
* If the artifact is incompatible: roll back — a smoke failure with traffic
  not yet routed is the cheapest possible recovery.

---

## Rollback procedure

For most pages the orchestrator rolls back automatically. Use these steps
**only** when the orchestrator is itself broken or you are reverting a
deliberate manual promotion.

```bash
# 1. Confirm the current champion and the most recent archived version.
uv run python - <<'PY'
from pathlib import Path
from src.promotion.registry import Registry
reg = Registry(Path("artifacts/registry"), "adult")
print("champion:", reg.champion)
for v in reg.list_versions():
    print(v.version, v.stage)
PY

# 2. Roll back to the most recent archived version.
uv run python - <<'PY'
from pathlib import Path
from src.promotion.registry import Registry
from src.promotion.champion_challenger import rollback
reg = Registry(Path("artifacts/registry"), "adult")
print(rollback(reg))
PY

# 3. Re-run the deploy workflow to push the restored champion.
gh workflow run deploy.yml
```

The `rollback()` call is loud and audited: it appends a record to
`promotions.log` and (in production) emits a `critical` alert.

---

## Reference: severity → channel routing

| Event kind | Severity | Where to find it in code |
|---|---|---|
| `drift_detected` | `info` | `src/drift/runner.py` |
| `retrain_failed` | `critical` | `.github/workflows/retrain.yml` |
| `gate_failed` | `warning` | `src/promotion/champion_challenger.py` |
| `promoted` | `info` | `src/promotion/champion_challenger.py` |
| `rolled_back` | `critical` | `src/deployment/rollout.py` |
| `sla_breach` | `critical` | Prometheus alert rule |
| `smoke_failed` | `critical` | `scripts/smoke.sh` |

If you add a new alert, add a row here, a section above, and ensure the
notifier routes it correctly.
