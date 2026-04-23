# Architecture

This document is the authoritative system reference. The
[README](../README.md) is the elevator pitch; this is the engineering
contract. Operational response lives in [`runbook.md`](runbook.md);
design rationale lives in [`decisions/`](decisions/).

---

## 1. System overview

```mermaid
flowchart LR
    subgraph Sources[Data sources]
        RAW[(data/raw)]
        INC[(data/incoming)]
        REF[(data/reference)]
    end

    subgraph Detect[src/drift]
        RUN[runner.py]
        PSI[psi.py]
        KS[ks.py]
        JSD[jsd.py]
        EV[evidently_report.py]
    end

    subgraph Train[src/training]
        TR[trainer.py]
        BL[backends/local.py]
        BS[backends/sagemaker.py]
        BV[backends/vertex.py<br/><i>stub</i>]
        ML[mlflow_logger.py]
    end

    subgraph Eval[src/evaluation]
        MET[metrics.py]
        SLI[slices.py]
        GAT[gates.py]
    end

    subgraph Promote[src/promotion]
        CC[champion_challenger.py]
        REG[registry.py]
    end

    subgraph Deploy[src/deployment]
        SH[shadow.py]
        CN[canary.py]
        BG[blue_green.py]
        RO[rollout.py]
    end

    subgraph Serve[src/serving]
        APP[app.py]
        ROUT[router.py]
    end

    subgraph Obs[Observability]
        PROM[(Prometheus)]
        GRAF[(Grafana)]
        ALERT[src/alerting]
    end

    REF --> RUN
    INC --> RUN
    RUN --> PSI & KS & JSD & EV
    RUN -->|drift_report.json| Train
    RAW --> TR
    TR --> BL & BS & BV
    BL & BS --> ML
    ML -->|MLflow run| Eval
    Eval --> GAT
    GAT -->|pass| Promote
    Promote --> REG
    REG -->|production| Deploy
    Deploy --> SH --> CN --> BG --> Serve
    Serve --> ROUT --> APP
    APP --> PROM --> GRAF
    Deploy -. on breach .-> ALERT
    GAT -. on fail .-> ALERT
    RUN -. on drift .-> ALERT
```

---

## 2. Component contracts

| Component                  | Input                                   | Output                                    | Failure mode                              |
| -------------------------- | --------------------------------------- | ----------------------------------------- | ----------------------------------------- |
| `drift/runner`             | `data/reference/`, `data/incoming/`     | `artifacts/drift/drift_report.json`, exit code 0/2 | exit 1 + alert on schema mismatch         |
| `training/trainer`         | dataset version (DVC), `params.yaml`    | MLflow run + `Staging` registry version   | non-zero exit + alert; no partial registry write |
| `evaluation/gates`         | champion + challenger run IDs           | `artifacts/eval/eval_report.json`, pass/fail with reasons | gate fail does not raise; promotion just refuses |
| `promotion/champion_challenger` | gate report                        | `Production` transition + `promotions.log` append | rollback restores prior `Production` pointer; idempotent |
| `deployment/rollout`       | new model version                       | shadow → canary → blue-green state machine | auto-rollback on SLO breach; pointer flip  |
| `serving/app`              | HTTP request                            | prediction + `/metrics` + structured log  | `5xx` increments error counter → SLO trigger |
| `alerting`                 | event + severity                        | Slack (always) + PagerDuty (critical)     | logs and continues; never blocks pipeline  |

---

## 3. Data flow (happy path)

1. **Ingestion** — new batch lands in `data/incoming/` (DVC-tracked).
2. **Drift check** (cron 6h, [`drift-check.yml`](../.github/workflows/drift-check.yml))
   compares incoming vs `data/reference/` using PSI + KS + JSD + Evidently.
   Writes `drift_report.json`. Exits `2` if `min_features_drifted` exceeded.
3. **Retrain dispatch** — exit `2` triggers
   [`retrain.yml`](../.github/workflows/retrain.yml) via `repository_dispatch`
   with `compute_backend` and `data_version` inputs.
4. **Training** — selected backend (`local` / `sagemaker`) trains, logs
   params + metrics + dataset hash + git SHA to MLflow, registers as
   `Staging`.
5. **Evaluation** — [`evaluate-and-promote.yml`](../.github/workflows/evaluate-and-promote.yml)
   pulls champion (`Production`) + challenger (`Staging`), runs full gate
   suite + slice metrics + calibration on holdout. Writes markdown gate
   report to PR comment if invoked from PR.
6. **Promotion** — challenger transitions to `Production`, prior champion to
   `Archived`. Audit record appended to `docs/promotions.log` and tagged on
   the MLflow run.
7. **Rollout** — [`deploy.yml`](../.github/workflows/deploy.yml) drives
   shadow (no user impact) → canary (5 → 25 → 50 → 100 %) → blue-green
   pointer flip.
8. **Observation** — Prometheus scrapes `/metrics`. Grafana dashboard shows
   p50/p99 latency, error rate, prediction drift. Slack receives one
   message per state transition.

---

## 4. Failure modes & responses

| Failure                                  | Detected by                         | Automatic response                              | Operator action |
| ---------------------------------------- | ----------------------------------- | ----------------------------------------------- | --------------- |
| Schema mismatch in incoming batch        | pandera in `drift/runner`           | drift exit `1` + warning alert                  | runbook → *Drift detected* |
| Training data shrank > 20 %              | safety rail in `training/trainer`   | abort training + critical alert                 | runbook → *Retraining failure* |
| Any gate fails                           | `evaluation/gates`                  | refuse promotion + warning alert + PR comment   | runbook → *Evaluation gate failure* |
| Calibration ECE worsens vs champion      | `evaluation/gates`                  | refuse promotion (hard gate)                    | review challenger calibration |
| Per-slice metric regresses               | `evaluation/slices` + `gates`       | refuse promotion (hard gate)                    | review slice fairness |
| Canary error rate > `error_rate_pct`     | `deployment/canary` + Prometheus    | rollback (pointer flip) + critical alert        | runbook → *Rollback* |
| Canary p99 latency > `latency_p99_ms`    | `deployment/canary` + Prometheus    | rollback + critical alert                       | runbook → *Rollback* |
| Smoke test fails post-deploy             | `scripts/smoke.sh`                  | rollback + critical alert                       | runbook → *Smoke failure* |
| Stage exceeds `step_minutes` budget      | rollout state machine               | abort + critical alert                          | runbook → *SLA breach* |

---

## 5. SLOs

| Surface           | SLI                              | SLO target           | Burn-rate alert     |
| ----------------- | -------------------------------- | -------------------- | ------------------- |
| `/predict`        | success rate                     | ≥ 99.5 % over 5 min  | 14× over 1 h        |
| `/predict`        | p99 latency                      | ≤ 250 ms             | 6× over 30 min      |
| Drift pipeline    | report freshness                 | ≤ 6 h since last run | one missed cron     |
| Retraining        | end-to-end on demo data          | ≤ 10 min             | hard timeout        |
| Promotion         | atomic — never partial           | 100 %                | any partial state   |

---

## 6. Critical invariants

1. **Determinism** — fixed seeds (`training.seed = 42`); dataset hash logged
   on every run; same inputs → same MLflow run hash.
2. **Idempotency** — re-running any workflow with the same `data_version`
   produces the same outcome; promotions are content-addressed and never
   double-applied (see
   [`src/promotion/champion_challenger.py`](../src/promotion/champion_challenger.py)).
3. **Atomic promotion** — registry transition + serving update are one
   logical unit. Any failure rolls both back.
4. **Zero-downtime rollout** — blue-green swap only after canary passes all
   SLOs. Rollback is a single pointer flip, never a rebuild.
5. **Auditability** — every promotion writes git SHA + dataset hash + MLflow
   run + gate report + deploy event to `promotions.log` and as MLflow tags.
6. **Safety rails** — never auto-promote if (a) training data shrank > 20 %,
   (b) any protected-slice metric regresses beyond config, or (c)
   calibration ECE worsens.
7. **No silent fallbacks** — missing creds / data / config fail loudly with
   actionable messages.
8. **Secrets** — never committed; loaded from env / GitHub Secrets / cloud
   secret manager via [`src/config/`](../src/config/).

---

## 7. Compute-backend abstraction

```python
# src/training/backends/base.py (interface)
class Backend(Protocol):
    def submit(self, job: TrainingJob) -> JobHandle: ...
    def status(self, handle: JobHandle) -> JobStatus: ...
    def fetch_artifacts(self, handle: JobHandle, dest: Path) -> None: ...
```

| Backend     | Status        | Notes                                        |
| ----------- | ------------- | -------------------------------------------- |
| `local`     | ✅ wired       | in-process; used for tests + demo            |
| `sagemaker` | ✅ wired       | boto3 with `_ensure_clients()` lazy-init     |
| `vertex`    | 🟡 stub       | TODO: `aiplatform.CustomJob.run()` glue      |

The CI matrix exercises `local` + `sagemaker` (mocked at boto3 boundary).

---

## 8. Observability stack

- **Logs** — structured JSON via stdlib `logging` + JSON formatter; every
  record carries `run_id`, `model_version`, `request_id`.
- **Metrics** — `prometheus-client` exposes:
  - `predict_requests_total{status}`
  - `predict_latency_seconds` (histogram, p50/p99)
  - `model_version_info{version, stage}`
  - `drift_score{feature, method}`
- **Dashboards** — Grafana JSON pre-loaded from
  [`infra/grafana/dashboards/`](../infra/grafana/dashboards/).
- **Alerts** — Slack (info / warning / critical) + PagerDuty (critical only),
  routed by [`src/alerting/notifier.py`](../src/alerting/notifier.py).

---

## 9. Local stack

[`infra/docker-compose.yml`](../infra/docker-compose.yml) brings up:

| Service     | Image / port            | Purpose                       |
| ----------- | ----------------------- | ----------------------------- |
| MLflow      | `ghcr.io/mlflow/mlflow` :5000 | Tracking + registry      |
| MinIO       | `minio/minio` :9000/:9001     | S3-compatible artifacts  |
| Prometheus  | `prom/prometheus` :9090       | Metrics scrape           |
| Grafana     | `grafana/grafana` :3000       | Dashboards               |

`make bootstrap` brings the stack up and seeds `data/reference/` from the
chosen public dataset (UCI Adult Income).

---

## 10. Out of scope (v1)

Documented as future work; not built:

- Feature store (Feast / Tecton)
- Online learning / streaming retraining
- Multi-model ensembles or routing policies beyond weighted split
- Full IaC (Terraform) for the cloud account
- Multi-region / DR rollout
