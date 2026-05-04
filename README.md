# Automated CI/CD Model Retraining Pipeline

> **Production-grade MLOps reference**: drift detection → automated retraining →
> evaluation gates → shadow / canary / blue-green deployment, fully orchestrated
> by GitHub Actions with zero manual intervention on the happy path.

[![ci](https://github.com/9shrey/cicd-retraining-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/9shrey/cicd-retraining-pipeline/actions/workflows/ci.yml)
[![drift-check](https://github.com/9shrey/cicd-retraining-pipeline/actions/workflows/drift-check.yml/badge.svg)](https://github.com/9shrey/cicd-retraining-pipeline/actions/workflows/drift-check.yml)
[![python](https://img.shields.io/badge/python-3.11-blue)](./pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-lightgrey)](./LICENSE)

![Pipeline evidence screens](docs/assets/pipeline-screens.svg)

---

## 60-second quickstart

```bash
# 1. Bootstrap: install deps + start MLflow / MinIO / Prometheus / Grafana
make bootstrap

# 2. End-to-end demo (≤ 10 min on a laptop)
make demo-drift      # inject a drifted batch → drift runner detects + alerts
make demo-retrain    # trainer → evaluation gates → champion-challenger promotion
make demo-deploy     # shadow → canary (5 / 25 / 50 / 100 %) → blue-green swap
make demo-rollback   # force an SLO breach → automatic rollback + Slack alert
```

When `bootstrap` finishes you can open:

| Service     | URL                       | Purpose                       |
| ----------- | ------------------------- | ----------------------------- |
| MLflow      | <http://localhost:5000>   | Experiments + Model Registry  |
| MinIO       | <http://localhost:9001>   | S3-compatible artifact store  |
| Prometheus  | <http://localhost:9090>   | Server + pipeline metrics     |
| Grafana     | <http://localhost:3000>   | Pre-loaded SLO dashboard      |

---

## Architecture

```mermaid
flowchart LR
    subgraph CI[GitHub Actions]
        A[drift-check.yml<br/>cron 6h] -->|repository_dispatch| B[retrain.yml]
        B --> C[evaluate-and-promote.yml]
        C --> D[deploy.yml]
    end

    subgraph DataPlane[Data & Models]
        DVC[(DVC<br/>data versions)]
        MLF[(MLflow<br/>tracking + registry)]
        WANDB[(W&B<br/>mirror)]
    end

    subgraph Detect[Drift Service]
        PSI[PSI]
        KS[KS-test]
        JSD[Jensen-Shannon]
        EV[Evidently report]
    end

    subgraph Train[Trainer]
        LOC[local]
        SM[SageMaker]
        VTX[Vertex AI<br/><i>stub</i>]
    end

    subgraph Gates[Evaluation Gates]
        AUC[AUC / F1]
        CAL[Calibration / ECE]
        SLI[Per-slice metrics]
    end

    subgraph Rollout[Deployer]
        SH[Shadow]
        CN[Canary]
        BG[Blue-Green]
    end

    A --> Detect --> MLF
    B --> Train --> MLF
    C --> Gates --> MLF
    D --> Rollout
    Rollout --> Serve[FastAPI<br/>/predict /healthz /metrics]
    Serve --> Prom[(Prometheus)] --> Graf[(Grafana)]
    Rollout -. on breach .-> Slack[Slack / PagerDuty]
    DVC --> Train
    MLF --> Rollout
```

A deeper write-up — data flow, failure modes, SLOs, idempotency proofs — lives in
[`docs/architecture.md`](docs/architecture.md). Operational response is in
[`docs/runbook.md`](docs/runbook.md). Major design decisions are recorded as
ADRs under [`docs/decisions/`](docs/decisions/).

---

## What this repo demonstrates

- **Drift layer combines distributional (PSI, JSD) and statistical (KS) signals**
  because each catches a different failure mode. Evidently AI is wired in as a
  secondary report. See [`src/drift/`](src/drift/).
- **Promotion is gated on calibration and per-slice metrics**, not just AUC, so
  a better-ranking model that miscalibrates or regresses on a protected slice is
  rejected. See [`src/evaluation/gates.py`](src/evaluation/gates.py).
- **Rollouts go shadow → canary → blue-green**, validating against real traffic
  shape before any user-visible risk. Rollback is a pointer flip.
  See [`src/deployment/rollout.py`](src/deployment/rollout.py).
- **Every promotion is auditable end-to-end**: git SHA + dataset hash + MLflow
  run ID + gate results + deploy event are linked and appended to
  [`docs/promotions.log`](docs/promotions.log).
- **Compute backend is pluggable**: `local` and `sagemaker` are fully wired,
  `vertex` is a documented stub, all behind one `Backend` interface in
  [`src/training/backends/`](src/training/backends/).

---

## Repository layout

```
src/
├── config/         pydantic-settings; loads params.yaml + env
├── data/           loaders, splitters, schema (pandera), reference seeder
├── drift/          PSI / KS / JSD / Evidently + runner (writes drift_report.json)
├── training/       trainer + backends (local / sagemaker / vertex) + MLflow logger
├── evaluation/     metrics, slices, gates (pass/fail with reasons)
├── promotion/      champion-challenger + MLflow registry transitions
├── serving/        FastAPI app, weighted router, Dockerfile
├── deployment/     shadow / canary / blue_green / rollout orchestrator
└── alerting/       Slack (primary) + PagerDuty (stub) with severity routing

.github/workflows/  ci · drift-check · retrain · evaluate-and-promote · deploy
infra/              docker-compose (MLflow + MinIO + Prometheus + Grafana)
tests/              unit · integration · property · perf
docs/               architecture · runbook · ADRs
```

---

## Configuration contract

Every threshold, slice, and toggle lives in [`params.yaml`](params.yaml). No
magic numbers in code. Examples:

```yaml
drift:
  psi_threshold: 0.2          # >0.2 = significant
  ks_pvalue: 0.01
  min_features_drifted: 3     # any-of trigger
evaluation:
  gates:
    auc_min: 0.82
    brier_max: 0.18
    calibration_ece_max: 0.05
deployment:
  canary_traffic_percent: [5, 25, 50, 100]
  rollback_on:
    error_rate_pct: 1.0
    latency_p99_ms: 250
```

---

## Results & Artifacts

The repo includes an offline toy pipeline that mirrors the production artifact contract without requiring cloud credentials or local observability services:

| artifact | purpose |
|---|---|
| [`results/drift_report.json`](results/drift_report.json) | drift trigger summary with PSI |
| [`results/before_after_metrics.csv`](results/before_after_metrics.csv) | champion vs challenger metrics |
| [`results/evaluation_gate.json`](results/evaluation_gate.json) | promotion gate decision |
| [`results/promotion.log`](results/promotion.log) | auditable promotion trail |
| [`results/rollback_event.json`](results/rollback_event.json) | rollback event shape |

## Reproduce in 5 Minutes

```bash
python examples/toy_pipeline.py
```

This regenerates the committed `results/` files in a fresh checkout. The full local stack still uses `make bootstrap`, `make demo-drift`, `make demo-retrain`, `make demo-deploy`, and `make demo-rollback`.

## Limitations

- The committed `results/` run uses simulated drift and an offline local backend.
- MLflow, MinIO, Prometheus, and Grafana demos are local reference services, not production-scale managed infrastructure.
- Cloud backends need real IAM, artifact retention, budget controls, and incident ownership before production use.
- The drift thresholds are examples; real thresholds should be calibrated per dataset and business cost.
- Rollback is modeled as a traffic-pointer flip and does not cover database or feature-store migrations.

---

## Development

```bash
make install      # uv sync --extra dev
make fmt          # ruff format + autofix
make lint         # ruff check + format --check
make typecheck    # mypy on src/
make test         # pytest
make cov          # pytest with coverage HTML report
```

The full suite runs in ~30 s with no external services (MLflow / boto3 / Slack
are mocked at the boundary).

---

## Keywords

MLOps · CI/CD · Model Drift Detection · Data Drift · Automated Retraining ·
GitHub Actions · DVC · MLflow · Weights & Biases · Shadow Deployment · Canary
Deployment · Blue-Green Deployment · Champion-Challenger · SageMaker · Vertex
AI · PSI · KS-Test · Jensen-Shannon Divergence · Model Evaluation · Experiment
Tracking · Model Registry · Evidently AI · Rolling Deployment · Model
Monitoring · Pipeline Automation · Hyperparameter Tracking · Calibration ·
Slice-based Evaluation · Prometheus · Grafana

---

## License

MIT — see [`LICENSE`](LICENSE).
