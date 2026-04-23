# Architecture Decision Records

One ADR per major decision. Numbering: `NNNN-short-slug.md` starting at 0001.

| #    | Title                                                                              | Status   |
| ---- | ---------------------------------------------------------------------------------- | -------- |
| 0001 | [Drift detection: PSI + KS + JSD + Evidently](0001-drift-detection-method.md)      | Accepted |
| 0002 | [Model registry: MLflow Model Registry](0002-model-registry-mlflow.md)             | Accepted |
| 0003 | [Rollout: shadow → canary → blue-green](0003-rollout-shadow-canary-bluegreen.md)   | Accepted |
| 0004 | [Compute backends: local + SageMaker, Vertex stub](0004-compute-backend-abstraction.md) | Accepted |
| 0005 | [Package manager: `uv` over `poetry`](0005-package-manager-uv.md)                  | Accepted |

## Format

Each ADR contains: **Status**, **Date**, **Deciders**, **Context**,
**Decision**, **Consequences** (positive / negative / neutral), and
**Alternatives considered**. Status transitions: `Proposed → Accepted →
Superseded by NNNN`. Never edit an Accepted ADR in place — supersede it.
