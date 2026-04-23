# ADR 0001 — Drift detection: PSI + KS + JSD + Evidently

* **Status:** Accepted
* **Date:** 2026-04-22
* **Deciders:** MLOps team
* **Supersedes:** —

## Context

The pipeline must trigger retraining only when input distribution changes
materially enough to harm production model quality. A naive single-method
detector either over-fires (cron-flapping retrains) or misses real drift
(model rots silently). Each statistical test catches a different failure
mode:

* **PSI** — distributional shift on binned data; stable, interpretable
  thresholds (`<0.1` no shift, `0.1-0.2` minor, `>0.2` significant).
* **KS-test** — non-parametric, sensitive to shape changes a histogram
  may smear out; gives a p-value rather than a magnitude.
* **Jensen-Shannon divergence** — bounded `[0,1]`, symmetric, well-behaved
  on categorical features where KS is undefined.
* **Evidently AI** — secondary, human-readable HTML report for incident
  review (not a gate signal).

## Decision

Compute **PSI, KS, and JSD per feature** in [`src/drift/`](../../src/drift/),
plus a target-drift PSI on the label. Trigger retraining when at least
`drift.min_features_drifted` features cross *any* of their thresholds
(`drift.psi_threshold`, `drift.ks_pvalue`, `drift.jsd_threshold`). Generate
the Evidently report as an attached artifact, not a gate.

The runner ([`src/drift/runner.py`](../../src/drift/runner.py)) writes
`drift_report.json` and exits `2` on trigger so GitHub Actions can fan out
via `repository_dispatch`.

## Consequences

* **Positive** — multi-signal voting reduces false positives; per-feature
  output makes triage trivial; thresholds live in `params.yaml` and can be
  tuned without code change.
* **Negative** — three computations per batch (still milliseconds at our
  scale); operators must understand which signal fired.
* **Neutral** — Evidently adds a heavyweight dependency, but only in the
  drift workflow.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| PSI only | Misses shape changes that preserve bin counts. |
| KS only | Undefined for categorical features; p-value alone gives no magnitude. |
| Evidently as gate | Opaque scoring, harder to reason about thresholds, version churn. |
| Adversarial validation classifier | Strong signal but hard to interpret per-feature; deferred to v2. |
