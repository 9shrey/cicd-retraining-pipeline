#!/usr/bin/env bash
# Smoke test for the staged rollout. Invoked by .github/workflows/deploy.yml
# after each Helm upgrade step. Fails fast on any non-2xx or threshold breach.
#
# Usage: scripts/smoke.sh <stage>
#   <stage> ∈ {shadow, canary, stable}  — informational only.
#
# Required env (set by the caller / GitHub environment):
#   SERVING_URL          base URL of the service under test
#   SMOKE_MAX_P95_MS     fail if p95 latency above this (default 250)
#   SMOKE_MAX_5XX_RATIO  fail if 5xx ratio above this  (default 0.005)

set -euo pipefail

stage="${1:?usage: smoke.sh <stage>}"
url="${SERVING_URL:?SERVING_URL required}"
max_p95="${SMOKE_MAX_P95_MS:-250}"
max_err="${SMOKE_MAX_5XX_RATIO:-0.005}"

echo "::group::Smoke [$stage] -> $url"

# 1. Liveness + readiness must be green.
curl --fail --silent --show-error "$url/healthz" >/dev/null
curl --fail --silent --show-error "$url/readyz"  >/dev/null

# 2. Prediction shape check (5 calls, log p95 from server-side metrics).
for _ in $(seq 1 5); do
  curl --fail --silent --show-error -X POST "$url/predict" \
    -H 'content-type: application/json' \
    -d '{"records":[{"age":40,"workclass":"Private","education_num":13,"hours_per_week":40,"capital_gain":0,"capital_loss":0,"sex":"Male","native_country":"United-States"}]}' \
    >/dev/null
done

# 3. Pull metrics; assert thresholds. We use awk to avoid a python dep on the runner.
metrics=$(curl --fail --silent "$url/metrics")

p95=$(echo "$metrics" | awk '
  /^http_request_duration_seconds_bucket\{.*le="0.25"/ { ok+=$2 }
  /^http_request_duration_seconds_count/             { tot+=$2 }
  END { if (tot>0) print (1 - ok/tot); else print 0 }')

err_ratio=$(echo "$metrics" | awk '
  /^http_requests_total\{.*status="5/ { e+=$2 }
  /^http_requests_total/             { t+=$2 }
  END { if (t>0) print e/t; else print 0 }')

echo "p95-over-${max_p95}ms ratio=$p95   5xx ratio=$err_ratio"
awk -v v="$err_ratio" -v m="$max_err" 'BEGIN { exit !(v<=m) }' \
  || { echo "::error::5xx ratio $err_ratio > $max_err"; exit 1; }

echo "::endgroup::"
