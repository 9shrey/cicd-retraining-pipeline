"""CLI: evaluate a trained model against a holdout partition.

Usage::

    python -m src.evaluation.run \
        --model artifacts/model/model.joblib \
        --holdout data/processed/holdout.parquet \
        --out artifacts/eval

Computes headline classification metrics, per-slice metrics on every
``data.protected_slices`` column, and applies the absolute promotion gates
from ``params.yaml``. Champion comparison is intentionally **not** wired
here — the DVC pipeline produces a champion-agnostic evaluation report;
the registry-aware promotion decision lives in
:mod:`src.promotion.champion_challenger` and is invoked by the
``evaluate-and-promote.yml`` GitHub Actions workflow.

Outputs ``eval_report.json`` under ``--out``. Exits 0 on success regardless
of gate result; downstream consumers branch on ``gate.passed``.
Exits 1 only on operational errors (missing files, malformed inputs).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config import load_settings
from src.data.loaders import load_partition
from src.data.schema import TARGET_COLUMN
from src.evaluation.gates import apply_gates
from src.evaluation.metrics import classification_metrics
from src.evaluation.slices import per_slice_metrics

REPORT_FILENAME = "eval_report.json"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained model on a holdout partition.")
    p.add_argument("--model", type=Path, required=True, help="Path to model.joblib")
    p.add_argument("--holdout", type=Path, required=True, help="Holdout parquet partition")
    p.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/eval"),
        help="Directory to write eval_report.json into.",
    )
    return p.parse_args(argv)


def _per_slice_aucs(per_slice: dict[str, dict[str, float | str | int]]) -> dict[str, float]:
    """Reduce per-slice metric dicts to ``{slice_value: auc}`` for finite-AUC slices."""
    out: dict[str, float] = {}
    for value, record in per_slice.items():
        if record.get("status") != "ok":
            continue
        auc = record.get("auc")
        if isinstance(auc, (int, float)) and np.isfinite(float(auc)):
            out[value] = float(auc)
    return out


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        settings = load_settings()
        if not args.model.exists():
            raise FileNotFoundError(f"model not found: {args.model}")
        pipeline = joblib.load(args.model)
        holdout = load_partition(args.holdout)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"error loading inputs: {exc}", file=sys.stderr)
        return 1

    if TARGET_COLUMN not in holdout.columns:
        print(f"error: holdout missing target column {TARGET_COLUMN!r}", file=sys.stderr)
        return 1

    y_true = holdout[TARGET_COLUMN].to_numpy()
    X = holdout.drop(columns=[TARGET_COLUMN])
    y_proba = pipeline.predict_proba(X)[:, 1]

    metrics = classification_metrics(y_true, y_proba)

    slice_report: dict[str, dict[str, dict[str, float | str | int]]] = {}
    combined_aucs: dict[str, float] = {}
    for col in settings.data.protected_slices:
        if col not in holdout.columns:
            continue
        per = per_slice_metrics(y_true, y_proba, holdout[col])
        slice_report[col] = per
        for value, auc in _per_slice_aucs(per).items():
            combined_aucs[f"{col}={value}"] = auc

    gate = apply_gates(
        metrics,
        settings.evaluation.gates,
        per_slice_aucs=combined_aucs or None,
    )

    report: dict[str, Any] = {
        "model_path": str(args.model),
        "holdout_path": str(args.holdout),
        "n_holdout": int(len(holdout)),
        "metrics": metrics,
        "per_slice": slice_report,
        "gate": {
            "passed": bool(gate.passed),
            "reasons": list(gate.reasons),
            "details": dict(gate.details),
        },
    }

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / REPORT_FILENAME
    out_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )

    summary = (
        f"eval_report: {out_path} | "
        f"auc={metrics.get('auc'):.4f} f1={metrics.get('f1'):.4f} "
        f"brier={metrics.get('brier'):.4f} ece={metrics.get('ece'):.4f} | "
        f"gate.passed={gate.passed}"
    )
    print(summary)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
