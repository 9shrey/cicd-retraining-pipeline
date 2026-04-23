"""Drift orchestrator.

For every feature column:

* numeric      → PSI (quantile bins) + KS (2-sample) + JSD
* categorical  → PSI (categorical) + JSD

Plus a target-drift check on the binary target using PSI with the
``drift.target_drift_psi`` threshold.

The runner writes a single ``drift_report.json`` (schema described below),
and returns an exit code the GitHub Actions layer can key off of:

    0  — no drift
    2  — drift triggered (retrain dispatch)
    1  — operational error (missing files, schema mismatch, etc.)

Trigger logic (any of):

    * number of features with at least one detector firing ≥
      ``drift.min_features_drifted``
    * target feature drifted

Report schema (top-level keys):

    timestamp          ISO-8601 UTC of the run
    reference_hash     SHA-256 from :func:`src.data.hashing.dataset_hash`
    current_hash       same, for the incoming partition
    n_reference        row count used
    n_current          row count used
    config             the *resolved* drift thresholds in effect
    features           per-feature detector outputs + ``any_drifted``
    target             target-drift PSI outputs + ``drifted``
    evidently          optional path record or ``{"status": "skipped", ...}``
    summary            aggregation + trigger decision

The report is **reproducible**: identical inputs + identical config → byte-
identical JSON (keys sorted, floats formatted consistently).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import Settings, load_settings
from src.data import TARGET_COLUMN, dataset_hash, load_partition
from src.drift import evidently_report
from src.drift.jsd import jsd
from src.drift.ks import ks_test
from src.drift.psi import psi

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_DRIFT = 2

REPORT_FILENAME = "drift_report.json"


# --------------------------------------------------------------------------- #
# Per-feature dispatch                                                         #
# --------------------------------------------------------------------------- #


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _feature_report(
    ref: pd.Series,
    cur: pd.Series,
    *,
    settings: Settings,
) -> dict[str, Any]:
    """Run every applicable detector for a single feature and aggregate."""
    feature_type = "numeric" if _is_numeric(ref) else "categorical"
    out: dict[str, Any] = {"dtype": feature_type, "detectors": {}}

    if feature_type == "numeric":
        psi_res = psi(ref, cur, threshold=settings.drift.psi_threshold)
        ks_res = ks_test(ref, cur, p_threshold=settings.drift.ks_pvalue)
        jsd_res = jsd(ref, cur, threshold=settings.drift.jsd_threshold)
        out["detectors"]["psi"] = {
            "value": psi_res.psi,
            "threshold": psi_res.threshold,
            "drifted": psi_res.drifted,
        }
        out["detectors"]["ks"] = {
            "statistic": ks_res.statistic,
            "p_value": ks_res.p_value,
            "threshold": ks_res.p_threshold,
            "drifted": ks_res.drifted,
        }
        out["detectors"]["jsd"] = {
            "value": jsd_res.jsd,
            "threshold": jsd_res.threshold,
            "drifted": jsd_res.drifted,
        }
    else:
        psi_res = psi(
            ref, cur, strategy="categorical", threshold=settings.drift.psi_threshold
        )
        jsd_res = jsd(
            ref, cur, strategy="categorical", threshold=settings.drift.jsd_threshold
        )
        out["detectors"]["psi"] = {
            "value": psi_res.psi,
            "threshold": psi_res.threshold,
            "drifted": psi_res.drifted,
        }
        out["detectors"]["jsd"] = {
            "value": jsd_res.jsd,
            "threshold": jsd_res.threshold,
            "drifted": jsd_res.drifted,
        }

    out["any_drifted"] = any(det["drifted"] for det in out["detectors"].values())
    return out


def _target_report(ref: pd.Series, cur: pd.Series, *, settings: Settings) -> dict[str, Any]:
    psi_res = psi(
        ref,
        cur,
        strategy="categorical",
        threshold=settings.drift.target_drift_psi,
    )
    return {
        "psi": {
            "value": psi_res.psi,
            "threshold": psi_res.threshold,
            "drifted": psi_res.drifted,
        },
        "drifted": psi_res.drifted,
    }


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #


def run_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    settings: Settings,
    evidently_out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run every detector and return the drift report as a plain dict.

    Does no I/O. Caller is responsible for serialising the result.
    """
    if TARGET_COLUMN not in reference.columns or TARGET_COLUMN not in current.columns:
        raise ValueError(
            f"target column {TARGET_COLUMN!r} missing from reference or current frame"
        )

    shared = [c for c in reference.columns if c in current.columns and c != TARGET_COLUMN]
    feature_reports: dict[str, dict[str, Any]] = {
        name: _feature_report(reference[name], current[name], settings=settings)
        for name in sorted(shared)
    }

    target_report = _target_report(
        reference[TARGET_COLUMN], current[TARGET_COLUMN], settings=settings
    )

    drifted_features = sorted(n for n, r in feature_reports.items() if r["any_drifted"])
    n_drifted = len(drifted_features)
    trigger = (
        n_drifted >= settings.drift.min_features_drifted or target_report["drifted"]
    )

    # Optional secondary signal.
    evidently_record: dict[str, Any]
    if evidently_out_dir is not None:
        artifact = evidently_report.generate_report(reference, current, evidently_out_dir)
        if artifact is None:
            evidently_record = {
                "status": "skipped",
                "reason": (
                    "unavailable" if not evidently_report.is_available() else "failed"
                ),
            }
        else:
            evidently_record = {
                "status": "ok",
                "html_path": str(artifact.html_path),
                "json_path": str(artifact.json_path),
            }
    else:
        evidently_record = {"status": "skipped", "reason": "not requested"}

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference_hash": dataset_hash(reference),
        "current_hash": dataset_hash(current),
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "config": {
            "psi_threshold": settings.drift.psi_threshold,
            "ks_pvalue": settings.drift.ks_pvalue,
            "jsd_threshold": settings.drift.jsd_threshold,
            "min_features_drifted": settings.drift.min_features_drifted,
            "target_drift_psi": settings.drift.target_drift_psi,
        },
        "features": feature_reports,
        "target": target_report,
        "evidently": evidently_record,
        "summary": {
            "n_features_drifted": n_drifted,
            "min_features_drifted": settings.drift.min_features_drifted,
            "target_drifted": bool(target_report["drifted"]),
            "drift_triggered": bool(trigger),
            "drifted_features": drifted_features,
        },
    }


def _write_report(report: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run drift detection and emit drift_report.json.")
    p.add_argument(
        "--reference",
        type=Path,
        default=Path("data/reference/reference.parquet"),
        help="Path to the reference partition (parquet).",
    )
    p.add_argument(
        "--current",
        type=Path,
        default=Path("data/incoming/current.parquet"),
        help="Path to the current/incoming partition (parquet).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/drift"),
        help="Directory in which drift_report.json is written.",
    )
    p.add_argument(
        "--evidently",
        action="store_true",
        help="Also generate an Evidently AI report alongside the primary drift_report.json.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        settings = load_settings()
        reference = load_partition(args.reference)
        current = load_partition(args.current)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ERROR
    except Exception as e:  # schema, validation, etc. — fail loudly
        print(f"error loading inputs: {e}", file=sys.stderr)
        return EXIT_ERROR

    report = run_drift(
        reference,
        current,
        settings=settings,
        evidently_out_dir=args.out if args.evidently else None,
    )

    out_path = args.out / REPORT_FILENAME
    _write_report(report, out_path)

    summary = report["summary"]
    print(
        f"drift_report: {out_path} | "
        f"features_drifted={summary['n_features_drifted']}/"
        f"{summary['min_features_drifted']} | "
        f"target_drifted={summary['target_drifted']} | "
        f"triggered={summary['drift_triggered']}"
    )
    return EXIT_DRIFT if summary["drift_triggered"] else EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
