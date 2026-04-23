"""Evidently AI drift report — optional *secondary* signal.

Per the project contract, Evidently augments (but does not gate) the decision
made by the primary detectors (PSI / KS / JSD) implemented in this package.
If Evidently is not installed, this module degrades gracefully: the runner
still writes its own drift report, and the pipeline still works.

Public surface
--------------
- :func:`is_available` — returns ``True`` iff Evidently can be imported.
- :func:`generate_report` — writes ``evidently_report.html`` and
  ``evidently_report.json`` into ``out_dir``; returns an :class:`EvidentlyArtifact`
  on success or ``None`` with a reason attached to the caller's log stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class EvidentlyArtifact:
    """Paths to the two files Evidently wrote."""

    html_path: Path
    json_path: Path


def is_available() -> bool:
    """Return ``True`` iff the Evidently package is importable."""
    try:
        import evidently  # noqa: F401

        return True
    except Exception:
        return False


def generate_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    out_dir: Path | str,
) -> EvidentlyArtifact | None:
    """Build a DataDriftPreset report and persist HTML + JSON artifacts.

    Returns ``None`` when Evidently is unavailable or the report fails to
    build — never raises, because this is a secondary signal and must not
    break the primary drift pipeline.
    """
    try:
        # Import locally so callers who don't care about Evidently don't pay the
        # import cost, and CI environments without the package still work.
        from evidently.report import Report  # type: ignore[import-not-found]
        from evidently.metric_preset import DataDriftPreset  # type: ignore[import-not-found]
    except Exception:
        return None

    try:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        html_path = out / "evidently_report.html"
        json_path = out / "evidently_report.json"

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference, current_data=current)
        report.save_html(str(html_path))
        # ``save_json`` renders the underlying dict to disk.
        with json_path.open("w", encoding="utf-8") as fh:
            fh.write(report.json())
        return EvidentlyArtifact(html_path=html_path, json_path=json_path)
    except Exception:
        return None
