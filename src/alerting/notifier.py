"""Alert routing: severity → channel.

The :class:`Notifier` decides who gets paged for what:

- ``info``     → Slack only.
- ``warning``  → Slack only.
- ``critical`` → Slack *and* PagerDuty (paging on-call).

Both clients no-op when their secrets aren't configured, so the same code
path is safe to run in CI, dev, and production. ``Notifier`` returns a
:class:`NotifyResult` per channel so callers can audit what actually fired.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping

from src.alerting.pagerduty import PDSeverity, PagerDutyAlerter
from src.alerting.slack import SlackAlerter
from src.alerting.transport import HTTPResponse

Severity = Literal["info", "warning", "critical"]

# severity → (slack?, pagerduty?, pagerduty_severity)
_ROUTING: dict[Severity, tuple[bool, bool, PDSeverity]] = {
    "info": (True, False, "info"),
    "warning": (True, False, "warning"),
    "critical": (True, True, "critical"),
}


@dataclass(frozen=True, slots=True)
class NotifyResult:
    """Per-channel send outcomes for a single notification."""

    slack: HTTPResponse | None = None
    pagerduty: HTTPResponse | None = None
    skipped: tuple[str, ...] = field(default_factory=tuple)


class Notifier:
    """Route a single event to the channels appropriate for its severity."""

    def __init__(
        self,
        *,
        slack: SlackAlerter | None = None,
        pagerduty: PagerDutyAlerter | None = None,
        source: str = "mlops-pipeline",
    ) -> None:
        self._slack = slack or SlackAlerter()
        self._pagerduty = pagerduty or PagerDutyAlerter()
        self._source = source

    def notify(
        self,
        *,
        title: str,
        severity: Severity,
        dedup_key: str,
        fields: Mapping[str, str] | None = None,
        runbook_url: str | None = None,
    ) -> NotifyResult:
        if severity not in _ROUTING:
            raise ValueError(f"unknown severity: {severity!r}")

        send_slack, send_pd, pd_sev = _ROUTING[severity]
        skipped: list[str] = []

        slack_resp: HTTPResponse | None = None
        if send_slack:
            slack_resp = self._slack.send(
                title,
                severity=severity,
                fields=fields,
                runbook_url=runbook_url,
            )
        else:
            skipped.append("slack")

        pagerduty_resp: HTTPResponse | None = None
        if send_pd:
            pagerduty_resp = self._pagerduty.trigger(
                summary=title,
                severity=pd_sev,
                source=self._source,
                dedup_key=dedup_key,
                custom_details=fields,
            )
        else:
            skipped.append("pagerduty")

        return NotifyResult(
            slack=slack_resp,
            pagerduty=pagerduty_resp,
            skipped=tuple(skipped),
        )

    def resolve(self, *, dedup_key: str) -> HTTPResponse:
        """Auto-resolve an open PagerDuty incident by dedup key."""
        return self._pagerduty.resolve(dedup_key=dedup_key)
