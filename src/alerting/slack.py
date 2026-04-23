"""Slack webhook alerter.

The webhook URL is read from an environment variable (default
``SLACK_WEBHOOK_URL``) at call time so secrets never live in code or
container images. When the variable is unset, :meth:`SlackAlerter.send`
returns a "skipped" response — the absence of a webhook is not an error
condition (e.g. local dev, ephemeral CI).
"""

from __future__ import annotations

import logging
import os
from typing import Mapping

from src.alerting.transport import HTTPResponse, HTTPTransport

_LOG = logging.getLogger(__name__)

DEFAULT_WEBHOOK_ENV = "SLACK_WEBHOOK_URL"


class SlackAlerter:
    """Post a structured message to a Slack incoming webhook."""

    def __init__(
        self,
        *,
        transport: HTTPTransport | None = None,
        webhook_env: str = DEFAULT_WEBHOOK_ENV,
    ) -> None:
        self._transport = transport or HTTPTransport()
        self._webhook_env = webhook_env

    def send(
        self,
        title: str,
        *,
        severity: str,
        fields: Mapping[str, str] | None = None,
        runbook_url: str | None = None,
    ) -> HTTPResponse:
        webhook = os.environ.get(self._webhook_env)
        if not webhook:
            _LOG.info(
                "slack webhook env %s is unset; skipping alert %r",
                self._webhook_env,
                title,
            )
            return HTTPResponse(
                status_code=0,
                body=f"missing env {self._webhook_env}",
                sent=False,
            )

        payload = _build_payload(
            title=title,
            severity=severity,
            fields=dict(fields or {}),
            runbook_url=runbook_url,
        )
        return self._transport.post_json(webhook, payload)


# --------------------------------------------------------------------------- #
# Payload                                                                      #
# --------------------------------------------------------------------------- #


_SEVERITY_EMOJI = {
    "info": ":information_source:",
    "warning": ":warning:",
    "critical": ":rotating_light:",
}


def _build_payload(
    *,
    title: str,
    severity: str,
    fields: Mapping[str, str],
    runbook_url: str | None,
) -> dict:
    emoji = _SEVERITY_EMOJI.get(severity.lower(), ":bell:")
    blocks: list[dict] = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": f"{emoji} {title}"},
        }
    ]
    if fields:
        blocks.append(
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*{k}*\n{v}"}
                    for k, v in sorted(fields.items())
                ],
            }
        )
    if runbook_url:
        blocks.append(
            {
                "type": "actions",
                "elements": [
                    {
                        "type": "button",
                        "text": {"type": "plain_text", "text": "Runbook"},
                        "url": runbook_url,
                    }
                ],
            }
        )
    return {"text": title, "blocks": blocks}

