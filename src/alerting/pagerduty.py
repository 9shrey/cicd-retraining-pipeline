"""PagerDuty Events API v2 client.

Supports ``trigger`` and ``resolve`` actions only — those are the two we use
in the rollout pipeline (paging on a failed promotion / canary abort, then
auto-resolving when the next clean rollout passes). Routing key is read from
an env var so secrets stay out of code.
"""

from __future__ import annotations

import logging
import os
from typing import Literal, Mapping

from src.alerting.transport import HTTPResponse, HTTPTransport

_LOG = logging.getLogger(__name__)

EVENTS_V2_URL = "https://events.pagerduty.com/v2/enqueue"
DEFAULT_ROUTING_KEY_ENV = "PAGERDUTY_ROUTING_KEY"

PDSeverity = Literal["info", "warning", "error", "critical"]


class PagerDutyAlerter:
    """Trigger / resolve incidents via the Events API v2."""

    def __init__(
        self,
        *,
        transport: HTTPTransport | None = None,
        routing_key_env: str = DEFAULT_ROUTING_KEY_ENV,
        url: str = EVENTS_V2_URL,
    ) -> None:
        self._transport = transport or HTTPTransport()
        self._routing_key_env = routing_key_env
        self._url = url

    # ----- public API ---------------------------------------------------- #

    def trigger(
        self,
        *,
        summary: str,
        severity: PDSeverity,
        source: str,
        dedup_key: str,
        custom_details: Mapping[str, str] | None = None,
    ) -> HTTPResponse:
        return self._enqueue(
            action="trigger",
            dedup_key=dedup_key,
            payload={
                "summary": summary,
                "severity": severity,
                "source": source,
                "custom_details": dict(custom_details or {}),
            },
        )

    def resolve(self, *, dedup_key: str) -> HTTPResponse:
        return self._enqueue(action="resolve", dedup_key=dedup_key, payload=None)

    # ----- internals ----------------------------------------------------- #

    def _enqueue(
        self,
        *,
        action: Literal["trigger", "resolve"],
        dedup_key: str,
        payload: Mapping[str, object] | None,
    ) -> HTTPResponse:
        routing_key = os.environ.get(self._routing_key_env)
        if not routing_key:
            _LOG.info(
                "pagerduty routing-key env %s unset; skipping action=%s",
                self._routing_key_env,
                action,
            )
            return HTTPResponse(
                status_code=0,
                body=f"missing env {self._routing_key_env}",
                sent=False,
            )

        body: dict[str, object] = {
            "routing_key": routing_key,
            "event_action": action,
            "dedup_key": dedup_key,
        }
        if payload is not None:
            body["payload"] = dict(payload)
        return self._transport.post_json(self._url, body)

