"""Tiny HTTP transport wrapper used by alerting clients.

Why a wrapper?
- Tests can inject a stub callable without monkey-patching ``httpx``.
- Production gets a single retry/backoff/timeout policy.
- ``dry_run=True`` returns the request without sending — invaluable for CI
  smoke tests where you want to verify payload shape but not page on-call.

The wrapper is intentionally minimal. Anything fancier (circuit breakers,
queueing) belongs in a dedicated client.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import httpx

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class HTTPRequest:
    """Description of an HTTP request."""

    url: str
    method: str = "POST"
    headers: Mapping[str, str] = field(default_factory=dict)
    json_body: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class HTTPResponse:
    """Result of sending an :class:`HTTPRequest`."""

    status_code: int
    body: str = ""
    sent: bool = True
    request: HTTPRequest | None = None


SendFn = Callable[[HTTPRequest], HTTPResponse]


def _default_send(request: HTTPRequest, *, timeout: float) -> HTTPResponse:
    response = httpx.request(
        method=request.method,
        url=request.url,
        headers=dict(request.headers),
        json=dict(request.json_body) if request.json_body is not None else None,
        timeout=timeout,
    )
    return HTTPResponse(
        status_code=response.status_code,
        body=response.text,
        request=request,
    )


class HTTPTransport:
    """HTTP client with bounded retries and dry-run support."""

    def __init__(
        self,
        *,
        timeout: float = 5.0,
        max_attempts: int = 3,
        backoff_seconds: float = 0.25,
        dry_run: bool = False,
        send: SendFn | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if timeout <= 0:
            raise ValueError("timeout must be > 0")
        self._timeout = float(timeout)
        self._max_attempts = int(max_attempts)
        self._backoff = float(backoff_seconds)
        self._dry_run = bool(dry_run)
        self._send: SendFn = send or (lambda req: _default_send(req, timeout=self._timeout))
        self._sleep = sleep

    @property
    def dry_run(self) -> bool:
        return self._dry_run

    def post_json(
        self, url: str, payload: Mapping[str, Any], headers: Mapping[str, str] | None = None
    ) -> HTTPResponse:
        request = HTTPRequest(
            url=url,
            method="POST",
            headers=dict(headers or {"Content-Type": "application/json"}),
            json_body=dict(payload),
        )
        if self._dry_run:
            _LOG.info(
                "dry_run=true; not sending alert: url=%s payload=%s",
                url,
                json.dumps(payload, sort_keys=True),
            )
            return HTTPResponse(
                status_code=0, body="dry-run", sent=False, request=request
            )

        last_exc: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                resp = self._send(request)
            except Exception as exc:
                last_exc = exc
                _LOG.warning(
                    "alert send raised on attempt %d/%d: %s",
                    attempt,
                    self._max_attempts,
                    exc,
                )
            else:
                if 200 <= resp.status_code < 300:
                    return resp
                _LOG.warning(
                    "alert send returned status=%d on attempt %d/%d",
                    resp.status_code,
                    attempt,
                    self._max_attempts,
                )
                last_exc = None
                last_resp: HTTPResponse | None = resp

            if attempt < self._max_attempts:
                self._sleep(self._backoff * attempt)

        # Exhausted retries.
        if last_exc is not None:
            raise last_exc
        return last_resp  # type: ignore[return-value]
