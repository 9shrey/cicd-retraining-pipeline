"""ASGI middleware: request IDs and structured access logs.

Adds an ``X-Request-ID`` header on the way in (generating one if absent) and
echoes it on the way out, plus emits a structured log line per request with
status and latency. This is the minimum tracing affordance needed before
shadow / canary deployments are meaningful.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

REQUEST_ID_HEADER = "X-Request-ID"
_LOG = logging.getLogger("src.serving.access")


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Attach a stable request id and log basic access info."""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        request.state.request_id = request_id

        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            _LOG.exception(
                "request failed method=%s path=%s request_id=%s elapsed_ms=%.2f",
                request.method,
                request.url.path,
                request_id,
                elapsed_ms,
            )
            raise

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        response.headers[REQUEST_ID_HEADER] = request_id
        _LOG.info(
            "method=%s path=%s status=%d request_id=%s elapsed_ms=%.2f",
            request.method,
            request.url.path,
            response.status_code,
            request_id,
            elapsed_ms,
        )
        return response
