"""ASGI correlation ID propagation and structured JSON access logging (`M2-03`).

Implemented as a pure ASGI middleware (rather than ``BaseHTTPMiddleware``) so:
- ``X-Correlation-ID`` is accepted or generated once per HTTP request, bound to
  :mod:`common.correlation` across sync thread-pool endpoints, async handlers,
  and exception handlers, and echoed on every response (including 500s).
- Every HTTP request emits a single structured JSON ``http_access`` log line
  containing ``method``, ``path``, ``status``, ``duration_ms``, and
  ``correlation_id``.
- Unexpected unhandled exceptions are logged with the active correlation ID and
  converted into a safe, uniform 500 :class:`~flight_ml.presentation.schemas.ErrorResponse`
  without leaking stack traces or secrets.
"""

from __future__ import annotations

import time

from fastapi import status
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from common.correlation import (
    CORRELATION_ID_HEADER,
    generate_correlation_id,
    reset_correlation_id,
    set_correlation_id,
)
from common.logging import StructuredLogger
from flight_ml.presentation.errors import (
    INTERNAL_SERVER_ERROR_CODE,
    build_error_response,
)

_CORRELATION_HEADER_BYTES: bytes = CORRELATION_ID_HEADER.lower().encode("ascii")
_MAX_CORRELATION_ID_LENGTH: int = 128


def _extract_or_generate_correlation_id(scope: Scope) -> str:
    """Read and sanitize ``X-Correlation-ID`` from ASGI headers or generate a UUIDv4."""
    raw_headers = scope.get("headers", ())
    for key, value in raw_headers:
        if key.lower() == _CORRELATION_HEADER_BYTES:
            decoded: str = bytes(value).decode("latin-1").strip()
            if (
                decoded
                and len(decoded) <= _MAX_CORRELATION_ID_LENGTH
                and "\r" not in decoded
                and "\n" not in decoded
            ):
                return decoded
            break
    return generate_correlation_id()


class CorrelationAndAccessLogMiddleware:
    """Pure ASGI middleware for ``X-Correlation-ID`` propagation and JSON access logs."""

    def __init__(self, app: ASGIApp, *, logger: StructuredLogger) -> None:
        self._app = app
        self._logger = logger

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        correlation_id = _extract_or_generate_correlation_id(scope)
        token = set_correlation_id(correlation_id)

        state = scope.setdefault("state", {})
        if isinstance(state, dict):
            state["correlation_id"] = correlation_id

        method = str(scope.get("method", "UNKNOWN"))
        path = str(scope.get("path", ""))
        start_ns = time.perf_counter_ns()
        status_code: int | None = None
        response_started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message["status"])
                headers = MutableHeaders(scope=message)
                headers[CORRELATION_ID_HEADER] = correlation_id
            await send(message)

        try:
            await self._app(scope, receive, send_wrapper)
        except Exception as exc:
            self._logger.error(
                "unhandled_exception",
                correlation_id=correlation_id,
                exc_info=exc,
                error_code=INTERNAL_SERVER_ERROR_CODE,
                error_type=type(exc).__name__,
                method=method,
                path=path,
            )
            if response_started:
                raise
            response = build_error_response(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                code=INTERNAL_SERVER_ERROR_CODE,
                message="An unexpected internal server error occurred.",
                correlation_id=correlation_id,
            )
            await response(scope, receive, send_wrapper)
        finally:
            duration_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)
            self._logger.info(
                "http_access",
                correlation_id=correlation_id,
                method=method,
                path=path,
                status=status_code if status_code is not None else 500,
                duration_ms=duration_ms,
            )
            reset_correlation_id(token)
