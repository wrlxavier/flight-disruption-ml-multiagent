"""Request-scoped correlation ID propagation across services.

Uses ``contextvars`` so correlation IDs propagate safely across synchronous
code, thread pools, and ``asyncio`` tasks in FastAPI, FastMCP, and LangGraph.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token

CORRELATION_ID_HEADER = "X-Correlation-ID"

_correlation_id_var: ContextVar[str | None] = ContextVar("correlation_id", default=None)


def generate_correlation_id() -> str:
    """Generate a new UUIDv4 correlation identifier."""
    return str(uuid.uuid4())


def get_correlation_id() -> str | None:
    """Return the active correlation ID for the current execution context."""
    return _correlation_id_var.get()


def set_correlation_id(correlation_id: str | None) -> Token[str | None]:
    """Bind a correlation ID to the current execution context."""
    cleaned = correlation_id.strip() if correlation_id is not None else None
    return _correlation_id_var.set(cleaned or None)


def reset_correlation_id(token: Token[str | None]) -> None:
    """Restore the previous correlation ID using the token from ``set_correlation_id``."""
    _correlation_id_var.reset(token)


@contextmanager
def correlation_id_context(correlation_id: str | None = None) -> Iterator[str]:
    """Context manager binding a correlation ID (or generating one if omitted)."""
    resolved = (
        correlation_id.strip()
        if correlation_id is not None and correlation_id.strip()
        else generate_correlation_id()
    )
    token = _correlation_id_var.set(resolved)
    try:
        yield resolved
    finally:
        _correlation_id_var.reset(token)
