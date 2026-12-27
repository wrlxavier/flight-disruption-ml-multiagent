"""Shared structured JSON logging with correlation ID and secret redaction.

Usable by all three services (``ml-api``, ``mcp-bridge``, and
``agent-orchestrator``) using only the Python standard library so Clean
Architecture and M0-03 package boundaries are never crossed.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import IO, Any

from common.correlation import get_correlation_id
from common.settings import (
    REDACTED,
    LogLevel,
    SecretValue,
    get_registered_secrets,
)

# Field key fragments whose values are unconditionally redacted in structured logs.
_SENSITIVE_KEY_PATTERN = re.compile(
    r"(?:api[_-]?key|secret|token|password|passwd|authorization|credential|private[_-]?key|access[_-]?key)",
    re.IGNORECASE,
)

# Common inline credential shapes (e.g., Bearer tokens or key=value pairs).
_BEARER_PATTERN = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]+", re.IGNORECASE)

# Standard LogRecord attributes that should not be copied into extra fields.
_STANDARD_LOG_RECORD_ATTRS: frozenset[str] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
        # Structured fields managed explicitly by JsonLogFormatter:
        "service",
        "event",
        "correlation_id",
        "structured_fields",
    }
)


def _scrub_string(text: str, extra_secrets: tuple[str, ...]) -> str:
    """Remove any registered or explicit secret substrings and Bearer tokens."""
    cleaned = _BEARER_PATTERN.sub(rf"\1{REDACTED}", text)
    secrets_to_scrub = tuple(
        sorted(
            {s for s in (*get_registered_secrets(), *extra_secrets) if s},
            key=len,
            reverse=True,
        )
    )
    for secret in secrets_to_scrub:
        if secret in cleaned:
            cleaned = cleaned.replace(secret, REDACTED)
    return cleaned


def _sanitize_value(value: Any, extra_secrets: tuple[str, ...]) -> Any:
    """Recursively convert values into JSON-safe structures while redacting secrets."""
    if isinstance(value, SecretValue):
        return REDACTED
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, StrEnum):
        return _scrub_string(value.value, extra_secrets)
    if isinstance(value, Path):
        return _scrub_string(str(value), extra_secrets)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, str):
        return _scrub_string(value, extra_secrets)
    if isinstance(value, Mapping):
        sanitized_dict: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _SENSITIVE_KEY_PATTERN.search(key_str):
                sanitized_dict[key_str] = REDACTED
            else:
                sanitized_dict[key_str] = _sanitize_value(v, extra_secrets)
        return sanitized_dict
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_sanitize_value(item, extra_secrets) for item in value]
    return _scrub_string(str(value), extra_secrets)


class JsonLogFormatter(logging.Formatter):
    """Formats every log record as a single JSON line with required metadata."""

    def __init__(
        self,
        *,
        service: str,
        secrets: Iterable[str] = (),
    ) -> None:
        super().__init__()
        cleaned_service = service.strip()
        if not cleaned_service:
            raise ValueError("Logger service name must be non-empty.")
        self._service = cleaned_service
        self._extra_secrets = tuple(s for s in (item.strip() for item in secrets) if s)

    def format(self, record: logging.LogRecord) -> str:
        timestamp = (
            datetime.fromtimestamp(record.created, tz=UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )
        service = getattr(record, "service", None) or self._service
        raw_event = getattr(record, "event", None)
        event_text = str(raw_event) if raw_event is not None else record.getMessage()
        correlation_id = getattr(record, "correlation_id", None)
        if correlation_id is None:
            correlation_id = get_correlation_id()

        payload: dict[str, Any] = {
            "timestamp": timestamp,
            "level": record.levelname,
            "service": _scrub_string(str(service), self._extra_secrets),
            "event": _scrub_string(event_text, self._extra_secrets),
            "correlation_id": (
                _scrub_string(str(correlation_id), self._extra_secrets)
                if correlation_id is not None
                else None
            ),
        }

        structured_fields = getattr(record, "structured_fields", None)
        if isinstance(structured_fields, Mapping):
            sanitized_fields = _sanitize_value(structured_fields, self._extra_secrets)
            for key, val in sanitized_fields.items():
                if key not in payload:
                    payload[key] = val

        for attr_name, attr_val in record.__dict__.items():
            if attr_name in _STANDARD_LOG_RECORD_ATTRS or attr_name.startswith("_"):
                continue
            if attr_name in payload:
                continue
            if _SENSITIVE_KEY_PATTERN.search(attr_name):
                payload[attr_name] = REDACTED
            else:
                payload[attr_name] = _sanitize_value(attr_val, self._extra_secrets)

        if record.exc_info:
            formatted_exc = self.formatException(record.exc_info)
            payload["exception"] = _scrub_string(formatted_exc, self._extra_secrets)

        return json.dumps(payload, sort_keys=True, ensure_ascii=False)


class StructuredLogger:
    """Thin typed wrapper emitting structured JSON events with correlation IDs."""

    def __init__(self, logger: logging.Logger, *, service: str) -> None:
        self._logger = logger
        self._service = service

    @property
    def service(self) -> str:
        return self._service

    @property
    def raw_logger(self) -> logging.Logger:
        return self._logger

    def log(
        self,
        level: int,
        event: str,
        *,
        correlation_id: str | None = None,
        exc_info: Any = None,
        **fields: Any,
    ) -> None:
        """Emit a structured JSON log record at the requested numeric level."""
        self._logger.log(
            level,
            event,
            exc_info=exc_info,
            extra={
                "service": self._service,
                "event": event,
                "correlation_id": correlation_id,
                "structured_fields": fields,
            },
        )

    def debug(
        self,
        event: str,
        *,
        correlation_id: str | None = None,
        **fields: Any,
    ) -> None:
        self.log(logging.DEBUG, event, correlation_id=correlation_id, **fields)

    def info(
        self,
        event: str,
        *,
        correlation_id: str | None = None,
        **fields: Any,
    ) -> None:
        self.log(logging.INFO, event, correlation_id=correlation_id, **fields)

    def warning(
        self,
        event: str,
        *,
        correlation_id: str | None = None,
        **fields: Any,
    ) -> None:
        self.log(logging.WARNING, event, correlation_id=correlation_id, **fields)

    def error(
        self,
        event: str,
        *,
        correlation_id: str | None = None,
        exc_info: Any = None,
        **fields: Any,
    ) -> None:
        self.log(
            logging.ERROR,
            event,
            correlation_id=correlation_id,
            exc_info=exc_info,
            **fields,
        )

    def critical(
        self,
        event: str,
        *,
        correlation_id: str | None = None,
        exc_info: Any = None,
        **fields: Any,
    ) -> None:
        self.log(
            logging.CRITICAL,
            event,
            correlation_id=correlation_id,
            exc_info=exc_info,
            **fields,
        )


def _resolve_level(level: LogLevel | str | int) -> int:
    if isinstance(level, int):
        return level
    name = level.value if isinstance(level, LogLevel) else level.strip().upper()
    resolved = logging.getLevelName(name)
    if not isinstance(resolved, int):
        raise ValueError(f"Unsupported log level: {level!r}")
    return resolved


def configure_logging(
    *,
    service: str,
    level: LogLevel | str | int = LogLevel.INFO,
    stream: IO[str] | None = None,
    logger_name: str | None = None,
    secrets: Iterable[str] = (),
) -> StructuredLogger:
    """Configure and return a ``StructuredLogger`` emitting JSON lines."""
    target_name = logger_name or f"flight_disruption.{service}"
    logger = logging.getLogger(target_name)
    logger.setLevel(_resolve_level(level))
    logger.propagate = False

    # Replace existing handlers so repeated startup calls never duplicate output.
    logger.handlers.clear()
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(JsonLogFormatter(service=service, secrets=secrets))
    logger.addHandler(handler)

    return StructuredLogger(logger, service=service)
