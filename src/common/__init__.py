"""Shared cross-cutting utilities across all services.

Responsibility:
    Structured JSON logging, typed fail-fast configuration, and request
    correlation ID propagation usable by Layer 1 (infrastructure/presentation),
    Layer 2 (mcp_bridge), and Layer 3 (agentic_orchestrator) without crossing
    M0-03 architectural boundaries.
"""

from __future__ import annotations

from common.correlation import (
    CORRELATION_ID_HEADER,
    correlation_id_context,
    generate_correlation_id,
    get_correlation_id,
    reset_correlation_id,
    set_correlation_id,
)
from common.logging import JsonLogFormatter, StructuredLogger, configure_logging
from common.settings import (
    REDACTED,
    ExecutionMode,
    LogLevel,
    SecretValue,
    Settings,
    SettingsError,
    load_settings,
    parse_dotenv_file,
)

__all__ = [
    "CORRELATION_ID_HEADER",
    "REDACTED",
    "ExecutionMode",
    "JsonLogFormatter",
    "LogLevel",
    "SecretValue",
    "Settings",
    "SettingsError",
    "StructuredLogger",
    "configure_logging",
    "correlation_id_context",
    "generate_correlation_id",
    "get_correlation_id",
    "load_settings",
    "parse_dotenv_file",
    "reset_correlation_id",
    "set_correlation_id",
]
