"""Unit tests for shared structured JSON logging, correlation IDs, and secret redaction."""

from __future__ import annotations

import io
import json
from datetime import datetime

import pytest

from common.correlation import (
    correlation_id_context,
    get_correlation_id,
    reset_correlation_id,
    set_correlation_id,
)
from common.logging import configure_logging
from common.settings import REDACTED, LogLevel, SecretValue, Settings, clear_registered_secrets


@pytest.fixture(autouse=True)
def _reset_secret_registry() -> None:
    clear_registered_secrets()


def _parse_single_log_line(stream: io.StringIO) -> dict[str, object]:
    raw = stream.getvalue().strip()
    lines = raw.splitlines()
    assert len(lines) == 1, f"Expected 1 JSON log line, got {len(lines)}: {raw!r}"
    parsed = json.loads(lines[0])
    assert isinstance(parsed, dict)
    return parsed


@pytest.mark.unit
@pytest.mark.parametrize("service", ["ml-api", "mcp-bridge", "agent-orchestrator"])
def test_json_logger_emits_required_fields_for_all_services(service: str) -> None:
    stream = io.StringIO()
    logger = configure_logging(service=service, level=LogLevel.INFO, stream=stream)

    with correlation_id_context("corr-abc-123") as active_cid:
        assert active_cid == "corr-abc-123"
        assert get_correlation_id() == "corr-abc-123"
        logger.info("service_ready", model_version="v3", latency_ms=4.2)

    assert get_correlation_id() is None

    record = _parse_single_log_line(stream)
    assert set(record.keys()) >= {"timestamp", "level", "service", "event", "correlation_id"}
    assert record["level"] == "INFO"
    assert record["service"] == service
    assert record["event"] == "service_ready"
    assert record["correlation_id"] == "corr-abc-123"
    assert record["model_version"] == "v3"
    assert record["latency_ms"] == 4.2

    # Verify timestamp is valid ISO-8601 UTC
    ts_str = str(record["timestamp"])
    assert ts_str.endswith("Z")
    datetime.fromisoformat(ts_str.replace("Z", "+00:00"))


@pytest.mark.unit
def test_correlation_id_auto_generation_and_manual_reset() -> None:
    assert get_correlation_id() is None

    with correlation_id_context() as generated:
        assert len(generated) == 36
        assert get_correlation_id() == generated

    assert get_correlation_id() is None

    token = set_correlation_id("manual-id-42")
    assert get_correlation_id() == "manual-id-42"
    reset_correlation_id(token)
    assert get_correlation_id() is None


@pytest.mark.unit
def test_secrets_never_appear_in_logs_under_any_field_message_or_exception() -> None:
    raw_secret = "sk-ultra-secret-token-774411"
    bearer_secret = "eyJhbGciOiJIUzI1NiJ9.payload.signature"

    # Loading settings registers the secret value automatically.
    settings = Settings.from_env(
        {
            "DATA_RAW_DIR": "data/raw",
            "DATA_INTERIM_DIR": "data/interim",
            "DATA_PROCESSED_DIR": "data/processed",
            "DATA_MANIFEST_PATH": "data/manifest.json",
            "LLM_RECORDINGS_DIR": "data/recordings",
            "CONFIG_DIR": "config",
            "MLFLOW_TRACKING_URI": "sqlite:///mlflow.db",
            "MLFLOW_MODEL_NAME": "flight-disruption-t2h",
            "MLFLOW_MODEL_ALIAS": "champion",
            "ML_API_URL": "http://localhost:8000",
            "MCP_SERVER_URL": "http://localhost:8001/mcp",
            "ORCHESTRATOR_API_URL": "http://localhost:8001",
            "WEB_UI_ORIGIN": "http://localhost:5173",
            "EXECUTION_MODE": "live",
            "LLM_PROVIDER": "custom-provider",
            "LLM_MODEL_ID": "custom-model-v1",
            "LLM_API_KEY": raw_secret,
            "LOG_LEVEL": "INFO",
        }
    )

    stream = io.StringIO()
    logger = configure_logging(service="agent-orchestrator", level=LogLevel.INFO, stream=stream)

    with correlation_id_context("corr-secret-test"):
        # 1. SecretValue directly, sensitive key names, nested dicts, and raw secret in event text
        logger.info(
            f"provider_init failed for {raw_secret}",
            llm_api_key=settings.llm_api_key,
            api_key="another-unregistered-key-999",
            headers={"Authorization": f"Bearer {bearer_secret}", "X-Test": "ok"},
            leaked_in_note=f"raw={raw_secret}",
            explicit_secret=SecretValue("inline-secret-value-555"),
        )

        # 2. Exception traceback accidentally carrying the raw secret
        try:
            msg = f"Upstream rejected key={raw_secret} Authorization: Bearer {bearer_secret}"
            raise RuntimeError(msg)
        except RuntimeError:
            logger.error("upstream_call_failed", exc_info=True)

    full_output = stream.getvalue()
    assert raw_secret not in full_output
    assert bearer_secret not in full_output
    assert "another-unregistered-key-999" not in full_output
    assert "inline-secret-value-555" not in full_output

    lines = [json.loads(line) for line in full_output.strip().splitlines()]
    assert len(lines) == 2

    first, second = lines
    assert REDACTED in first["event"]
    assert first["llm_api_key"] == REDACTED
    assert first["api_key"] == REDACTED
    assert first["headers"]["Authorization"] == REDACTED
    assert first["headers"]["X-Test"] == "ok"
    assert first["explicit_secret"] == REDACTED
    assert REDACTED in first["leaked_in_note"]
    assert REDACTED in second["exception"]
