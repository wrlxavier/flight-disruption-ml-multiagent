"""Typed, fail-fast application settings and secret redaction primitives.

All environment-driven configuration lives here so every service fails at
startup on missing or malformed values. LLM credentials are required only for
``live`` and ``record`` execution modes; ``fake`` and ``replay`` modes operate
without any external API key.
"""

from __future__ import annotations

import hmac
import json
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REDACTED = "[REDACTED]"

_ALLOWED_HTTP_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_ALLOWED_MLFLOW_SCHEMES: frozenset[str] = frozenset({"sqlite", "file", "http", "https"})

# Thread-safe registry of loaded secret values used by structured logging to
# prevent accidental secret leakage even if a raw secret is interpolated into a
# log message or traceback.
_SECRET_REGISTRY_LOCK = threading.Lock()
_REGISTERED_SECRETS: set[str] = set()


def register_secret_value(value: str) -> None:
    """Register a non-empty secret value so log formatters scrub it if leaked."""
    cleaned = value.strip()
    if cleaned:
        with _SECRET_REGISTRY_LOCK:
            _REGISTERED_SECRETS.add(cleaned)


def get_registered_secrets() -> tuple[str, ...]:
    """Return all currently registered secrets sorted longest-first for scrubbing."""
    with _SECRET_REGISTRY_LOCK:
        return tuple(sorted(_REGISTERED_SECRETS, key=len, reverse=True))


def clear_registered_secrets() -> None:
    """Clear the process-wide secret registry (intended for test isolation)."""
    with _SECRET_REGISTRY_LOCK:
        _REGISTERED_SECRETS.clear()


class SecretValue:
    """Immutable wrapper that prevents secrets from appearing in repr/str/logs."""

    __slots__ = ("_value",)
    _value: str

    def __init__(self, value: str) -> None:
        object.__setattr__(self, "_value", value)
        register_secret_value(value)

    def get_secret_value(self) -> str:
        """Explicitly unwrap the underlying secret value."""
        return self._value

    def __str__(self) -> str:
        return REDACTED

    def __repr__(self) -> str:
        return f"SecretValue('{REDACTED}')"

    def __format__(self, format_spec: str) -> str:
        return format(REDACTED, format_spec)

    def __bool__(self) -> bool:
        return bool(self._value)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SecretValue):
            return NotImplemented
        return hmac.compare_digest(self._value, other._value)

    def __hash__(self) -> int:
        return hash(self._value)

    def __copy__(self) -> SecretValue:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> SecretValue:
        return self

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("SecretValue instances are immutable.")


class ExecutionMode(StrEnum):
    """Supported agent execution modes."""

    FAKE = "fake"
    REPLAY = "replay"
    RECORD = "record"
    LIVE = "live"

    @property
    def requires_llm_credentials(self) -> bool:
        """Return True when this mode makes real outbound LLM provider calls."""
        return self in {ExecutionMode.LIVE, ExecutionMode.RECORD}


class LogLevel(StrEnum):
    """Supported structured logging levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class SettingsError(ValueError):
    """Raised at startup when required configuration is missing or invalid."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = tuple(errors)
        joined = "\n".join(f"  - {err}" for err in self.errors)
        super().__init__(f"Invalid application settings:\n{joined}")


def parse_dotenv_file(path: Path) -> dict[str, str]:
    """Parse a dotenv file into a key-to-value mapping without mutating os.environ."""
    parsed: dict[str, str] = {}
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            raise SettingsError([f"{path}:{lineno}: malformed dotenv entry (missing '=')"])
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise SettingsError([f"{path}:{lineno}: empty key in dotenv file"])
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        parsed[key] = value
    return parsed


def _require_non_empty(env: Mapping[str, str], key: str, errors: list[str]) -> str:
    raw = env.get(key)
    if raw is None or not raw.strip():
        errors.append(f"Missing required setting '{key}'.")
        return ""
    return raw.strip()


def _optional_non_empty(env: Mapping[str, str], key: str) -> str | None:
    raw = env.get(key)
    if raw is None:
        return None
    cleaned = raw.strip()
    return cleaned or None


def _parse_path(env: Mapping[str, str], key: str, errors: list[str]) -> Path:
    value = _require_non_empty(env, key, errors)
    return Path(value) if value else Path()


def _parse_http_url(env: Mapping[str, str], key: str, errors: list[str]) -> str:
    value = _require_non_empty(env, key, errors)
    if not value:
        return ""
    parsed = urlparse(value)
    if parsed.scheme not in _ALLOWED_HTTP_SCHEMES or not parsed.netloc:
        errors.append(
            f"Invalid URL for '{key}': must use http:// or https:// with a host (got {value!r})."
        )
        return ""
    return value


def _parse_mlflow_uri(env: Mapping[str, str], key: str, errors: list[str]) -> str:
    value = _require_non_empty(env, key, errors)
    if not value:
        return ""
    parsed = urlparse(value)
    if parsed.scheme not in _ALLOWED_MLFLOW_SCHEMES:
        allowed = ", ".join(sorted(_ALLOWED_MLFLOW_SCHEMES))
        errors.append(
            f"Invalid MLflow tracking URI for '{key}': scheme must be one of {allowed} "
            f"(got {value!r})."
        )
        return ""
    if parsed.scheme in _ALLOWED_HTTP_SCHEMES and not parsed.netloc:
        errors.append(f"Invalid HTTP MLflow tracking URI for '{key}': missing host.")
        return ""
    if parsed.scheme in {"sqlite", "file"} and not (parsed.path or parsed.netloc):
        errors.append(f"Invalid {parsed.scheme} MLflow tracking URI for '{key}': missing path.")
        return ""
    return value


def _parse_token_no_whitespace(env: Mapping[str, str], key: str, errors: list[str]) -> str:
    value = _require_non_empty(env, key, errors)
    if value and any(ch.isspace() for ch in value):
        errors.append(f"Invalid value for '{key}': must not contain whitespace.")
        return ""
    return value


def _parse_execution_mode(env: Mapping[str, str], errors: list[str]) -> ExecutionMode | None:
    value = _require_non_empty(env, "EXECUTION_MODE", errors)
    if not value:
        return None
    normalized = value.lower()
    try:
        return ExecutionMode(normalized)
    except ValueError:
        allowed = ", ".join(m.value for m in ExecutionMode)
        errors.append(f"Invalid EXECUTION_MODE {value!r}; expected one of: {allowed}.")
        return None


def _parse_log_level(env: Mapping[str, str], errors: list[str]) -> LogLevel | None:
    value = _require_non_empty(env, "LOG_LEVEL", errors)
    if not value:
        return None
    normalized = value.upper()
    try:
        return LogLevel(normalized)
    except ValueError:
        allowed = ", ".join(level.value for level in LogLevel)
        errors.append(f"Invalid LOG_LEVEL {value!r}; expected one of: {allowed}.")
        return None


@dataclass(frozen=True)
class Settings:
    """Central typed configuration shared by all services.

    Field names map 1-to-1 to uppercase environment variable names so
    ``.env.example`` parity can be verified automatically.
    """

    # Paths
    data_raw_dir: Path
    data_interim_dir: Path
    data_processed_dir: Path
    data_manifest_path: Path
    llm_recordings_dir: Path
    config_dir: Path

    # MLflow tracking & model registry
    mlflow_tracking_uri: str
    mlflow_model_name: str
    mlflow_model_alias: str

    # Service URLs
    ml_api_url: str
    mcp_server_url: str
    orchestrator_api_url: str
    web_ui_origin: str

    # LLM & execution mode
    execution_mode: ExecutionMode
    llm_provider: str | None
    llm_model_id: str | None
    llm_api_key: SecretValue | None

    # Observability
    log_level: LogLevel

    @classmethod
    def env_keys(cls) -> frozenset[str]:
        """Return the exact set of environment variable keys mapped by this class."""
        return frozenset(field.name.upper() for field in fields(cls))

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        env_file: Path | None = None,
    ) -> Settings:
        """Load and validate settings from ``env_file`` overlaid with ``environ``.

        Raises ``SettingsError`` immediately if any required key is missing or
        malformed. ``LLM_API_KEY``, ``LLM_PROVIDER``, and ``LLM_MODEL_ID`` are
        required only when ``EXECUTION_MODE`` is ``live`` or ``record``.
        """
        merged: dict[str, str] = {}
        if env_file is not None and env_file.exists():
            merged.update(parse_dotenv_file(env_file))
        source = os.environ if environ is None else environ
        merged.update(source)

        errors: list[str] = []

        data_raw_dir = _parse_path(merged, "DATA_RAW_DIR", errors)
        data_interim_dir = _parse_path(merged, "DATA_INTERIM_DIR", errors)
        data_processed_dir = _parse_path(merged, "DATA_PROCESSED_DIR", errors)
        data_manifest_path = _parse_path(merged, "DATA_MANIFEST_PATH", errors)
        llm_recordings_dir = _parse_path(merged, "LLM_RECORDINGS_DIR", errors)
        config_dir = _parse_path(merged, "CONFIG_DIR", errors)

        mlflow_tracking_uri = _parse_mlflow_uri(merged, "MLFLOW_TRACKING_URI", errors)
        mlflow_model_name = _parse_token_no_whitespace(merged, "MLFLOW_MODEL_NAME", errors)
        mlflow_model_alias = _parse_token_no_whitespace(merged, "MLFLOW_MODEL_ALIAS", errors)

        ml_api_url = _parse_http_url(merged, "ML_API_URL", errors)
        mcp_server_url = _parse_http_url(merged, "MCP_SERVER_URL", errors)
        orchestrator_api_url = _parse_http_url(merged, "ORCHESTRATOR_API_URL", errors)
        web_ui_origin = _parse_http_url(merged, "WEB_UI_ORIGIN", errors)

        execution_mode = _parse_execution_mode(merged, errors)
        log_level = _parse_log_level(merged, errors)

        llm_provider = _optional_non_empty(merged, "LLM_PROVIDER")
        llm_model_id = _optional_non_empty(merged, "LLM_MODEL_ID")
        raw_api_key = _optional_non_empty(merged, "LLM_API_KEY")
        llm_api_key = SecretValue(raw_api_key) if raw_api_key is not None else None

        if execution_mode is not None and execution_mode.requires_llm_credentials:
            mode_val = execution_mode.value
            if llm_provider is None:
                errors.append(
                    f"Missing required setting 'LLM_PROVIDER' for EXECUTION_MODE='{mode_val}'."
                )
            if llm_model_id is None:
                errors.append(
                    f"Missing required setting 'LLM_MODEL_ID' for EXECUTION_MODE='{mode_val}'."
                )
            if llm_api_key is None:
                errors.append(
                    f"Missing required setting 'LLM_API_KEY' for EXECUTION_MODE='{mode_val}'."
                )

        if errors or execution_mode is None or log_level is None:
            raise SettingsError(errors)

        return cls(
            data_raw_dir=data_raw_dir,
            data_interim_dir=data_interim_dir,
            data_processed_dir=data_processed_dir,
            data_manifest_path=data_manifest_path,
            llm_recordings_dir=llm_recordings_dir,
            config_dir=config_dir,
            mlflow_tracking_uri=mlflow_tracking_uri,
            mlflow_model_name=mlflow_model_name,
            mlflow_model_alias=mlflow_model_alias,
            ml_api_url=ml_api_url,
            mcp_server_url=mcp_server_url,
            orchestrator_api_url=orchestrator_api_url,
            web_ui_origin=web_ui_origin,
            execution_mode=execution_mode,
            llm_provider=llm_provider,
            llm_model_id=llm_model_id,
            llm_api_key=llm_api_key,
            log_level=log_level,
        )

    @classmethod
    def from_dotenv(cls, path: Path) -> Settings:
        """Load settings strictly from a dotenv file (ignoring os.environ)."""
        if not path.exists():
            raise SettingsError([f"Environment file not found: {path}"])
        return cls.from_env(environ={}, env_file=path)

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize settings to a JSON-safe dict with all secrets redacted."""
        result: dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, SecretValue):
                result[field.name] = REDACTED
            elif isinstance(value, Path):
                result[field.name] = str(value)
            elif isinstance(value, StrEnum):
                result[field.name] = value.value
            else:
                result[field.name] = value
        return result

    def to_json(self) -> str:
        """Serialize settings to a deterministic JSON string with secrets redacted."""
        return json.dumps(self.to_safe_dict(), sort_keys=True)


def load_settings(
    *,
    env_file: Path | None = Path(".env"),
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Convenience entrypoint to load and validate startup settings."""
    return Settings.from_env(environ=environ, env_file=env_file)
