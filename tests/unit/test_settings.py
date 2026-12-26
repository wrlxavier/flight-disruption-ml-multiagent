"""Unit tests for typed settings loading, .env.example parity, and secret redaction."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from common.settings import (
    REDACTED,
    ExecutionMode,
    LogLevel,
    SecretValue,
    Settings,
    SettingsError,
    clear_registered_secrets,
    load_settings,
    parse_dotenv_file,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_EXAMPLE_PATH = REPO_ROOT / ".env.example"


def _base_env(**overrides: str) -> dict[str, str]:
    env = {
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
        "EXECUTION_MODE": "replay",
        "LLM_PROVIDER": "",
        "LLM_MODEL_ID": "",
        "LLM_API_KEY": "",
        "LOG_LEVEL": "INFO",
    }
    env.update(overrides)
    return env


@pytest.fixture(autouse=True)
def _reset_secret_registry() -> None:
    clear_registered_secrets()


@pytest.mark.unit
def test_env_example_has_exact_key_parity_with_settings() -> None:
    assert ENV_EXAMPLE_PATH.exists(), ".env.example must exist at the repository root."

    raw_keys: list[str] = []
    for line in ENV_EXAMPLE_PATH.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        assert "=" in stripped, f"Malformed line in .env.example: {stripped!r}"
        raw_keys.append(stripped.split("=", 1)[0].strip())

    # Reject duplicate keys in .env.example
    assert len(raw_keys) == len(set(raw_keys)), "Duplicate keys found in .env.example."

    parsed = parse_dotenv_file(ENV_EXAMPLE_PATH)
    assert frozenset(parsed.keys()) == Settings.env_keys()


@pytest.mark.unit
def test_env_example_loads_cleanly_without_api_key() -> None:
    settings = Settings.from_dotenv(ENV_EXAMPLE_PATH)

    assert settings.execution_mode is ExecutionMode.REPLAY
    assert settings.log_level is LogLevel.INFO
    assert settings.data_raw_dir == Path("data/raw")
    assert settings.mlflow_tracking_uri == "sqlite:///mlflow.db"
    assert settings.mlflow_model_name == "flight-disruption-t2h"
    assert settings.llm_api_key is None


@pytest.mark.unit
def test_settings_fails_fast_when_required_values_are_missing() -> None:
    with pytest.raises(SettingsError) as exc_info:
        Settings.from_env({})

    error_text = str(exc_info.value)
    for required_key in (
        "DATA_RAW_DIR",
        "DATA_INTERIM_DIR",
        "DATA_PROCESSED_DIR",
        "DATA_MANIFEST_PATH",
        "LLM_RECORDINGS_DIR",
        "CONFIG_DIR",
        "MLFLOW_TRACKING_URI",
        "MLFLOW_MODEL_NAME",
        "MLFLOW_MODEL_ALIAS",
        "ML_API_URL",
        "MCP_SERVER_URL",
        "ORCHESTRATOR_API_URL",
        "WEB_UI_ORIGIN",
        "EXECUTION_MODE",
        "LOG_LEVEL",
    ):
        assert required_key in error_text


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["fake", "replay"])
def test_llm_key_not_required_for_fake_and_replay_modes(mode: str) -> None:
    env = _base_env(EXECUTION_MODE=mode, LLM_PROVIDER="", LLM_MODEL_ID="", LLM_API_KEY="")
    settings = Settings.from_env(env)
    assert settings.execution_mode.value == mode
    assert settings.llm_api_key is None


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["live", "record"])
def test_llm_credentials_required_for_live_and_record_modes(mode: str) -> None:
    env = _base_env(EXECUTION_MODE=mode, LLM_PROVIDER="", LLM_MODEL_ID="", LLM_API_KEY="")
    with pytest.raises(SettingsError) as exc_info:
        Settings.from_env(env)

    error_text = str(exc_info.value)
    assert "LLM_API_KEY" in error_text
    assert "LLM_PROVIDER" in error_text
    assert "LLM_MODEL_ID" in error_text


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["live", "record"])
def test_live_and_record_modes_succeed_with_configured_credentials(mode: str) -> None:
    env = _base_env(
        EXECUTION_MODE=mode,
        LLM_PROVIDER="custom-provider",
        LLM_MODEL_ID="custom-model-v1",
        LLM_API_KEY="sk-test-secret-value-987654",
    )
    settings = Settings.from_env(env)
    assert settings.execution_mode.value == mode
    assert settings.llm_provider == "custom-provider"
    assert settings.llm_model_id == "custom-model-v1"
    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "sk-test-secret-value-987654"


@pytest.mark.unit
def test_invalid_urls_mode_and_log_level_fail_fast() -> None:
    env = _base_env(
        ML_API_URL="not-a-url",
        MLFLOW_TRACKING_URI="ftp://invalid-scheme/mlflow",
        EXECUTION_MODE="unsupported",
        LOG_LEVEL="VERBOSE",
    )
    with pytest.raises(SettingsError) as exc_info:
        Settings.from_env(env)

    error_text = str(exc_info.value)
    assert "ML_API_URL" in error_text
    assert "MLFLOW_TRACKING_URI" in error_text
    assert "EXECUTION_MODE" in error_text
    assert "LOG_LEVEL" in error_text


@pytest.mark.unit
def test_env_overrides_dotenv_file(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(ENV_EXAMPLE_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    settings = load_settings(
        env_file=dotenv,
        environ={"LOG_LEVEL": "debug", "EXECUTION_MODE": "fake"},
    )
    assert settings.log_level is LogLevel.DEBUG
    assert settings.execution_mode is ExecutionMode.FAKE


@pytest.mark.unit
def test_secret_values_never_appear_in_serialized_settings() -> None:
    raw_secret = "super-sensitive-api-key-xyz-998877"
    settings = Settings.from_env(
        _base_env(
            EXECUTION_MODE="live",
            LLM_PROVIDER="custom-provider",
            LLM_MODEL_ID="custom-model-v1",
            LLM_API_KEY=raw_secret,
        )
    )

    safe_dict = settings.to_safe_dict()
    safe_json = settings.to_json()
    asdict_json = json.dumps(dataclasses.asdict(settings), default=str)

    assert safe_dict["llm_api_key"] == REDACTED
    assert raw_secret not in safe_json
    assert raw_secret not in asdict_json
    assert raw_secret not in repr(settings)
    assert raw_secret not in str(settings)
    assert raw_secret not in f"{settings.llm_api_key}"
    assert raw_secret not in repr(settings.llm_api_key)
    assert isinstance(settings.llm_api_key, SecretValue)
    assert settings.llm_api_key.get_secret_value() == raw_secret
