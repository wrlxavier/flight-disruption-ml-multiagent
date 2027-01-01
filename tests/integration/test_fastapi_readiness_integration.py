"""Integration tests for M2-03 FastAPI lifecycle & readiness over synthetic data + MLflow 3."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from tests.unit.test_holdout_evaluation import (
    _build_synthetic_champion_bundle,
    _build_synthetic_interim_dataset,
    _register_and_promote_synthetic_champion,
)

from common.correlation import CORRELATION_ID_HEADER
from common.logging import configure_logging
from common.settings import ExecutionMode, LogLevel, Settings
from flight_ml.infrastructure.data.vra_sanitizer import VRA_SCHEDULED_FILENAME
from flight_ml.infrastructure.mlops.mlflow_tracking import Mlflow3SqliteTracker
from flight_ml.infrastructure.serving import MlflowChampionAdapter
from flight_ml.presentation import create_app


def _build_settings(
    *,
    tmp_path: Path,
    interim_dir: Path,
    tracking_uri: str,
    model_name: str,
) -> Settings:
    return Settings(
        data_raw_dir=tmp_path / "raw",
        data_interim_dir=interim_dir,
        data_processed_dir=tmp_path / "processed",
        data_manifest_path=tmp_path / "manifest.json",
        llm_recordings_dir=tmp_path / "recordings",
        config_dir=Path("config"),
        mlflow_tracking_uri=tracking_uri,
        mlflow_model_name=model_name,
        mlflow_model_alias="champion",
        ml_api_url="http://localhost:8000",
        mcp_server_url="http://localhost:8001/mcp",
        orchestrator_api_url="http://localhost:8001",
        web_ui_origin="http://localhost:5173",
        execution_mode=ExecutionMode.REPLAY,
        llm_provider=None,
        llm_model_id=None,
        llm_api_key=None,
        log_level=LogLevel.INFO,
    )


@pytest.mark.integration
def test_fastapi_readiness_lifecycle_degraded_to_ready_and_runtime_degradation(
    tmp_path: Path,
) -> None:
    empty_interim = tmp_path / "empty_interim"
    empty_interim.mkdir()
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artifact_root = tmp_path / "mlartifacts"
    model_name = "flight-disruption-t2h-m2-03-int"

    # 1. Boot with missing data and no registered @champion:
    #    /health MUST return 200, /ready MUST return 503 with both checks degraded.
    stream_degraded = io.StringIO()
    logger_degraded = configure_logging(
        service="ml-api",
        level=LogLevel.INFO,
        stream=stream_degraded,
        logger_name="test.m2_03.int.degraded",
    )
    settings_degraded = _build_settings(
        tmp_path=tmp_path,
        interim_dir=empty_interim,
        tracking_uri=tracking_uri,
        model_name=model_name,
    )
    app_degraded = create_app(
        settings=settings_degraded,
        logger=logger_degraded,
        auto_initialize=True,
    )

    with TestClient(app_degraded) as client:
        r_health = client.get("/health", headers={CORRELATION_ID_HEADER: "int-cid-health"})
        assert r_health.status_code == 200
        assert r_health.headers[CORRELATION_ID_HEADER] == "int-cid-health"
        assert r_health.json() == {"status": "ok", "service": "ml-api"}

        r_ready = client.get("/ready", headers={CORRELATION_ID_HEADER: "int-cid-degraded"})
        assert r_ready.status_code == 503
        assert r_ready.headers[CORRELATION_ID_HEADER] == "int-cid-degraded"
        body = r_ready.json()
        assert body["status"] == "degraded"
        assert body["model_version"] is None
        assert body["checks"]["data_availability"]["status"] == "degraded"
        assert body["checks"]["champion_model"]["status"] == "degraded"

    # 2. Materialize synthetic interim data + register @champion v1 in MLflow 3:
    #    /ready MUST return 200 with model_version="1" and both checks ok.
    interim_dir = tmp_path / "interim"
    _build_synthetic_interim_dataset(interim_dir)
    tracker = Mlflow3SqliteTracker(tracking_uri, base_dir=tmp_path, artifact_root=artifact_root)
    v1 = _register_and_promote_synthetic_champion(
        tracker,
        model_name=model_name,
        bundle=_build_synthetic_champion_bundle(seed=11, platt_b=-0.1),
        run_name="m2_03_v1",
    )
    assert v1 == "1"

    stream_ready = io.StringIO()
    logger_ready = configure_logging(
        service="ml-api",
        level=LogLevel.INFO,
        stream=stream_ready,
        logger_name="test.m2_03.int.ready",
    )
    settings_ready = _build_settings(
        tmp_path=tmp_path,
        interim_dir=interim_dir,
        tracking_uri=tracking_uri,
        model_name=model_name,
    )
    app_ready = create_app(
        settings=settings_ready,
        logger=logger_ready,
        auto_initialize=True,
    )

    with TestClient(app_ready) as client:
        r_ready_v1 = client.get("/ready", headers={CORRELATION_ID_HEADER: "int-cid-v1"})
        assert r_ready_v1.status_code == 200
        assert r_ready_v1.headers[CORRELATION_ID_HEADER] == "int-cid-v1"
        body_v1 = r_ready_v1.json()
        assert body_v1["status"] == "ready"
        assert body_v1["model_version"] == "1"
        assert body_v1["checks"]["data_availability"]["status"] == "ok"
        assert body_v1["checks"]["data_availability"]["metadata"]["flight_count"] > 0
        assert body_v1["checks"]["champion_model"]["status"] == "ok"
        assert body_v1["checks"]["champion_model"]["metadata"]["version"] == "1"

        # 3. Promote @champion -> v2 and reload adapter -> /ready reports version "2".
        v2 = _register_and_promote_synthetic_champion(
            tracker,
            model_name=model_name,
            bundle=_build_synthetic_champion_bundle(seed=22, platt_b=+0.2),
            run_name="m2_03_v2",
        )
        assert v2 == "2"
        registry = app_ready.state.container.model_registry
        assert isinstance(registry, MlflowChampionAdapter)
        registry.reload_champion()

        r_ready_v2 = client.get("/ready", headers={CORRELATION_ID_HEADER: "int-cid-v2"})
        assert r_ready_v2.status_code == 200
        assert r_ready_v2.json()["model_version"] == "2"

        # 4. Remove a required interim Parquet file at runtime -> /ready returns 503
        #    with data_availability degraded while /health still returns 200.
        (interim_dir / VRA_SCHEDULED_FILENAME).unlink()

        r_health_after = client.get("/health")
        assert r_health_after.status_code == 200

        r_ready_missing = client.get("/ready", headers={CORRELATION_ID_HEADER: "int-cid-missing"})
        assert r_ready_missing.status_code == 503
        missing_body = r_ready_missing.json()
        assert missing_body["status"] == "degraded"
        assert missing_body["model_version"] == "2"
        assert missing_body["checks"]["data_availability"]["status"] == "degraded"
        assert (
            VRA_SCHEDULED_FILENAME
            in (missing_body["checks"]["data_availability"]["metadata"]["missing_files"])
        )
        assert missing_body["checks"]["champion_model"]["status"] == "ok"

    # Verify structured JSON access logs were emitted with correlation IDs and timings.
    logs = [json.loads(line) for line in stream_ready.getvalue().strip().splitlines()]
    access_logs = [rec for rec in logs if rec["event"] == "http_access"]
    assert len(access_logs) == 4
    by_cid = {rec["correlation_id"]: rec for rec in access_logs}
    assert by_cid["int-cid-v1"]["status"] == 200
    assert by_cid["int-cid-v2"]["status"] == 200
    assert by_cid["int-cid-missing"]["status"] == 503
    for rec in access_logs:
        assert rec["method"] == "GET"
        assert rec["path"] in {"/health", "/ready"}
        assert isinstance(rec["duration_ms"], (int, float))
        assert rec["duration_ms"] >= 0.0
