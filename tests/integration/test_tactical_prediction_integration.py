"""Integration tests for ``POST /v1/predict/tactical`` (`M2-04`).

Exercises the full Layer 1 FastAPI stack wired with:
- Synthetic 2023-2026 interim Parquet datasets (Polars schedule & snapshot adapters)
- Versioned criticality threshold policy (``config/decision_thresholds.json``)
- Real MLflow 3 SQLite ``@champion`` atomic LightGBM + Platt + C++ TreeSHAP bundle

Covers every success scenario (METAR present, ``metar_missing=True``,
later-cancelled flight without hindsight exclusion, criticality threshold
ordering, and parity against direct ``PredictTactical`` execution) and every
error path with distinct stable error codes.
"""

from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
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
from flight_ml.application import PredictTacticalRequest
from flight_ml.domain import (
    FORBIDDEN_OBSERVATION_HELPER_COLUMNS,
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    FlightKey,
    brt_wall_to_utc,
)
from flight_ml.infrastructure.data.vra_sanitizer import VRA_SCHEDULED_FILENAME
from flight_ml.infrastructure.mlops.mlflow_tracking import Mlflow3SqliteTracker
from flight_ml.infrastructure.serving import PolarsScheduleRepositoryAdapter
from flight_ml.presentation import (
    REQUEST_VALIDATION_ERROR_CODE,
    MlServiceContainer,
    create_app,
)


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


def _collect_payload_keys(payload: Any) -> set[str]:
    found: set[str] = set()

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, val in node.items():
                found.add(str(key))
                _walk(val)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(payload)
    return found


@pytest.mark.integration
def test_predict_tactical_end_to_end_success_parity_and_all_error_paths(
    tmp_path: Path,
) -> None:
    interim_dir = tmp_path / "interim"
    _build_synthetic_interim_dataset(interim_dir)

    # Identify representative 2026 scheduled flights from the synthetic dataset:
    # - operated flight with METAR (SBGR -> SBGL)
    # - flight with missing METAR (SBVC -> SBGR)
    # - later-cancelled 2026 flight (must remain predictable without hindsight filtering)
    # - one deliberately duplicated flight_key row to exercise 409 AMBIGUOUS_FLIGHT_KEY
    sched_path = interim_dir / VRA_SCHEDULED_FILENAME
    sched_df = pl.read_parquet(sched_path)
    holdout_2026 = sched_df.filter(
        (pl.col("dep_sched_utc") >= brt_wall_to_utc(2026, 1, 1, 0, 0))
        & (pl.col("dep_sched_utc") < brt_wall_to_utc(2026, 11, 1, 0, 0))
    ).sort(["dep_sched_utc", "flight_key"])

    metar_ok_row = (
        holdout_2026.filter(
            (pl.col("origin_icao") == "SBGR")
            & (pl.col("dest_icao") == "SBGL")
            & (~pl.col("is_cancelled"))
        )
        .head(1)
        .row(0, named=True)
    )
    metar_missing_row = (
        holdout_2026.filter((pl.col("origin_icao") == "SBVC") & (~pl.col("is_cancelled")))
        .head(1)
        .row(0, named=True)
    )
    cancelled_row = holdout_2026.filter(pl.col("is_cancelled")).head(1).row(0, named=True)

    # Select a separate 2026 flight row to exercise 409 AMBIGUOUS_FLIGHT_KEY via a
    # PolarsScheduleRepositoryAdapter carrying a duplicated key (keeping the interim
    # vra_scheduled.parquet deduplicated as required by HistoricalRateIndex).
    dup_source = holdout_2026.filter(
        (pl.col("flight_key") != metar_ok_row["flight_key"])
        & (pl.col("flight_key") != metar_missing_row["flight_key"])
        & (pl.col("flight_key") != cancelled_row["flight_key"])
    ).head(1)
    ambiguous_flight_key = str(dup_source["flight_key"][0])
    ambiguous_schedule_df = pl.concat([holdout_2026, dup_source], how="vertical")

    # Register and promote a synthetic @champion v1 bundle in MLflow 3 SQLite.
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artifact_root = tmp_path / "mlartifacts"
    model_name = "flight-disruption-t2h-m2-04-int"
    tracker = Mlflow3SqliteTracker(tracking_uri, base_dir=tmp_path, artifact_root=artifact_root)
    champion_version = _register_and_promote_synthetic_champion(
        tracker,
        model_name=model_name,
        bundle=_build_synthetic_champion_bundle(seed=42, platt_b=-0.15),
        run_name="m2_04_v1",
    )
    assert champion_version == "1"

    stream = io.StringIO()
    logger = configure_logging(
        service="ml-api",
        level=LogLevel.INFO,
        stream=stream,
        logger_name="test.m2_04.int.ready",
    )
    settings = _build_settings(
        tmp_path=tmp_path,
        interim_dir=interim_dir,
        tracking_uri=tracking_uri,
        model_name=model_name,
    )
    app = create_app(settings=settings, logger=logger, auto_initialize=True)

    forbidden_fields = {
        *(name.lower() for name in FORBIDDEN_POST_CUTOFF_FEATURE_NAMES),
        *(name.lower() for name in FORBIDDEN_OBSERVATION_HELPER_COLUMNS),
    }

    with TestClient(app) as client:
        # Readiness sanity check
        assert client.get("/ready").status_code == 200

        # 1. Success: operated 2026 flight with METAR available
        ok_key = str(metar_ok_row["flight_key"])
        r_ok = client.post(
            "/v1/predict/tactical",
            json={"flight_key": ok_key, "criticality": "tight_connection"},
            headers={CORRELATION_ID_HEADER: "int-m2-04-ok"},
        )
        assert r_ok.status_code == 200
        assert r_ok.headers[CORRELATION_ID_HEADER] == "int-m2-04-ok"
        body_ok = r_ok.json()
        assert body_ok["flight_key"] == ok_key
        assert body_ok["criticality"] == "tight_connection"
        assert body_ok["target"] == "y_sev60"
        assert 0.0 <= body_ok["calibrated_probability"] <= 1.0
        assert body_ok["decision_threshold"] == pytest.approx(0.10)
        assert body_ok["gate_decision"] in {"discarded", "proceed"}
        assert body_ok["metar_missing"] is False
        assert len(body_ok["top_drivers"]) == 3
        for driver in body_ok["top_drivers"]:
            assert driver["feature_name"]
            assert driver["label"]
            assert driver["direction"] in {"increases_risk", "decreases_risk", "neutral"}
            assert isinstance(driver["contribution"], float)
        assert body_ok["historical_cancellation_rate"] is None or (
            0.0 <= body_ok["historical_cancellation_rate"] <= 1.0
        )
        assert body_ok["model_version"] == "1"
        parsed_key = FlightKey.parse(ok_key)
        cutoff_delta_s = (
            parsed_key.dep_sched_utc - datetime.fromisoformat(body_ok["cutoff_utc"])
        ).total_seconds()
        assert cutoff_delta_s == 7200.0

        # Schema anti-leakage assertion on live response payload
        payload_keys = _collect_payload_keys(body_ok)
        assert {k.lower() for k in payload_keys}.isdisjoint(forbidden_fields)
        assert not any(k.startswith("_") for k in payload_keys)

        # Parity check against direct PredictTactical use-case execution
        direct_pred = app.state.container.build_predict_tactical().execute(
            PredictTacticalRequest(flight_key=ok_key, criticality="tight_connection")
        )
        assert body_ok["calibrated_probability"] == pytest.approx(
            direct_pred.calibrated_probability,
            abs=1e-12,
        )
        assert body_ok["decision_threshold"] == pytest.approx(direct_pred.threshold, abs=1e-12)
        assert body_ok["gate_decision"] == direct_pred.gate_decision.value
        assert [d["feature_name"] for d in body_ok["top_drivers"]] == [
            d.feature_name for d in direct_pred.top_drivers
        ]

        # 2. Success: threshold monotonicity across routine / tight_connection / non_postponable
        r_routine = client.post(
            "/v1/predict/tactical",
            json={"flight_key": ok_key, "criticality": "routine"},
        )
        r_exec = client.post(
            "/v1/predict/tactical",
            json={"flight_key": ok_key, "criticality": "non_postponable_commitment"},
        )
        assert r_routine.status_code == 200
        assert r_exec.status_code == 200
        assert r_routine.json()["decision_threshold"] == pytest.approx(0.20)
        assert r_exec.json()["decision_threshold"] == pytest.approx(0.05)
        assert (
            r_routine.json()["decision_threshold"]
            > body_ok["decision_threshold"]
            > r_exec.json()["decision_threshold"]
        )

        # 3. Success: flight from airport without METAR station -> metar_missing=True
        r_miss_metar = client.post(
            "/v1/predict/tactical",
            json={
                "flight_key": str(metar_missing_row["flight_key"]),
                "criticality": "non_postponable_commitment",
            },
        )
        assert r_miss_metar.status_code == 200
        assert r_miss_metar.json()["metar_missing"] is True
        assert len(r_miss_metar.json()["top_drivers"]) == 3

        # 4. Success: later-cancelled 2026 scheduled flight is still predictable at T-2 h
        r_cancelled = client.post(
            "/v1/predict/tactical",
            json={"flight_key": str(cancelled_row["flight_key"]), "criticality": "routine"},
        )
        assert r_cancelled.status_code == 200
        cancelled_body = r_cancelled.json()
        assert cancelled_body["flight_key"] == str(cancelled_row["flight_key"])
        assert {k.lower() for k in _collect_payload_keys(cancelled_body)}.isdisjoint(
            forbidden_fields
        )

        # 5. Error: Unknown 2026 flight -> 404 FLIGHT_NOT_FOUND
        r_unknown = client.post(
            "/v1/predict/tactical",
            json={
                "flight_key": "SXA_9999_SBGR_SBGL_20260409T1300Z",
                "criticality": "routine",
            },
        )
        assert r_unknown.status_code == 404
        assert r_unknown.json()["error"]["code"] == "FLIGHT_NOT_FOUND"

        # 6. Error: Invalid criticality -> 422 INVALID_CRITICALITY
        r_invalid_crit = client.post(
            "/v1/predict/tactical",
            json={"flight_key": ok_key, "criticality": "executive_gold"},
        )
        assert r_invalid_crit.status_code == 422
        assert r_invalid_crit.json()["error"]["code"] == "INVALID_CRITICALITY"

        # 7. Error: Malformed flight key -> 422 INVALID_FLIGHT
        r_bad_key = client.post(
            "/v1/predict/tactical",
            json={"flight_key": "INVALID_KEY", "criticality": "routine"},
        )
        assert r_bad_key.status_code == 422
        assert r_bad_key.json()["error"]["code"] == "INVALID_FLIGHT"

        # 8. Error: Non-holdout 2025 flight key -> 403 HOLDOUT_FIREWALL_VIOLATION
        r_firewall_2025 = client.post(
            "/v1/predict/tactical",
            json={
                "flight_key": "SXA_1001_SBGR_SBGL_20250615T1300Z",
                "criticality": "routine",
            },
        )
        assert r_firewall_2025.status_code == 403
        assert r_firewall_2025.json()["error"]["code"] == "HOLDOUT_FIREWALL_VIOLATION"

        # 9. Error: Post-Oct/2026 flight key -> 403 HOLDOUT_FIREWALL_VIOLATION
        r_firewall_nov = client.post(
            "/v1/predict/tactical",
            json={
                "flight_key": "SXA_1001_SBGR_SBGL_20261101T0400Z",
                "criticality": "routine",
            },
        )
        assert r_firewall_nov.status_code == 403
        assert r_firewall_nov.json()["error"]["code"] == "HOLDOUT_FIREWALL_VIOLATION"

        # 10. Error: Extra forbidden body field -> 422 REQUEST_VALIDATION_ERROR
        r_schema = client.post(
            "/v1/predict/tactical",
            json={
                "flight_key": ok_key,
                "criticality": "routine",
                "arr_delay_min": 120,
            },
        )
        assert r_schema.status_code == 422
        assert r_schema.json()["error"]["code"] == REQUEST_VALIDATION_ERROR_CODE

    # 11. Error: Ambiguous duplicate flight key -> 409 AMBIGUOUS_FLIGHT_KEY
    #     Uses real PolarsScheduleRepositoryAdapter, PolarsContextSnapshotAdapter,
    #     MlflowChampionAdapter, and config/decision_thresholds.json.
    ambig_container = MlServiceContainer(
        schedule_repo=PolarsScheduleRepositoryAdapter(ambiguous_schedule_df),
        snapshot_port=app.state.container.snapshot_port,
        predictor=app.state.container.predictor,
        model_registry=app.state.container.model_registry,
        threshold_policy=app.state.container.threshold_policy,
    )
    app_ambig = create_app(container=ambig_container)
    with TestClient(app_ambig) as client:
        r_ambig = client.post(
            "/v1/predict/tactical",
            json={"flight_key": ambiguous_flight_key, "criticality": "routine"},
        )
    assert r_ambig.status_code == 409
    assert r_ambig.json()["error"]["code"] == "AMBIGUOUS_FLIGHT_KEY"

    # 12. Error: Service booted with data available but no @champion -> 503 MODEL_NOT_READY
    no_model_settings = _build_settings(
        tmp_path=tmp_path,
        interim_dir=interim_dir,
        tracking_uri=f"sqlite:///{(tmp_path / 'empty_mlflow.db').as_posix()}",
        model_name="unregistered-model",
    )
    app_no_model = create_app(settings=no_model_settings, auto_initialize=True)
    with TestClient(app_no_model) as client:
        r_no_model = client.post(
            "/v1/predict/tactical",
            json={"flight_key": ok_key, "criticality": "routine"},
        )
    assert r_no_model.status_code == 503
    assert r_no_model.json()["error"]["code"] == "MODEL_NOT_READY"

    # 13. Error: Service booted with missing interim data -> 503 SERVICE_UNAVAILABLE
    empty_interim = tmp_path / "empty_interim"
    empty_interim.mkdir()
    no_data_settings = _build_settings(
        tmp_path=tmp_path,
        interim_dir=empty_interim,
        tracking_uri=tracking_uri,
        model_name=model_name,
    )
    app_no_data = create_app(settings=no_data_settings, auto_initialize=True)
    with TestClient(app_no_data) as client:
        r_no_data = client.post(
            "/v1/predict/tactical",
            json={"flight_key": ok_key, "criticality": "routine"},
        )
    assert r_no_data.status_code == 503
    assert r_no_data.json()["error"]["code"] == "SERVICE_UNAVAILABLE"

    # Confirm structured prediction and access logs were emitted cleanly.
    logs = [json.loads(line) for line in stream.getvalue().strip().splitlines()]
    pred_logs = [rec for rec in logs if rec["event"] == "tactical_prediction_completed"]
    assert any(rec["correlation_id"] == "int-m2-04-ok" for rec in pred_logs)
