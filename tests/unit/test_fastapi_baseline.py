"""Unit tests for the M2-03 FastAPI baseline: health, readiness, observability & errors."""

from __future__ import annotations

import inspect
import io
import json
import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi import Query
from fastapi.testclient import TestClient

import flight_ml.domain.errors as domain_errors_module
from common.correlation import CORRELATION_ID_HEADER, get_correlation_id
from common.logging import StructuredLogger, configure_logging
from common.settings import LogLevel
from flight_ml.application.ports import ChampionModelInfo
from flight_ml.domain import (
    AmbiguousFlightKeyError,
    CausalCutoffViolationError,
    ContextSnapshot,
    DomainError,
    FlightKey,
    FlightNotFoundError,
    HoldoutFirewallError,
    InvalidBackupSearchError,
    InvalidCriticalityError,
    InvalidFlightError,
    InvalidPredictionError,
    ModelNotReadyError,
    PostCutoffFeatureError,
    ScenarioNotFoundError,
    ScheduledFlight,
)
from flight_ml.presentation import (
    DOMAIN_ERROR_STATUS_MAP,
    INTERNAL_SERVER_ERROR_CODE,
    REQUEST_VALIDATION_ERROR_CODE,
    MlServiceContainer,
    ReadinessCheckDetail,
    create_app,
)


class _DummyScheduleRepo:
    def __init__(self, *, flight_count: int = 12) -> None:
        self.flight_count = flight_count

    def find_by_flight_key(self, flight_key: FlightKey) -> tuple[ScheduledFlight, ...]:
        return ()

    def list_scheduled_flights(
        self,
        *,
        start_utc: datetime,
        end_utc: datetime,
    ) -> tuple[ScheduledFlight, ...]:
        return ()


class _DummySnapshotPort:
    feature_registry_version = "v1"

    def get_snapshot(self, flight: ScheduledFlight) -> ContextSnapshot:
        raise NotImplementedError


class _DummyModelRegistry:
    def __init__(self, champion: ChampionModelInfo | None) -> None:
        self._champion = champion

    def get_active_champion(self) -> ChampionModelInfo | None:
        return self._champion

    def reload_champion(self) -> ChampionModelInfo:
        if self._champion is None:
            raise LookupError("No champion registered.")
        return self._champion


class _ExplodingModelRegistry:
    def get_active_champion(self) -> ChampionModelInfo | None:
        raise RuntimeError("MLflow SQLite locked")

    def reload_champion(self) -> ChampionModelInfo:
        raise RuntimeError("MLflow SQLite locked")


def _make_logger(stream: io.StringIO, *, name: str) -> StructuredLogger:
    return configure_logging(
        service="ml-api",
        level=LogLevel.INFO,
        stream=stream,
        logger_name=f"test.m2_03.{name}",
    )


def _parse_json_logs(stream: io.StringIO) -> list[dict[str, Any]]:
    raw = stream.getvalue().strip()
    if not raw:
        return []
    records: list[dict[str, Any]] = []
    for line in raw.splitlines():
        parsed = json.loads(line)
        assert isinstance(parsed, dict)
        records.append(parsed)
    return records


def _sample_champion(version: str = "3") -> ChampionModelInfo:
    return ChampionModelInfo(
        model_name="flight-disruption-t2h",
        version=version,
        alias="champion",
        model_uri="models:/flight-disruption-t2h@champion",
        feature_registry_version="v1",
        loaded_at_utc=datetime(2026, 4, 9, 10, 0, tzinfo=UTC),
    )


# ---------------------------------------------------------------------------
# 1. GET /health (liveness without touching dependencies)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_health_returns_200_without_touching_any_dependency() -> None:
    def _forbid_data_probe() -> ReadinessCheckDetail:
        raise AssertionError("GET /health must never invoke data readiness checks.")

    def _forbid_champion_probe() -> tuple[ReadinessCheckDetail, str | None]:
        raise AssertionError("GET /health must never invoke champion readiness checks.")

    stream = io.StringIO()
    logger = _make_logger(stream, name="health_no_deps")
    container = MlServiceContainer(
        data_readiness_check=_forbid_data_probe,
        champion_readiness_check=_forbid_champion_probe,
    )
    app = create_app(container=container, logger=logger)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "ml-api"}
    assert CORRELATION_ID_HEADER in response.headers


# ---------------------------------------------------------------------------
# 2. GET /ready (data availability, champion load, model version, 503 degraded)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_ready_returns_200_with_model_version_and_per_check_details_when_healthy() -> None:
    stream = io.StringIO()
    logger = _make_logger(stream, name="ready_ok")
    container = MlServiceContainer(
        schedule_repo=_DummyScheduleRepo(flight_count=42),
        snapshot_port=_DummySnapshotPort(),
        model_registry=_DummyModelRegistry(_sample_champion(version="7")),
    )
    app = create_app(container=container, logger=logger)

    with TestClient(app) as client:
        response = client.get("/ready")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ready"
    assert payload["service"] == "ml-api"
    assert payload["model_version"] == "7"
    assert payload["checks"]["data_availability"]["status"] == "ok"
    assert payload["checks"]["data_availability"]["metadata"]["flight_count"] == 42
    assert payload["checks"]["data_availability"]["metadata"]["feature_registry_version"] == "v1"
    assert payload["checks"]["champion_model"]["status"] == "ok"
    assert payload["checks"]["champion_model"]["metadata"]["version"] == "7"
    assert (
        payload["checks"]["champion_model"]["metadata"]["model_uri"]
        == "models:/flight-disruption-t2h@champion"
    )


@pytest.mark.unit
def test_ready_returns_503_when_champion_is_not_loaded() -> None:
    stream = io.StringIO()
    logger = _make_logger(stream, name="ready_no_champion")
    container = MlServiceContainer(
        schedule_repo=_DummyScheduleRepo(flight_count=10),
        snapshot_port=_DummySnapshotPort(),
        model_registry=_DummyModelRegistry(None),
    )
    app = create_app(container=container, logger=logger)

    with TestClient(app) as client:
        response = client.get("/ready", headers={CORRELATION_ID_HEADER: "cid-no-champ"})

    assert response.status_code == 503
    assert response.headers[CORRELATION_ID_HEADER] == "cid-no-champ"
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["model_version"] is None
    assert payload["checks"]["data_availability"]["status"] == "ok"
    assert payload["checks"]["champion_model"]["status"] == "degraded"
    assert "champion" in payload["checks"]["champion_model"]["detail"].lower()

    logs = _parse_json_logs(stream)
    degraded_logs = [rec for rec in logs if rec["event"] == "readiness_degraded"]
    assert len(degraded_logs) == 1
    assert degraded_logs[0]["correlation_id"] == "cid-no-champ"
    assert degraded_logs[0]["data_status"] == "ok"
    assert degraded_logs[0]["champion_status"] == "degraded"


@pytest.mark.unit
def test_ready_returns_503_when_data_is_unavailable_but_champion_is_loaded() -> None:
    stream = io.StringIO()
    logger = _make_logger(stream, name="ready_no_data")
    container = MlServiceContainer(
        schedule_repo=None,
        snapshot_port=None,
        model_registry=_DummyModelRegistry(_sample_champion(version="2")),
    )
    app = create_app(container=container, logger=logger)

    with TestClient(app) as client:
        response = client.get("/ready")

    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["model_version"] == "2"
    assert payload["checks"]["data_availability"]["status"] == "degraded"
    assert payload["checks"]["data_availability"]["metadata"]["missing_components"] == [
        "schedule_repo",
        "snapshot_port",
    ]
    assert payload["checks"]["champion_model"]["status"] == "ok"


@pytest.mark.unit
def test_ready_returns_503_when_schedule_repo_is_empty_or_registry_raises() -> None:
    stream = io.StringIO()
    logger = _make_logger(stream, name="ready_empty_and_exploding")
    container = MlServiceContainer(
        schedule_repo=_DummyScheduleRepo(flight_count=0),
        snapshot_port=_DummySnapshotPort(),
        model_registry=_ExplodingModelRegistry(),
    )
    app = create_app(container=container, logger=logger)

    with TestClient(app) as client:
        response = client.get("/ready")

    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["model_version"] is None
    assert payload["checks"]["data_availability"]["status"] == "degraded"
    assert "zero" in payload["checks"]["data_availability"]["detail"].lower()
    assert payload["checks"]["champion_model"]["status"] == "degraded"
    assert "RuntimeError" in payload["checks"]["champion_model"]["detail"]


# ---------------------------------------------------------------------------
# 3. X-Correlation-ID propagation & JSON access logs
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_correlation_id_is_accepted_echoed_and_attached_to_every_log_line() -> None:
    stream = io.StringIO()
    logger = _make_logger(stream, name="corr_accepted")
    app = create_app(container=MlServiceContainer(), logger=logger)

    @app.get("/_test/sync-log")
    def sync_log_route() -> dict[str, str | None]:
        logger.info("inside_sync_handler", phase="sync")
        return {"cid": get_correlation_id()}

    @app.get("/_test/async-log")
    async def async_log_route() -> dict[str, str | None]:
        logger.info("inside_async_handler", phase="async")
        return {"cid": get_correlation_id()}

    with TestClient(app) as client:
        resp_sync = client.get("/_test/sync-log", headers={CORRELATION_ID_HEADER: "req-sync-42"})
        resp_async = client.get("/_test/async-log", headers={CORRELATION_ID_HEADER: "req-async-99"})

    assert get_correlation_id() is None
    assert resp_sync.status_code == 200
    assert resp_sync.headers[CORRELATION_ID_HEADER] == "req-sync-42"
    assert resp_sync.json() == {"cid": "req-sync-42"}

    assert resp_async.status_code == 200
    assert resp_async.headers[CORRELATION_ID_HEADER] == "req-async-99"
    assert resp_async.json() == {"cid": "req-async-99"}

    logs = _parse_json_logs(stream)
    request_logs = [
        rec for rec in logs if rec["event"] not in {"service_started", "service_stopped"}
    ]
    assert len(request_logs) == 4

    sync_logs = [rec for rec in request_logs if rec["correlation_id"] == "req-sync-42"]
    assert {rec["event"] for rec in sync_logs} == {"inside_sync_handler", "http_access"}

    async_logs = [rec for rec in request_logs if rec["correlation_id"] == "req-async-99"]
    assert {rec["event"] for rec in async_logs} == {"inside_async_handler", "http_access"}


@pytest.mark.unit
@pytest.mark.parametrize("incoming_header", [None, "", "   ", "bad\r\ninjected"])
def test_correlation_id_is_generated_when_missing_or_invalid_and_access_log_has_fields(
    incoming_header: str | None,
) -> None:
    stream = io.StringIO()
    logger = _make_logger(stream, name=f"corr_generated_{hash(incoming_header)}")
    app = create_app(container=MlServiceContainer(), logger=logger)

    headers = {CORRELATION_ID_HEADER: incoming_header} if incoming_header is not None else {}
    with TestClient(app) as client:
        response = client.get("/health", headers=headers)

    assert response.status_code == 200
    echoed_cid = response.headers[CORRELATION_ID_HEADER]
    parsed_uuid = uuid.UUID(echoed_cid)
    assert parsed_uuid.version == 4

    logs = _parse_json_logs(stream)
    access_logs = [rec for rec in logs if rec["event"] == "http_access"]
    assert len(access_logs) == 1
    access = access_logs[0]
    assert access["service"] == "ml-api"
    assert access["level"] == "INFO"
    assert access["correlation_id"] == echoed_cid
    assert access["method"] == "GET"
    assert access["path"] == "/health"
    assert access["status"] == 200
    assert isinstance(access["duration_ms"], (int, float))
    assert access["duration_ms"] >= 0.0
    assert str(access["timestamp"]).endswith("Z")


# ---------------------------------------------------------------------------
# 4. Domain error mapping to documented status codes & stable error codes
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_every_domain_error_subclass_has_an_explicit_http_status_mapping() -> None:
    domain_error_classes = [
        obj
        for _, obj in inspect.getmembers(domain_errors_module, inspect.isclass)
        if issubclass(obj, DomainError)
    ]
    assert len(domain_error_classes) >= 20
    missing = [cls.__name__ for cls in domain_error_classes if cls not in DOMAIN_ERROR_STATUS_MAP]
    assert missing == [], f"Unmapped DomainError subclasses: {missing}"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("exc", "expected_status", "expected_code"),
    [
        (FlightNotFoundError("Unknown flight"), 404, "FLIGHT_NOT_FOUND"),
        (ScenarioNotFoundError("Unknown scenario"), 404, "SCENARIO_NOT_FOUND"),
        (AmbiguousFlightKeyError("Duplicate key"), 409, "AMBIGUOUS_FLIGHT_KEY"),
        (HoldoutFirewallError("Outside 2026 holdout"), 403, "HOLDOUT_FIREWALL_VIOLATION"),
        (ModelNotReadyError("No champion loaded"), 503, "MODEL_NOT_READY"),
        (InvalidCriticalityError("Unknown criticality"), 422, "INVALID_CRITICALITY"),
        (InvalidFlightError("Malformed flight key"), 422, "INVALID_FLIGHT"),
        (InvalidBackupSearchError("Invalid offset"), 422, "INVALID_BACKUP_SEARCH"),
        (
            CausalCutoffViolationError(
                cutoff_utc=datetime(2026, 4, 9, 10, 0, tzinfo=UTC),
                observed_at_utc=datetime(2026, 4, 9, 10, 15, tzinfo=UTC),
                source="metar",
            ),
            422,
            "CAUSAL_CUTOFF_VIOLATION",
        ),
        (
            PostCutoffFeatureError(("arr_delay_min", "y_sev60")),
            422,
            "POST_CUTOFF_FEATURE_LEAK",
        ),
        (InvalidPredictionError("NaN model score"), 500, "INVALID_PREDICTION"),
        (DomainError("Generic invariant error"), 400, "DOMAIN_ERROR"),
    ],
)
def test_domain_errors_map_to_documented_status_and_stable_error_codes(
    exc: DomainError,
    expected_status: int,
    expected_code: str,
) -> None:
    stream = io.StringIO()
    logger = _make_logger(stream, name=f"err_{expected_code.lower()}")
    app = create_app(container=MlServiceContainer(), logger=logger)

    @app.get("/_test/raise-domain")
    async def raise_domain() -> dict[str, str]:
        raise exc

    cid = f"cid-{expected_code.lower()}"
    with TestClient(app) as client:
        response = client.get("/_test/raise-domain", headers={CORRELATION_ID_HEADER: cid})

    assert response.status_code == expected_status
    assert response.headers[CORRELATION_ID_HEADER] == cid
    body = response.json()
    assert body["error"]["code"] == expected_code
    assert body["error"]["message"] == str(exc)
    assert body["error"]["correlation_id"] == cid

    if isinstance(exc, CausalCutoffViolationError):
        assert body["error"]["details"]["source"] == "metar"
        assert body["error"]["details"]["excess_seconds"] == pytest.approx(900.0)
    if isinstance(exc, PostCutoffFeatureError):
        assert body["error"]["details"]["forbidden_features"] == ["arr_delay_min", "y_sev60"]

    logs = _parse_json_logs(stream)
    domain_logs = [rec for rec in logs if rec["event"] == "domain_error"]
    access_logs = [rec for rec in logs if rec["event"] == "http_access"]
    assert len(domain_logs) == 1
    assert domain_logs[0]["correlation_id"] == cid
    assert domain_logs[0]["error_code"] == expected_code
    assert domain_logs[0]["status"] == expected_status
    assert len(access_logs) == 1
    assert access_logs[0]["correlation_id"] == cid
    assert access_logs[0]["status"] == expected_status
    assert access_logs[0]["method"] == "GET"
    assert access_logs[0]["path"] == "/_test/raise-domain"


@pytest.mark.unit
def test_validation_http_and_unhandled_errors_return_uniform_envelope_and_logs() -> None:
    stream = io.StringIO()
    logger = _make_logger(stream, name="framework_errors")
    app = create_app(container=MlServiceContainer(), logger=logger)

    @app.get("/_test/validate")
    async def validated_route(limit: int = Query(..., ge=1)) -> dict[str, int]:
        return {"limit": limit}

    @app.get("/_test/boom")
    async def exploding_route() -> dict[str, str]:
        raise RuntimeError("sensitive internal detail: db_file=/tmp/secret.db")

    with TestClient(app) as client:
        # 1. RequestValidationError -> 422
        r_val = client.get(
            "/_test/validate",
            params={"limit": "not-an-int"},
            headers={CORRELATION_ID_HEADER: "cid-val"},
        )
        assert r_val.status_code == 422
        assert r_val.headers[CORRELATION_ID_HEADER] == "cid-val"
        assert r_val.json()["error"]["code"] == REQUEST_VALIDATION_ERROR_CODE
        assert r_val.json()["error"]["correlation_id"] == "cid-val"
        assert len(r_val.json()["error"]["details"]["errors"]) >= 1

        # 2. Unknown route -> 404 NOT_FOUND
        r_404 = client.get("/does-not-exist", headers={CORRELATION_ID_HEADER: "cid-404"})
        assert r_404.status_code == 404
        assert r_404.headers[CORRELATION_ID_HEADER] == "cid-404"
        assert r_404.json()["error"]["code"] == "NOT_FOUND"

        # 3. Wrong method -> 405 METHOD_NOT_ALLOWED
        r_405 = client.post("/health", headers={CORRELATION_ID_HEADER: "cid-405"})
        assert r_405.status_code == 405
        assert r_405.headers[CORRELATION_ID_HEADER] == "cid-405"
        assert r_405.json()["error"]["code"] == "METHOD_NOT_ALLOWED"

        # 4. Unhandled exception -> 500 INTERNAL_SERVER_ERROR without leaking internals
        r_500 = client.get("/_test/boom", headers={CORRELATION_ID_HEADER: "cid-500"})
        assert r_500.status_code == 500
        assert r_500.headers[CORRELATION_ID_HEADER] == "cid-500"
        body_500 = r_500.json()
        assert body_500["error"]["code"] == INTERNAL_SERVER_ERROR_CODE
        assert body_500["error"]["correlation_id"] == "cid-500"
        assert "secret.db" not in body_500["error"]["message"]

    logs = _parse_json_logs(stream)
    unhandled_logs = [rec for rec in logs if rec["event"] == "unhandled_exception"]
    assert len(unhandled_logs) == 1
    assert unhandled_logs[0]["correlation_id"] == "cid-500"
    assert unhandled_logs[0]["error_code"] == INTERNAL_SERVER_ERROR_CODE

    access_by_cid = {rec["correlation_id"]: rec for rec in logs if rec["event"] == "http_access"}
    assert access_by_cid["cid-val"]["status"] == 422
    assert access_by_cid["cid-404"]["status"] == 404
    assert access_by_cid["cid-405"]["status"] == 405
    assert access_by_cid["cid-500"]["status"] == 500
