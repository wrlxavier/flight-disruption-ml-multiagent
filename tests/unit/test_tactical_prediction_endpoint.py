"""Unit and schema anti-leakage tests for ``POST /v1/predict/tactical`` (`M2-04`).

Uses pure in-memory fakes (zero file I/O, Polars, or MLflow) to verify:
1. Request/response schema contracts and all DoD fields.
2. Zero post-cutoff fields in Pydantic models, JSON Schema, OpenAPI spec, and
   serialized HTTP responses (plus ``extra="forbid"`` rejection).
3. Distinct HTTP status and stable error codes for unknown flight, ambiguous
   key, invalid criticality, malformed flight key, holdout firewall violation,
   request schema error, unloaded champion, and missing serving data/policy.
4. Criticality-dependent threshold ``t*`` and deterministic gate decisions.
"""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from common.correlation import CORRELATION_ID_HEADER
from common.logging import StructuredLogger, configure_logging
from common.settings import LogLevel
from flight_ml.application import ChampionModelInfo, PredictorResult
from flight_ml.domain import (
    FORBIDDEN_OBSERVATION_HELPER_COLUMNS,
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    ContextSnapshot,
    CriticalityThresholdPolicy,
    FeatureDriver,
    FlightKey,
    ObservationSource,
    ScheduledFlight,
    TimestampedObservation,
    TripCriticality,
    brt_wall_to_utc,
)
from flight_ml.presentation import (
    REQUEST_VALIDATION_ERROR_CODE,
    FeatureDriverResponse,
    MlServiceContainer,
    TacticalPredictionRequest,
    TacticalPredictionResponse,
    create_app,
)


class _InMemoryScheduleRepo:
    def __init__(self, flights: list[ScheduledFlight]) -> None:
        self._flights = list(flights)
        self.flight_count = len(self._flights)

    def find_by_flight_key(self, flight_key: FlightKey) -> tuple[ScheduledFlight, ...]:
        return tuple(f for f in self._flights if f.flight_key == flight_key)

    def list_scheduled_flights(
        self,
        *,
        start_utc: datetime,
        end_utc: datetime,
    ) -> tuple[ScheduledFlight, ...]:
        return tuple(f for f in self._flights if start_utc <= f.dep_sched_utc < end_utc)


class _InMemorySnapshotPort:
    feature_registry_version = "v1"

    def __init__(
        self,
        *,
        metar_missing: bool = False,
        historical_cancellation_rate: float | None = 0.032,
    ) -> None:
        self._metar_missing = metar_missing
        self._historical_cancellation_rate = historical_cancellation_rate

    def get_snapshot(self, flight: ScheduledFlight) -> ContextSnapshot:
        obs = TimestampedObservation(
            source=ObservationSource.ORIGIN_METAR,
            observed_at_utc=flight.cutoff_utc - timedelta(minutes=20),
            identifier=flight.origin_icao,
        )
        return ContextSnapshot.at_cutoff(
            flight=flight,
            observations=(obs,),
            features={"origin_ceiling_ft": 400.0, "dep_hour_brt": 10},
            metar_missing=self._metar_missing,
            historical_cancellation_rate=self._historical_cancellation_rate,
            feature_registry_version="v1",
        )


class _InMemoryPredictor:
    def __init__(
        self,
        *,
        probability: float = 0.14,
        model_version: str = "5",
        drivers: tuple[FeatureDriver, ...] | None = None,
    ) -> None:
        self._probability = probability
        self._model_version = model_version
        self._drivers = (
            drivers
            if drivers is not None
            else (
                FeatureDriver.from_contribution(
                    feature_name="origin_ceiling_ft",
                    feature_value=400.0,
                    contribution=0.72,
                    label="Low origin cloud ceiling",
                ),
                FeatureDriver.from_contribution(
                    feature_name="orig_dep_sev60_rate_2h",
                    feature_value=0.25,
                    contribution=0.41,
                    label="Origin severe departure delay rate (last 2h)",
                ),
                FeatureDriver.from_contribution(
                    feature_name="dep_hour_brt",
                    feature_value=10,
                    contribution=-0.12,
                    label="Scheduled departure hour (BRT)",
                ),
            )
        )

    def predict(self, snapshot: ContextSnapshot) -> PredictorResult:
        _ = snapshot
        return PredictorResult(
            calibrated_probability=self._probability,
            model_version=self._model_version,
            top_drivers=self._drivers,
            raw_score=-1.82,
        )


class _InMemoryModelRegistry:
    def __init__(self, champion: ChampionModelInfo | None) -> None:
        self._champion = champion

    def get_active_champion(self) -> ChampionModelInfo | None:
        return self._champion

    def reload_champion(self) -> ChampionModelInfo:
        if self._champion is None:
            raise LookupError("No champion registered.")
        return self._champion


def _make_flight(
    *,
    airline: str = "AZU",
    number: str = "2401",
    origin: str = "SBSP",
    dest: str = "SBRJ",
    dep_brt: tuple[int, int, int, int, int] = (2026, 4, 9, 10, 0),
    duration_min: int = 60,
) -> ScheduledFlight:
    dep_utc = brt_wall_to_utc(*dep_brt)
    return ScheduledFlight(
        airline_icao=airline,
        flight_number=number,
        origin_icao=origin,
        dest_icao=dest,
        dep_sched_utc=dep_utc,
        arr_sched_utc=dep_utc + timedelta(minutes=duration_min),
    )


def _make_policy() -> CriticalityThresholdPolicy:
    # t*(ROUTINE) = 0.20, t*(TIGHT_CONNECTION) = 0.10, t*(NON_POSTPONABLE_COMMITMENT) = 0.05
    return CriticalityThresholdPolicy.from_cost_map(
        {
            TripCriticality.ROUTINE: (1.0, 4.0),
            TripCriticality.TIGHT_CONNECTION: (1.0, 9.0),
            TripCriticality.NON_POSTPONABLE_COMMITMENT: (1.0, 19.0),
        }
    )


def _sample_champion(version: str = "5") -> ChampionModelInfo:
    return ChampionModelInfo(
        model_name="flight-disruption-t2h",
        version=version,
        alias="champion",
        model_uri="models:/flight-disruption-t2h@champion",
        feature_registry_version="v1",
        loaded_at_utc=datetime(2026, 4, 9, 8, 0, tzinfo=UTC),
    )


def _make_logger(stream: io.StringIO, *, name: str) -> StructuredLogger:
    return configure_logging(
        service="ml-api",
        level=LogLevel.INFO,
        stream=stream,
        logger_name=f"test.m2_04.{name}",
    )


def _collect_json_schema_property_names(schema: dict[str, Any]) -> set[str]:
    """Recursively collect every object property name in a JSON Schema / OpenAPI dict."""
    found: set[str] = set()

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            props = node.get("properties")
            if isinstance(props, dict):
                for prop_name, prop_schema in props.items():
                    found.add(str(prop_name))
                    _walk(prop_schema)
            for key, val in node.items():
                if key != "properties":
                    _walk(val)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(schema)
    return found


def _collect_payload_keys(payload: Any) -> set[str]:
    """Recursively collect every dict key present in a serialized JSON response."""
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


# ---------------------------------------------------------------------------
# 1. Success path, response completeness, threshold/gate & observability
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_predict_tactical_returns_all_required_fields_and_flips_gate_by_criticality() -> None:
    flight = _make_flight(dep_brt=(2026, 4, 9, 10, 0))
    stream = io.StringIO()
    logger = _make_logger(stream, name="success")
    container = MlServiceContainer(
        schedule_repo=_InMemoryScheduleRepo([flight]),
        snapshot_port=_InMemorySnapshotPort(
            metar_missing=True,
            historical_cancellation_rate=0.041,
        ),
        predictor=_InMemoryPredictor(probability=0.14, model_version="5"),
        model_registry=_InMemoryModelRegistry(_sample_champion(version="5")),
        threshold_policy=_make_policy(),
    )
    app = create_app(container=container, logger=logger)

    with TestClient(app) as client:
        # 1. routine -> t* = 0.20, p = 0.14 < 0.20 -> discarded
        r_routine = client.post(
            "/v1/predict/tactical",
            json={"flight_key": flight.flight_key.value, "criticality": "routine"},
            headers={CORRELATION_ID_HEADER: "cid-pred-routine"},
        )
        # 2. tight_connection (with whitespace/uppercase normalization) -> t* = 0.10 -> proceed
        r_tight = client.post(
            "/v1/predict/tactical",
            json={"flight_key": flight.flight_key.value, "criticality": "  TIGHT_CONNECTION  "},
            headers={CORRELATION_ID_HEADER: "cid-pred-tight"},
        )
        # 3. non_postponable_commitment -> t* = 0.05 -> proceed
        r_exec = client.post(
            "/v1/predict/tactical",
            json={
                "flight_key": flight.flight_key.value,
                "criticality": "non_postponable_commitment",
            },
            headers={CORRELATION_ID_HEADER: "cid-pred-exec"},
        )

    assert r_routine.status_code == 200
    assert r_routine.headers[CORRELATION_ID_HEADER] == "cid-pred-routine"
    body_routine = r_routine.json()
    assert body_routine["flight_key"] == flight.flight_key.value
    assert body_routine["criticality"] == "routine"
    assert body_routine["target"] == "y_sev60"
    assert body_routine["calibrated_probability"] == pytest.approx(0.14)
    assert body_routine["decision_threshold"] == pytest.approx(0.20)
    assert body_routine["gate_decision"] == "discarded"
    assert body_routine["metar_missing"] is True
    assert body_routine["historical_cancellation_rate"] == pytest.approx(0.041)
    assert datetime.fromisoformat(body_routine["cutoff_utc"]) == flight.cutoff_utc
    assert body_routine["model_version"] == "5"
    assert len(body_routine["top_drivers"]) == 3
    assert body_routine["top_drivers"][0] == {
        "feature_name": "origin_ceiling_ft",
        "feature_value": 400.0,
        "contribution": pytest.approx(0.72),
        "direction": "increases_risk",
        "label": "Low origin cloud ceiling",
    }

    assert r_tight.status_code == 200
    body_tight = r_tight.json()
    assert body_tight["criticality"] == "tight_connection"
    assert body_tight["decision_threshold"] == pytest.approx(0.10)
    assert body_tight["gate_decision"] == "proceed"

    assert r_exec.status_code == 200
    body_exec = r_exec.json()
    assert body_exec["criticality"] == "non_postponable_commitment"
    assert body_exec["decision_threshold"] == pytest.approx(0.05)
    assert body_exec["gate_decision"] == "proceed"
    assert (
        body_routine["decision_threshold"]
        > body_tight["decision_threshold"]
        > body_exec["decision_threshold"]
    )

    logs = [json.loads(line) for line in stream.getvalue().strip().splitlines()]
    pred_logs = [rec for rec in logs if rec["event"] == "tactical_prediction_completed"]
    assert len(pred_logs) == 3
    assert pred_logs[0]["correlation_id"] == "cid-pred-routine"
    assert pred_logs[0]["gate_decision"] == "discarded"
    assert pred_logs[0]["model_version"] == "5"
    assert pred_logs[1]["correlation_id"] == "cid-pred-tight"
    assert pred_logs[1]["gate_decision"] == "proceed"


# ---------------------------------------------------------------------------
# 2. Schema anti-leakage test (zero post-cutoff fields anywhere in contract)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_tactical_prediction_schema_and_openapi_contain_no_post_cutoff_fields() -> None:
    forbidden = {
        *(name.lower() for name in FORBIDDEN_POST_CUTOFF_FEATURE_NAMES),
        *(name.lower() for name in FORBIDDEN_OBSERVATION_HELPER_COLUMNS),
    }

    # 1. Direct Pydantic model fields
    response_fields = set(TacticalPredictionResponse.model_fields.keys())
    driver_fields = set(FeatureDriverResponse.model_fields.keys())
    all_model_fields = response_fields | driver_fields
    assert {f.lower() for f in all_model_fields}.isdisjoint(forbidden)
    assert not any(f.startswith("_") for f in all_model_fields)

    # 2. Generated JSON Schema (including nested $defs)
    json_schema_props = _collect_json_schema_property_names(
        TacticalPredictionResponse.model_json_schema()
    )
    assert {p.lower() for p in json_schema_props}.isdisjoint(forbidden)
    assert not any(p.startswith("_") for p in json_schema_props)

    # 3. FastAPI OpenAPI schema for POST /v1/predict/tactical
    app = create_app(container=MlServiceContainer())
    openapi = app.openapi()
    post_op = openapi["paths"]["/v1/predict/tactical"]["post"]
    assert "200" in post_op["responses"]
    schema_components = openapi["components"]["schemas"]
    for schema_name in ("TacticalPredictionResponse", "FeatureDriverResponse"):
        assert schema_name in schema_components
        props = _collect_json_schema_property_names(schema_components[schema_name])
        assert {p.lower() for p in props}.isdisjoint(forbidden)
        assert not any(p.startswith("_") for p in props)

    # 4. Runtime extra="forbid" rejects post-cutoff outcome fields
    valid_payload = {
        "flight_key": "AZU_2401_SBSP_SBRJ_20260409T1300Z",
        "criticality": "routine",
        "target": "y_sev60",
        "calibrated_probability": 0.12,
        "decision_threshold": 0.20,
        "gate_decision": "discarded",
        "metar_missing": False,
        "top_drivers": [],
        "historical_cancellation_rate": 0.02,
        "cutoff_utc": "2026-04-09T11:00:00Z",
        "model_version": "1",
    }
    parsed = TacticalPredictionResponse.model_validate(valid_payload)
    assert _collect_payload_keys(parsed.model_dump(mode="json")).isdisjoint(forbidden)

    for leaked_field, leaked_value in (
        ("arr_delay_min", 75),
        ("dep_act_utc", "2026-04-09T14:15:00Z"),
        ("is_cancelled", False),
        ("flight_status", "REALIZADO"),
        ("y_sev60", 1),
    ):
        with pytest.raises(ValidationError):
            TacticalPredictionResponse.model_validate({**valid_payload, leaked_field: leaked_value})

    # 5. Request model also enforces extra="forbid"
    with pytest.raises(ValidationError):
        TacticalPredictionRequest.model_validate(
            {
                "flight_key": "AZU_2401_SBSP_SBRJ_20260409T1300Z",
                "criticality": "routine",
                "arr_delay_min": 90,
            }
        )


@pytest.mark.unit
def test_predict_tactical_rejects_excess_or_forbidden_drivers_from_misbehaving_predictor() -> None:
    flight = _make_flight(dep_brt=(2026, 4, 9, 10, 0))

    # 1. >3 drivers -> 500 INVALID_PREDICTION
    four_drivers = tuple(
        FeatureDriver.from_contribution(
            feature_name=f"feat_{i}",
            feature_value=float(i),
            contribution=0.1 * (i + 1),
            label=f"Feature {i}",
        )
        for i in range(4)
    )
    app_too_many = create_app(
        container=MlServiceContainer(
            schedule_repo=_InMemoryScheduleRepo([flight]),
            snapshot_port=_InMemorySnapshotPort(),
            predictor=_InMemoryPredictor(drivers=four_drivers),
            model_registry=_InMemoryModelRegistry(_sample_champion()),
            threshold_policy=_make_policy(),
        )
    )
    with TestClient(app_too_many) as client:
        resp = client.post(
            "/v1/predict/tactical",
            json={"flight_key": flight.flight_key.value, "criticality": "routine"},
        )
    assert resp.status_code == 500
    assert resp.json()["error"]["code"] == "INVALID_PREDICTION"

    # 2. Forbidden post-cutoff feature name inside driver -> 422 POST_CUTOFF_FEATURE_LEAK
    leaky_driver = (
        FeatureDriver.from_contribution(
            feature_name="arr_delay_min",
            feature_value=95.0,
            contribution=2.5,
            label="Leaked arrival delay",
        ),
    )
    app_leaky = create_app(
        container=MlServiceContainer(
            schedule_repo=_InMemoryScheduleRepo([flight]),
            snapshot_port=_InMemorySnapshotPort(),
            predictor=_InMemoryPredictor(drivers=leaky_driver),
            model_registry=_InMemoryModelRegistry(_sample_champion()),
            threshold_policy=_make_policy(),
        )
    )
    with TestClient(app_leaky) as client:
        resp_leak = client.post(
            "/v1/predict/tactical",
            json={"flight_key": flight.flight_key.value, "criticality": "routine"},
        )
    assert resp_leak.status_code == 422
    assert resp_leak.json()["error"]["code"] == "POST_CUTOFF_FEATURE_LEAK"


# ---------------------------------------------------------------------------
# 3. Distinct error codes for every error path
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_predict_tactical_distinct_error_codes_for_all_error_paths() -> None:
    flight_ok = _make_flight(dep_brt=(2026, 4, 9, 10, 0), number="2401")
    flight_dup = _make_flight(dep_brt=(2026, 4, 9, 11, 0), number="9999")
    flight_missing = _make_flight(dep_brt=(2026, 4, 9, 12, 0), number="8888")
    flight_2025 = _make_flight(dep_brt=(2025, 11, 15, 10, 0), number="1111")

    container = MlServiceContainer(
        schedule_repo=_InMemoryScheduleRepo([flight_ok, flight_dup, flight_dup]),
        snapshot_port=_InMemorySnapshotPort(),
        predictor=_InMemoryPredictor(),
        model_registry=_InMemoryModelRegistry(_sample_champion()),
        threshold_policy=_make_policy(),
    )
    app = create_app(container=container)

    error_codes: dict[str, str] = {}
    with TestClient(app) as client:
        # 1. Unknown flight -> 404 FLIGHT_NOT_FOUND
        r_unknown = client.post(
            "/v1/predict/tactical",
            json={"flight_key": flight_missing.flight_key.value, "criticality": "routine"},
        )
        assert r_unknown.status_code == 404
        error_codes["unknown_flight"] = r_unknown.json()["error"]["code"]
        assert error_codes["unknown_flight"] == "FLIGHT_NOT_FOUND"

        # 2. Ambiguous key -> 409 AMBIGUOUS_FLIGHT_KEY
        r_ambig = client.post(
            "/v1/predict/tactical",
            json={"flight_key": flight_dup.flight_key.value, "criticality": "routine"},
        )
        assert r_ambig.status_code == 409
        error_codes["ambiguous_key"] = r_ambig.json()["error"]["code"]
        assert error_codes["ambiguous_key"] == "AMBIGUOUS_FLIGHT_KEY"

        # 3. Invalid criticality -> 422 INVALID_CRITICALITY
        r_crit = client.post(
            "/v1/predict/tactical",
            json={"flight_key": flight_ok.flight_key.value, "criticality": "vip_ultra"},
        )
        assert r_crit.status_code == 422
        error_codes["invalid_criticality"] = r_crit.json()["error"]["code"]
        assert error_codes["invalid_criticality"] == "INVALID_CRITICALITY"

        # 4. Malformed flight key -> 422 INVALID_FLIGHT
        r_bad_key = client.post(
            "/v1/predict/tactical",
            json={"flight_key": "NOT_A_FLIGHT_KEY", "criticality": "routine"},
        )
        assert r_bad_key.status_code == 422
        error_codes["malformed_key"] = r_bad_key.json()["error"]["code"]
        assert error_codes["malformed_key"] == "INVALID_FLIGHT"

        # 5. Non-holdout 2025 flight -> 403 HOLDOUT_FIREWALL_VIOLATION
        r_firewall = client.post(
            "/v1/predict/tactical",
            json={"flight_key": flight_2025.flight_key.value, "criticality": "routine"},
        )
        assert r_firewall.status_code == 403
        error_codes["holdout_firewall"] = r_firewall.json()["error"]["code"]
        assert error_codes["holdout_firewall"] == "HOLDOUT_FIREWALL_VIOLATION"

        # 6. Missing body field -> 422 REQUEST_VALIDATION_ERROR
        r_missing_field = client.post(
            "/v1/predict/tactical",
            json={"flight_key": flight_ok.flight_key.value},
        )
        assert r_missing_field.status_code == 422
        error_codes["schema_validation"] = r_missing_field.json()["error"]["code"]
        assert error_codes["schema_validation"] == REQUEST_VALIDATION_ERROR_CODE

    # 7. Unloaded champion model -> 503 MODEL_NOT_READY
    app_no_model = create_app(
        container=MlServiceContainer(
            schedule_repo=_InMemoryScheduleRepo([flight_ok]),
            snapshot_port=_InMemorySnapshotPort(),
            predictor=_InMemoryPredictor(),
            model_registry=_InMemoryModelRegistry(None),
            threshold_policy=_make_policy(),
        )
    )
    with TestClient(app_no_model) as client:
        r_no_model = client.post(
            "/v1/predict/tactical",
            json={"flight_key": flight_ok.flight_key.value, "criticality": "routine"},
        )
    assert r_no_model.status_code == 503
    error_codes["model_not_ready"] = r_no_model.json()["error"]["code"]
    assert error_codes["model_not_ready"] == "MODEL_NOT_READY"

    # 8. Uninitialized serving data -> 503 SERVICE_UNAVAILABLE
    app_no_data = create_app(
        container=MlServiceContainer(
            schedule_repo=None,
            snapshot_port=None,
            predictor=_InMemoryPredictor(),
            model_registry=_InMemoryModelRegistry(_sample_champion()),
            threshold_policy=_make_policy(),
        )
    )
    with TestClient(app_no_data) as client:
        r_no_data = client.post(
            "/v1/predict/tactical",
            json={"flight_key": flight_ok.flight_key.value, "criticality": "routine"},
        )
    assert r_no_data.status_code == 503
    error_codes["service_unavailable"] = r_no_data.json()["error"]["code"]
    assert error_codes["service_unavailable"] == "SERVICE_UNAVAILABLE"

    # Confirm all 8 error scenarios produce pairwise distinct error codes.
    assert len(set(error_codes.values())) == len(error_codes)
