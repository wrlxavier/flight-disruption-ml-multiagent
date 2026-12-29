"""Unit tests for M1-03 domain entities and value objects.

Covers :class:`FlightKey`, :class:`ScheduledFlight`, :class:`FeatureDriver`,
and :class:`TacticalPrediction` invariants and rejection cases.
"""

from __future__ import annotations

import dataclasses
import math
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest

from flight_ml.domain import (
    ContextSnapshot,
    DecisionThreshold,
    DriverDirection,
    FeatureDriver,
    FlightKey,
    GateDecision,
    InvalidFlightError,
    InvalidPredictionError,
    InvalidProbabilityError,
    InvalidTimestampError,
    ObservationSource,
    ScheduledFlight,
    TacticalPrediction,
    TargetName,
    TimestampedObservation,
    TripCriticality,
)

BRT = timezone(timedelta(hours=-3))


def _sample_flight() -> ScheduledFlight:
    return ScheduledFlight(
        airline_icao="glo",
        flight_number=" 7756 ",
        origin_icao="sbmo",
        dest_icao="sbjp",
        dep_sched_utc=datetime(2026, 11, 1, 1, 0, tzinfo=BRT),  # 2026-11-01 04:00 UTC
        arr_sched_utc=datetime(2026, 11, 1, 2, 15, tzinfo=BRT),  # 2026-11-01 05:15 UTC
        equipment_model=" b738 ",
        seat_count=186,
        codeshare="   ",
    )


@pytest.mark.unit
def test_flight_key_formatting_parsing_and_vra_parity() -> None:
    key = FlightKey(
        airline_icao="glo",
        flight_number="7756",
        origin_icao="sbmo",
        dest_icao="sbjp",
        dep_sched_utc=datetime(2026, 11, 1, 1, 0, tzinfo=BRT),
    )
    assert key.value == "GLO_7756_SBMO_SBJP_20261101T0400Z"
    assert str(key) == "GLO_7756_SBMO_SBJP_20261101T0400Z"
    assert key.dep_sched_utc == datetime(2026, 11, 1, 4, 0, tzinfo=UTC)
    assert FlightKey.parse(key.value) == key


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "GLO_7756_SBMO_SBJP",
        "GLO_7756_SBMO_SBJP_20261101T0400Z_EXTRA",
        "GLO_7756_SBMO_SBMO_20261101T0400Z",
        "G_7756_SBMO_SBJP_20261101T0400Z",
        "GLO_7756_SBM_SBJP_20261101T0400Z",
        "GLO_7756_SBMO_SBJP_NOTADATE",
        12345,
    ],
)
def test_flight_key_parse_rejects_malformed_keys(bad_key: Any) -> None:
    with pytest.raises(InvalidFlightError) as exc_info:
        FlightKey.parse(bad_key)
    assert exc_info.value.code == "INVALID_FLIGHT"


@pytest.mark.unit
def test_scheduled_flight_properties_normalization_and_structural_purity() -> None:
    flight = _sample_flight()
    assert flight.airline_icao == "GLO"
    assert flight.flight_number == "7756"
    assert flight.origin_icao == "SBMO"
    assert flight.dest_icao == "SBJP"
    assert flight.dep_sched_utc == datetime(2026, 11, 1, 4, 0, tzinfo=UTC)
    assert flight.arr_sched_utc == datetime(2026, 11, 1, 5, 15, tzinfo=UTC)
    assert flight.equipment_model == "B738"
    assert flight.seat_count == 186
    assert flight.codeshare is None

    assert flight.flight_key.value == "GLO_7756_SBMO_SBJP_20261101T0400Z"
    assert flight.route == "SBMO-SBJP"
    assert flight.cutoff_utc == datetime(2026, 11, 1, 2, 0, tzinfo=UTC)
    assert flight.causal_cutoff.cutoff_utc == datetime(2026, 11, 1, 2, 0, tzinfo=UTC)
    assert flight.scheduled_duration == timedelta(minutes=75)
    assert flight.scheduled_duration_minutes == 75.0

    # ScheduledFlight structurally carries no post-cutoff outcome fields.
    field_names = {f.name for f in dataclasses.fields(ScheduledFlight)}
    assert field_names.isdisjoint(
        {
            "dep_act_utc",
            "arr_act_utc",
            "dep_delay_min",
            "arr_delay_min",
            "dur_act_min",
            "flight_status",
            "is_cancelled",
            "y_sev60",
            "y_sev45",
            "y_del15",
        }
    )


@pytest.mark.unit
def test_scheduled_flight_rejects_invalid_invariants() -> None:
    dep = datetime(2026, 6, 25, 12, 0, tzinfo=UTC)
    arr = datetime(2026, 6, 25, 13, 30, tzinfo=UTC)

    # Arrival not strictly after departure.
    for bad_arr in (dep, dep - timedelta(minutes=1)):
        with pytest.raises(InvalidFlightError, match="strictly after"):
            ScheduledFlight(
                airline_icao="AZU",
                flight_number="4012",
                origin_icao="SBKP",
                dest_icao="SBSP",
                dep_sched_utc=dep,
                arr_sched_utc=bad_arr,
            )

    # Same origin and destination.
    with pytest.raises(InvalidFlightError, match="must differ"):
        ScheduledFlight(
            airline_icao="AZU",
            flight_number="4012",
            origin_icao="SBKP",
            dest_icao="SBKP",
            dep_sched_utc=dep,
            arr_sched_utc=arr,
        )

    # Timezone-naive timestamps rejected.
    with pytest.raises(InvalidTimestampError):
        ScheduledFlight(
            airline_icao="AZU",
            flight_number="4012",
            origin_icao="SBKP",
            dest_icao="SBCF",
            dep_sched_utc=datetime(2026, 6, 25, 12, 0),  # noqa: DTZ001
            arr_sched_utc=arr,
        )

    # Non-positive or bool seat_count rejected.
    for bad_seats in (0, -10, True):
        with pytest.raises(InvalidFlightError, match="seat_count"):
            ScheduledFlight(
                airline_icao="AZU",
                flight_number="4012",
                origin_icao="SBKP",
                dest_icao="SBCF",
                dep_sched_utc=dep,
                arr_sched_utc=arr,
                seat_count=bad_seats,
            )


@pytest.mark.unit
def test_feature_driver_direction_and_validation() -> None:
    pos = FeatureDriver.from_contribution(
        feature_name="origin_ceiling_ft",
        feature_value=100.0,
        contribution=0.85,
        label="Low cloud ceiling at origin",
    )
    assert pos.direction is DriverDirection.INCREASES_RISK

    neg = FeatureDriver.from_contribution(
        feature_name="origin_visibility_sm",
        feature_value=6.21,
        contribution=-0.42,
        label="Clear prevailing visibility at origin",
    )
    assert neg.direction is DriverDirection.DECREASES_RISK

    neutral = FeatureDriver.from_contribution(
        feature_name="is_holiday",
        feature_value=False,
        contribution=0.0,
        label="National holiday indicator",
    )
    assert neutral.direction is DriverDirection.NEUTRAL

    # Mismatched direction vs sign rejected.
    with pytest.raises(InvalidPredictionError, match="inconsistent"):
        FeatureDriver(
            feature_name="origin_ceiling_ft",
            feature_value=100.0,
            contribution=0.85,
            direction=DriverDirection.DECREASES_RISK,
            label="Low cloud ceiling at origin",
        )

    # Non-finite contribution, bool contribution, or blank names rejected.
    with pytest.raises(InvalidPredictionError):
        FeatureDriver.from_contribution(
            feature_name="origin_ceiling_ft",
            feature_value=100.0,
            contribution=math.nan,
            label="Low cloud ceiling",
        )
    with pytest.raises(InvalidPredictionError):
        FeatureDriver.from_contribution(
            feature_name="origin_ceiling_ft",
            feature_value=100.0,
            contribution=True,
            label="Low cloud ceiling",
        )
    with pytest.raises(InvalidPredictionError):
        FeatureDriver.from_contribution(
            feature_name="   ",
            feature_value=100.0,
            contribution=0.2,
            label="Low cloud ceiling",
        )
    with pytest.raises(InvalidPredictionError):
        FeatureDriver.from_contribution(
            feature_name="origin_ceiling_ft",
            feature_value=math.inf,
            contribution=0.2,
            label="Low cloud ceiling",
        )


@pytest.mark.unit
def test_tactical_prediction_from_snapshot_gate_boundaries() -> None:
    flight = _sample_flight()
    snapshot = ContextSnapshot.at_cutoff(
        flight=flight,
        observations=(
            TimestampedObservation(
                source=ObservationSource.ORIGIN_METAR,
                observed_at_utc=flight.cutoff_utc - timedelta(minutes=15),
                identifier="SBMO",
            ),
        ),
        features={"origin_visibility_sm": 0.19, "has_fog_mist": True},
        metar_missing=False,
        historical_cancellation_rate=0.025,
    )
    threshold = DecisionThreshold.from_costs(
        TripCriticality.TIGHT_CONNECTION,
        cost_fp=1.0,
        cost_fn=9.0,  # t* = 0.10
    )
    drivers = (
        FeatureDriver.from_contribution(
            feature_name="origin_visibility_sm",
            feature_value=0.19,
            contribution=1.12,
            label="Severe fog visibility at origin",
        ),
        FeatureDriver.from_contribution(
            feature_name="has_fog_mist",
            feature_value=True,
            contribution=0.64,
            label="Fog/mist reported in METAR",
        ),
    )

    # Strictly below t* -> DISCARDED.
    discarded = TacticalPrediction.from_snapshot(
        snapshot=snapshot,
        calibrated_probability=0.0999,
        decision_threshold=threshold,
        model_version="v3",
        top_drivers=drivers,
        raw_score=-2.15,
    )
    assert discarded.gate_decision is GateDecision.DISCARDED
    assert discarded.passes_gate is False
    assert discarded.criticality is TripCriticality.TIGHT_CONNECTION
    assert math.isclose(discarded.threshold, 0.10, rel_tol=1e-12)
    assert discarded.target is TargetName.Y_SEV60
    assert discarded.historical_cancellation_rate == 0.025
    assert discarded.metar_missing is False

    # Exactly equal to t* -> PROCEED.
    at_boundary = TacticalPrediction.from_snapshot(
        snapshot=snapshot,
        calibrated_probability=0.10,
        decision_threshold=threshold,
        model_version="v3",
        top_drivers=drivers,
    )
    assert at_boundary.gate_decision is GateDecision.PROCEED
    assert at_boundary.passes_gate is True


@pytest.mark.unit
def test_tactical_prediction_rejects_inconsistent_or_invalid_fields() -> None:
    flight = _sample_flight()
    threshold = DecisionThreshold.from_costs(
        TripCriticality.NON_POSTPONABLE_COMMITMENT,
        cost_fp=1.0,
        cost_fn=19.0,  # t* = 0.05
    )

    # Gate decision contradicts probability vs t*.
    with pytest.raises(InvalidPredictionError, match="gate_decision") as exc_info:
        TacticalPrediction(
            flight_key=flight.flight_key,
            cutoff_utc=flight.cutoff_utc,
            calibrated_probability=0.02,
            decision_threshold=threshold,
            gate_decision=GateDecision.PROCEED,
            metar_missing=False,
            model_version="v1",
        )
    assert exc_info.value.code == "INVALID_PREDICTION"

    with pytest.raises(InvalidPredictionError, match="gate_decision"):
        TacticalPrediction(
            flight_key=flight.flight_key,
            cutoff_utc=flight.cutoff_utc,
            calibrated_probability=0.05,
            decision_threshold=threshold,
            gate_decision=GateDecision.DISCARDED,
            metar_missing=False,
            model_version="v1",
        )

    # cutoff_utc does not match flight_key.dep_sched_utc - 2h.
    with pytest.raises(InvalidPredictionError, match="cutoff_utc"):
        TacticalPrediction(
            flight_key=flight.flight_key,
            cutoff_utc=flight.cutoff_utc + timedelta(minutes=1),
            calibrated_probability=0.10,
            decision_threshold=threshold,
            gate_decision=GateDecision.PROCEED,
            metar_missing=False,
            model_version="v1",
        )

    # Duplicate feature driver names rejected.
    dup_driver = FeatureDriver.from_contribution(
        feature_name="has_fog_mist",
        feature_value=True,
        contribution=0.5,
        label="Fog/mist",
    )
    with pytest.raises(InvalidPredictionError, match="Duplicate"):
        TacticalPrediction(
            flight_key=flight.flight_key,
            cutoff_utc=flight.cutoff_utc,
            calibrated_probability=0.10,
            decision_threshold=threshold,
            gate_decision=GateDecision.PROCEED,
            metar_missing=False,
            model_version="v1",
            top_drivers=(dup_driver, dup_driver),
        )

    # Invalid probability, blank model version, non-finite raw score rejected.
    with pytest.raises(InvalidProbabilityError):
        TacticalPrediction(
            flight_key=flight.flight_key,
            cutoff_utc=flight.cutoff_utc,
            calibrated_probability=1.2,
            decision_threshold=threshold,
            gate_decision=GateDecision.PROCEED,
            metar_missing=False,
            model_version="v1",
        )

    with pytest.raises(InvalidPredictionError, match="model_version"):
        TacticalPrediction(
            flight_key=flight.flight_key,
            cutoff_utc=flight.cutoff_utc,
            calibrated_probability=0.10,
            decision_threshold=threshold,
            gate_decision=GateDecision.PROCEED,
            metar_missing=False,
            model_version="   ",
        )

    with pytest.raises(InvalidPredictionError, match="raw_score"):
        TacticalPrediction(
            flight_key=flight.flight_key,
            cutoff_utc=flight.cutoff_utc,
            calibrated_probability=0.10,
            decision_threshold=threshold,
            gate_decision=GateDecision.PROCEED,
            metar_missing=False,
            model_version="v1",
            raw_score=math.nan,
        )
