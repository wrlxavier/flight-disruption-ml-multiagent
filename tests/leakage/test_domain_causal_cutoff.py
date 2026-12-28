"""Anti-leakage tests for M1-03 T-2 h causal cutoff and context snapshot invariants."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta, timezone

import pytest

from flight_ml.domain import (
    CAUSAL_CUTOFF_HORIZON,
    CAUSAL_CUTOFF_HOURS,
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    CausalCutoff,
    CausalCutoffViolationError,
    ContextSnapshot,
    InvalidProbabilityError,
    InvalidSnapshotError,
    InvalidTimestampError,
    ObservationSource,
    PostCutoffFeatureError,
    ScheduledFlight,
    TimestampedObservation,
    compute_cutoff_utc,
    ensure_utc_datetime,
)

BRT = timezone(timedelta(hours=-3))


def _sample_flight() -> ScheduledFlight:
    # 2026-04-09 12:00 BRT = 2026-04-09 15:00 UTC -> cutoff_utc = 2026-04-09 13:00 UTC.
    return ScheduledFlight(
        airline_icao="TAM",
        flight_number="3510",
        origin_icao="SBSP",
        dest_icao="SBCF",
        dep_sched_utc=datetime(2026, 4, 9, 15, 0, tzinfo=UTC),
        arr_sched_utc=datetime(2026, 4, 9, 16, 15, tzinfo=UTC),
    )


@pytest.mark.leakage
def test_cutoff_utc_equals_dep_sched_minus_two_hours_and_normalizes_tz() -> None:
    assert CAUSAL_CUTOFF_HOURS == 2
    assert timedelta(hours=2) == CAUSAL_CUTOFF_HORIZON

    # 2026-04-09 10:00 BRT == 2026-04-09 13:00 UTC -> cutoff = 2026-04-09 11:00 UTC.
    dep_brt = datetime(2026, 4, 9, 10, 0, tzinfo=BRT)
    cutoff = compute_cutoff_utc(dep_brt)
    assert cutoff == datetime(2026, 4, 9, 11, 0, tzinfo=UTC)
    assert cutoff.tzinfo is UTC

    # Year rollover: 2026-01-01 00:30 UTC -> 2025-12-31 22:30 UTC.
    dep_rollover = datetime(2026, 1, 1, 0, 30, tzinfo=UTC)
    assert compute_cutoff_utc(dep_rollover) == datetime(2025, 12, 31, 22, 30, tzinfo=UTC)

    cc = CausalCutoff.for_departure(dep_brt)
    assert cc.dep_sched_utc == datetime(2026, 4, 9, 13, 0, tzinfo=UTC)
    assert cc.cutoff_utc == datetime(2026, 4, 9, 11, 0, tzinfo=UTC)


@pytest.mark.leakage
def test_cutoff_rejects_naive_and_mismatched_timestamps() -> None:
    naive = datetime(2026, 4, 9, 15, 0)  # noqa: DTZ001
    with pytest.raises(InvalidTimestampError) as exc_info:
        ensure_utc_datetime(naive, field_name="dep_sched_utc")
    assert exc_info.value.code == "INVALID_TIMESTAMP"

    with pytest.raises(InvalidTimestampError):
        compute_cutoff_utc(naive)

    dep = datetime(2026, 4, 9, 15, 0, tzinfo=UTC)
    with pytest.raises(InvalidTimestampError, match="dep_sched_utc - 2h"):
        CausalCutoff(dep_sched_utc=dep, cutoff_utc=dep - timedelta(hours=1))


@pytest.mark.leakage
def test_causal_cutoff_boundary_at_microsecond_precision() -> None:
    dep = datetime(2026, 4, 9, 15, 0, tzinfo=UTC)
    cc = CausalCutoff.for_departure(dep)
    cutoff = cc.cutoff_utc  # 13:00:00.000000 UTC

    before = cutoff - timedelta(microseconds=1)
    at_cutoff = cutoff
    after = cutoff + timedelta(microseconds=1)

    assert cc.is_causal(before) is True
    assert cc.is_causal(at_cutoff) is True
    assert cc.is_causal(after) is False

    assert cc.assert_causal(before, source="origin_metar") == before
    assert cc.assert_causal(at_cutoff, source="origin_metar") == at_cutoff

    with pytest.raises(CausalCutoffViolationError) as exc_info:
        cc.assert_causal(after, source="origin_metar")
    err = exc_info.value
    assert err.code == "CAUSAL_CUTOFF_VIOLATION"
    assert err.cutoff_utc == cutoff
    assert err.observed_at_utc == after
    assert err.source == "origin_metar"
    assert err.excess == timedelta(microseconds=1)


@pytest.mark.leakage
def test_context_snapshot_accepts_pre_cutoff_and_at_cutoff_observations() -> None:
    flight = _sample_flight()
    cutoff = flight.cutoff_utc  # 2026-04-09 13:00 UTC

    snapshot = ContextSnapshot.at_cutoff(
        flight=flight,
        observations=(
            TimestampedObservation(
                source=ObservationSource.ORIGIN_METAR,
                observed_at_utc=cutoff,  # Exact equality is permitted.
                identifier="SBSP",
            ),
            TimestampedObservation(
                source=ObservationSource.DEST_METAR,
                observed_at_utc=datetime(2026, 4, 9, 9, 45, tzinfo=BRT),  # 12:45 UTC
                identifier="SBCF",
            ),
            TimestampedObservation(
                source=ObservationSource.NETWORK_DEPARTURE,
                observed_at_utc=cutoff - timedelta(minutes=5),
                identifier="SBSP_dep_delay_2h",
            ),
            TimestampedObservation(
                source=ObservationSource.HISTORICAL_STATS,
                observed_at_utc=cutoff - timedelta(days=30),
                identifier="route_30d",
            ),
        ),
        features={
            "origin_visibility_sm": 0.06,
            "origin_ceiling_ft": None,
            "has_fog_mist": True,
            "dep_hour_brt": 12,
            "route_id": "SBSP-SBCF",
        },
        metar_missing=False,
        historical_cancellation_rate=0.04,
        feature_registry_version="v1.0",
    )

    assert snapshot.cutoff_utc == cutoff
    assert snapshot.as_of_utc == cutoff
    assert snapshot.latest_observation_utc == cutoff
    assert snapshot.flight_key == flight.flight_key
    assert snapshot.features["origin_visibility_sm"] == 0.06

    # Snapshot features mapping is immutable.
    with pytest.raises(TypeError):
        snapshot.features["origin_visibility_sm"] = 10.0  # type: ignore[index]


@pytest.mark.leakage
@pytest.mark.parametrize(
    ("bad_offset", "source"),
    [
        (timedelta(microseconds=1), ObservationSource.ORIGIN_METAR),
        (timedelta(seconds=1), ObservationSource.DEST_METAR),
        (timedelta(minutes=1), ObservationSource.NETWORK_DEPARTURE),
        (timedelta(hours=1), ObservationSource.NETWORK_ARRIVAL),
        (timedelta(hours=2, minutes=1), ObservationSource.HISTORICAL_STATS),
    ],
)
def test_context_snapshot_rejects_any_observation_later_than_cutoff(
    bad_offset: timedelta,
    source: ObservationSource,
) -> None:
    flight = _sample_flight()
    cutoff = flight.cutoff_utc

    valid_obs = TimestampedObservation(
        source=ObservationSource.SCHEDULE,
        observed_at_utc=cutoff - timedelta(days=7),
    )
    leaked_obs = TimestampedObservation(
        source=source,
        observed_at_utc=cutoff + bad_offset,
        identifier="leaked_feed",
    )

    with pytest.raises(CausalCutoffViolationError) as exc_info:
        ContextSnapshot.at_cutoff(
            flight=flight,
            observations=(valid_obs, leaked_obs),
            features={"dep_hour_brt": 12},
            metar_missing=False,
        )
    err = exc_info.value
    assert err.code == "CAUSAL_CUTOFF_VIOLATION"
    assert err.cutoff_utc == cutoff
    assert err.observed_at_utc == cutoff + bad_offset
    assert err.excess == bad_offset
    assert f"{source.value}:leaked_feed" in err.source


@pytest.mark.leakage
def test_context_snapshot_rejects_non_utc_observation_whose_utc_instant_exceeds_cutoff() -> None:
    flight = _sample_flight()  # cutoff = 2026-04-09 13:00 UTC (10:00 BRT)
    leaked_brt = TimestampedObservation(
        source=ObservationSource.ORIGIN_METAR,
        observed_at_utc=datetime(2026, 4, 9, 10, 1, tzinfo=BRT),  # 13:01 UTC > 13:00 UTC
        identifier="SBSP",
    )

    with pytest.raises(CausalCutoffViolationError) as exc_info:
        ContextSnapshot.at_cutoff(
            flight=flight,
            observations=(leaked_brt,),
            features={"has_fog_mist": True},
            metar_missing=False,
        )
    assert exc_info.value.excess == timedelta(minutes=1)


@pytest.mark.leakage
def test_context_snapshot_enforces_as_of_utc_boundary() -> None:
    flight = _sample_flight()
    cutoff = flight.cutoff_utc

    # Snapshot stamped after T-2 h cutoff is rejected.
    with pytest.raises(CausalCutoffViolationError) as exc_info:
        ContextSnapshot(
            flight=flight,
            as_of_utc=cutoff + timedelta(seconds=1),
            observations=(),
            features={"dep_hour_brt": 12},
            metar_missing=True,
        )
    assert exc_info.value.source == "snapshot.as_of_utc"

    # Earlier snapshot (T-3 h) rejects observations stamped between T-3 h and T-2 h.
    earlier_as_of = cutoff - timedelta(hours=1)
    future_relative_to_as_of = TimestampedObservation(
        source=ObservationSource.ORIGIN_METAR,
        observed_at_utc=earlier_as_of + timedelta(minutes=10),
        identifier="SBSP",
    )
    with pytest.raises(CausalCutoffViolationError) as exc_info:
        ContextSnapshot(
            flight=flight,
            as_of_utc=earlier_as_of,
            observations=(future_relative_to_as_of,),
            features={"dep_hour_brt": 12},
            metar_missing=False,
        )
    assert exc_info.value.cutoff_utc == earlier_as_of
    assert exc_info.value.excess == timedelta(minutes=10)


@pytest.mark.leakage
@pytest.mark.parametrize("forbidden_name", sorted(FORBIDDEN_POST_CUTOFF_FEATURE_NAMES))
def test_context_snapshot_rejects_post_cutoff_outcome_and_target_features(
    forbidden_name: str,
) -> None:
    flight = _sample_flight()

    for variant in (forbidden_name, forbidden_name.upper()):
        with pytest.raises(PostCutoffFeatureError) as exc_info:
            ContextSnapshot.at_cutoff(
                flight=flight,
                observations=(),
                features={"dep_hour_brt": 12, variant: 1},
                metar_missing=True,
            )
        assert exc_info.value.code == "POST_CUTOFF_FEATURE_LEAK"
        assert variant in exc_info.value.forbidden_features


@pytest.mark.leakage
def test_context_snapshot_rejects_non_finite_features_and_invalid_rates() -> None:
    flight = _sample_flight()

    for bad_val in (math.nan, math.inf, -math.inf):
        with pytest.raises(InvalidSnapshotError):
            ContextSnapshot.at_cutoff(
                flight=flight,
                observations=(),
                features={"origin_visibility_sm": bad_val},
                metar_missing=True,
            )

    with pytest.raises(InvalidProbabilityError):
        ContextSnapshot.at_cutoff(
            flight=flight,
            observations=(),
            features={"dep_hour_brt": 12},
            metar_missing=True,
            historical_cancellation_rate=1.05,
        )

    with pytest.raises(InvalidSnapshotError):
        ContextSnapshot.at_cutoff(
            flight=flight,
            observations=(),
            features={"   ": 1.0},
            metar_missing=True,
        )
