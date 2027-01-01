"""Unit tests for M2-01 application ports, holdout firewall rules, and use cases.

Uses strictly in-memory fakes with zero file I/O, MLflow, or Polars imports.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from flight_ml.application import (
    GROUND_TRANSFER_NOT_VALIDATED_NOTICE,
    ChampionModelInfo,
    ContextSnapshotPort,
    FindBackupFlights,
    FindBackupFlightsRequest,
    ListReplayScenarios,
    ModelRegistryPort,
    PredictorPort,
    PredictorResult,
    PredictTactical,
    PredictTacticalRequest,
    ReplayScenarioDefinition,
    ScheduleRepositoryPort,
    assert_brt_date_in_holdout,
    assert_flight_in_holdout,
    assert_timestamp_in_holdout_window,
    assert_window_in_holdout,
)
from flight_ml.domain import (
    AmbiguousFlightKeyError,
    ContextSnapshot,
    CriticalityThresholdPolicy,
    FeatureDriver,
    FlightKey,
    FlightNotFoundError,
    GateDecision,
    HoldoutFirewallError,
    InvalidBackupSearchError,
    InvalidCriticalityError,
    InvalidFlightError,
    InvalidSnapshotError,
    ModelNotReadyError,
    ObservationSource,
    ScenarioNotFoundError,
    ScheduledFlight,
    TimestampedObservation,
    TripCriticality,
    brt_wall_to_utc,
)

# ---------------------------------------------------------------------------
# Pure in-memory fakes (no files, MLflow, or Polars)
# ---------------------------------------------------------------------------


class InMemoryScheduleRepository:
    """In-memory implementation of :class:`ScheduleRepositoryPort`."""

    def __init__(self, flights: list[ScheduledFlight]) -> None:
        self._flights = list(flights)

    def find_by_flight_key(self, flight_key: FlightKey) -> tuple[ScheduledFlight, ...]:
        return tuple(f for f in self._flights if f.flight_key == flight_key)

    def list_scheduled_flights(
        self,
        *,
        start_utc: datetime,
        end_utc: datetime,
    ) -> tuple[ScheduledFlight, ...]:
        return tuple(f for f in self._flights if start_utc <= f.dep_sched_utc < end_utc)


class InMemorySnapshotPort:
    """In-memory implementation of :class:`ContextSnapshotPort`."""

    def __init__(
        self,
        snapshots: dict[str, ContextSnapshot] | None = None,
        *,
        metar_missing: bool = False,
        historical_cancellation_rate: float = 0.025,
    ) -> None:
        self._snapshots = dict(snapshots or {})
        self._metar_missing = metar_missing
        self._historical_cancellation_rate = historical_cancellation_rate

    def get_snapshot(self, flight: ScheduledFlight) -> ContextSnapshot:
        key_str = flight.flight_key.value
        if key_str in self._snapshots:
            return self._snapshots[key_str]
        obs = TimestampedObservation(
            source=ObservationSource.ORIGIN_METAR,
            observed_at_utc=flight.cutoff_utc - timedelta(minutes=15),
            identifier=flight.origin_icao,
        )
        return ContextSnapshot.at_cutoff(
            flight=flight,
            observations=(obs,),
            features={"origin_ceiling_ft": 300.0, "dep_hour_brt": 10},
            metar_missing=self._metar_missing,
            historical_cancellation_rate=self._historical_cancellation_rate,
            feature_registry_version="v1",
        )


class InMemoryPredictor:
    """In-memory implementation of :class:`PredictorPort`."""

    def __init__(
        self,
        *,
        probability: float = 0.18,
        raw_score: float = -1.5,
        model_version: str = "3",
        drivers: tuple[FeatureDriver, ...] | None = None,
    ) -> None:
        self._probability = probability
        self._raw_score = raw_score
        self._model_version = model_version
        self._drivers = (
            drivers
            if drivers is not None
            else (
                FeatureDriver.from_contribution(
                    feature_name="origin_ceiling_ft",
                    feature_value=300.0,
                    contribution=0.82,
                    label="Low origin cloud ceiling",
                ),
            )
        )

    def predict(self, snapshot: ContextSnapshot) -> PredictorResult:
        _ = snapshot
        return PredictorResult(
            calibrated_probability=self._probability,
            model_version=self._model_version,
            top_drivers=self._drivers,
            raw_score=self._raw_score,
        )


class InMemoryModelRegistry:
    """In-memory implementation of :class:`ModelRegistryPort`."""

    def __init__(self, champion: ChampionModelInfo | None) -> None:
        self._champion = champion
        self.reload_calls = 0

    def get_active_champion(self) -> ChampionModelInfo | None:
        return self._champion

    def reload_champion(self) -> ChampionModelInfo:
        self.reload_calls += 1
        if self._champion is None:
            raise ModelNotReadyError("No champion registered.")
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
    # t*(ROUTINE) = 1/(1+4) = 0.20
    # t*(TIGHT_CONNECTION) = 1/(1+9) = 0.10
    # t*(NON_POSTPONABLE_COMMITMENT) = 1/(1+19) = 0.05
    return CriticalityThresholdPolicy.from_cost_map(
        {
            TripCriticality.ROUTINE: (1.0, 4.0),
            TripCriticality.TIGHT_CONNECTION: (1.0, 9.0),
            TripCriticality.NON_POSTPONABLE_COMMITMENT: (1.0, 19.0),
        }
    )


# ---------------------------------------------------------------------------
# Port protocol conformance & DTO tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_in_memory_fakes_satisfy_application_ports() -> None:
    champion = ChampionModelInfo(model_name="flight_delay_sev60", version="1")
    assert champion.model_uri == "models:/flight_delay_sev60@champion"
    assert isinstance(InMemoryScheduleRepository([]), ScheduleRepositoryPort)
    assert isinstance(InMemorySnapshotPort(), ContextSnapshotPort)
    assert isinstance(InMemoryPredictor(), PredictorPort)
    assert isinstance(InMemoryModelRegistry(champion), ModelRegistryPort)


# ---------------------------------------------------------------------------
# Holdout firewall application rules
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_holdout_firewall_accepts_2026_and_rejects_outside_window() -> None:
    valid_ts = brt_wall_to_utc(2026, 4, 9, 12, 0)
    assert assert_timestamp_in_holdout_window(valid_ts) == valid_ts
    assert assert_brt_date_in_holdout(date(2026, 1, 1)) == date(2026, 1, 1)
    assert assert_brt_date_in_holdout(date(2026, 10, 31)) == date(2026, 10, 31)

    flight_2026 = _make_flight(dep_brt=(2026, 6, 25, 8, 30))
    assert assert_flight_in_holdout(flight_2026) == flight_2026

    start_utc, end_utc = assert_window_in_holdout(
        brt_wall_to_utc(2026, 6, 24, 0, 0),
        brt_wall_to_utc(2026, 6, 27, 0, 0),
    )
    assert start_utc < end_utc

    with pytest.raises(HoldoutFirewallError) as exc_2025:
        assert_timestamp_in_holdout_window(brt_wall_to_utc(2025, 12, 31, 23, 59))
    assert exc_2025.value.code == "HOLDOUT_FIREWALL_VIOLATION"

    with pytest.raises(HoldoutFirewallError) as exc_post:
        assert_brt_date_in_holdout(date(2026, 11, 1))
    assert exc_post.value.code == "HOLDOUT_FIREWALL_VIOLATION"

    with pytest.raises(HoldoutFirewallError):
        assert_window_in_holdout(
            brt_wall_to_utc(2025, 12, 31, 0, 0),
            brt_wall_to_utc(2026, 1, 2, 0, 0),
        )


# ---------------------------------------------------------------------------
# Use Case 1: PredictTactical
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_predict_tactical_applies_criticality_threshold_and_preserves_metadata() -> None:
    flight = _make_flight(dep_brt=(2026, 4, 9, 14, 0))
    champion = ChampionModelInfo(
        model_name="flight_delay_sev60",
        version="7",
        loaded_at_utc=datetime(2026, 12, 26, 12, 0, tzinfo=UTC),
    )
    use_case = PredictTactical(
        schedule_repo=InMemoryScheduleRepository([flight]),
        snapshot_port=InMemorySnapshotPort(metar_missing=True, historical_cancellation_rate=0.042),
        predictor=InMemoryPredictor(probability=0.15, raw_score=-1.73, model_version="7"),
        threshold_policy=_make_policy(),
        model_registry=InMemoryModelRegistry(champion),
    )

    # Routine threshold is 0.20 -> 0.15 is DISCARDED
    routine_pred = use_case.execute(
        PredictTacticalRequest(flight_key=flight.flight_key.value, criticality="routine")
    )
    assert routine_pred.gate_decision is GateDecision.DISCARDED
    assert routine_pred.passes_gate is False
    assert routine_pred.threshold == pytest.approx(0.20)
    assert routine_pred.metar_missing is True
    assert routine_pred.historical_cancellation_rate == pytest.approx(0.042)
    assert routine_pred.cutoff_utc == flight.cutoff_utc
    assert routine_pred.model_version == "7"
    assert len(routine_pred.top_drivers) == 1

    # Tight connection threshold is 0.10 -> 0.15 is PROCEED
    tight_pred = use_case.execute(
        PredictTacticalRequest(
            flight_key=flight.flight_key,
            criticality=TripCriticality.TIGHT_CONNECTION,
        )
    )
    assert tight_pred.gate_decision is GateDecision.PROCEED
    assert tight_pred.passes_gate is True
    assert tight_pred.threshold == pytest.approx(0.10)


@pytest.mark.unit
def test_predict_tactical_distinct_error_codes() -> None:
    flight_2026 = _make_flight(dep_brt=(2026, 4, 9, 14, 0))
    dup_flight = _make_flight(dep_brt=(2026, 4, 9, 15, 0), number="9999")
    flight_2025 = _make_flight(dep_brt=(2025, 11, 15, 10, 0), number="1111")

    repo = InMemoryScheduleRepository([flight_2026, dup_flight, dup_flight, flight_2025])
    champion = ChampionModelInfo(model_name="flight_delay_sev60", version="1")
    use_case = PredictTactical(
        schedule_repo=repo,
        snapshot_port=InMemorySnapshotPort(),
        predictor=InMemoryPredictor(),
        threshold_policy=_make_policy(),
        model_registry=InMemoryModelRegistry(champion),
    )

    # 1. Malformed flight_key
    with pytest.raises(InvalidFlightError) as exc_bad_key:
        use_case.execute(PredictTacticalRequest(flight_key="NOT_A_KEY", criticality="routine"))
    assert exc_bad_key.value.code == "INVALID_FLIGHT"

    # 2. Invalid criticality
    with pytest.raises(InvalidCriticalityError) as exc_bad_crit:
        use_case.execute(
            PredictTacticalRequest(flight_key=flight_2026.flight_key.value, criticality="vip_ultra")
        )
    assert exc_bad_crit.value.code == "INVALID_CRITICALITY"

    # 3. Holdout firewall violation (2025 flight)
    with pytest.raises(HoldoutFirewallError) as exc_firewall:
        use_case.execute(
            PredictTacticalRequest(flight_key=flight_2025.flight_key.value, criticality="routine")
        )
    assert exc_firewall.value.code == "HOLDOUT_FIREWALL_VIOLATION"

    # 4. Unknown flight
    missing_key = _make_flight(dep_brt=(2026, 4, 9, 16, 0), number="8888").flight_key
    with pytest.raises(FlightNotFoundError) as exc_missing:
        use_case.execute(PredictTacticalRequest(flight_key=missing_key, criticality="routine"))
    assert exc_missing.value.code == "FLIGHT_NOT_FOUND"

    # 5. Ambiguous flight key
    with pytest.raises(AmbiguousFlightKeyError) as exc_ambiguous:
        use_case.execute(
            PredictTacticalRequest(flight_key=dup_flight.flight_key, criticality="routine")
        )
    assert exc_ambiguous.value.code == "AMBIGUOUS_FLIGHT_KEY"

    # 6. Model not ready
    unready_use_case = PredictTactical(
        schedule_repo=repo,
        snapshot_port=InMemorySnapshotPort(),
        predictor=InMemoryPredictor(),
        threshold_policy=_make_policy(),
        model_registry=InMemoryModelRegistry(None),
    )
    with pytest.raises(ModelNotReadyError) as exc_unready:
        unready_use_case.execute(
            PredictTacticalRequest(flight_key=flight_2026.flight_key, criticality="routine")
        )
    assert exc_unready.value.code == "MODEL_NOT_READY"

    # 7. Mismatched snapshot from adapter
    other_flight = _make_flight(dep_brt=(2026, 4, 9, 18, 0), number="7777")
    mismatched_snapshot = ContextSnapshot.at_cutoff(
        flight=other_flight,
        observations=(),
        features={},
        metar_missing=True,
    )
    bad_snapshot_use_case = PredictTactical(
        schedule_repo=repo,
        snapshot_port=InMemorySnapshotPort({flight_2026.flight_key.value: mismatched_snapshot}),
        predictor=InMemoryPredictor(),
        threshold_policy=_make_policy(),
        model_registry=InMemoryModelRegistry(champion),
    )
    with pytest.raises(InvalidSnapshotError) as exc_mismatch:
        bad_snapshot_use_case.execute(
            PredictTacticalRequest(flight_key=flight_2026.flight_key, criticality="routine")
        )
    assert exc_mismatch.value.code == "INVALID_SNAPSHOT"


# ---------------------------------------------------------------------------
# Use Case 2: ListReplayScenarios
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_list_replay_scenarios_orders_deterministically_and_filters_focus_airports() -> None:
    f_late = _make_flight(number="3002", origin="SBSP", dest="SBRJ", dep_brt=(2026, 4, 9, 16, 0))
    f_early_b = _make_flight(number="1002", origin="SBGR", dest="SBCF", dep_brt=(2026, 4, 9, 10, 0))
    f_early_a = _make_flight(number="1001", origin="SBSP", dest="SBRJ", dep_brt=(2026, 4, 9, 10, 0))
    f_other_airport = _make_flight(
        number="4001", origin="SBSV", dest="SBRF", dep_brt=(2026, 4, 9, 11, 0)
    )
    f_other_day = _make_flight(
        number="5001", origin="SBSP", dest="SBRJ", dep_brt=(2026, 4, 10, 10, 0)
    )

    scenario = ReplayScenarioDefinition(
        scenario_id="app_sp_2026_04_09",
        name="APP-SP Airspace Closure",
        description="Sao Paulo TMA closure crisis day.",
        start_date_brt=date(2026, 4, 9),
        end_date_brt=date(2026, 4, 9),
        focus_airports=("SBSP", "SBGR"),
        max_flights=2,
    )
    use_case = ListReplayScenarios(
        schedule_repo=InMemoryScheduleRepository(
            [f_late, f_early_b, f_early_a, f_other_airport, f_other_day]
        ),
        scenarios=(scenario,),
    )

    batches = use_case.execute(scenario_id="app_sp_2026_04_09")
    assert len(batches) == 1
    batch = batches[0]
    assert batch.total_matching_flights == 3
    assert [f.flight_number for f in batch.flights] == ["1001", "1002"]
    assert all(isinstance(f, ScheduledFlight) for f in batch.flights)

    with pytest.raises(ScenarioNotFoundError) as exc_missing:
        use_case.execute(scenario_id="unknown_scenario")
    assert exc_missing.value.code == "SCENARIO_NOT_FOUND"


@pytest.mark.unit
def test_list_replay_scenarios_enforces_holdout_firewall() -> None:
    scenario_2025 = ReplayScenarioDefinition(
        scenario_id="forbidden_2025",
        name="2025 Validation Day",
        description="Must be blocked by the server-side holdout firewall.",
        start_date_brt=date(2025, 12, 15),
        end_date_brt=date(2025, 12, 15),
    )
    use_case = ListReplayScenarios(
        schedule_repo=InMemoryScheduleRepository([]),
        scenarios=(scenario_2025,),
    )
    with pytest.raises(HoldoutFirewallError) as exc_info:
        use_case.execute()
    assert exc_info.value.code == "HOLDOUT_FIREWALL_VIOLATION"

    # Also verify firewall rejects a misbehaving repository returning a 2025 flight
    class LeakyScheduleRepo:
        def find_by_flight_key(self, flight_key: FlightKey) -> tuple[ScheduledFlight, ...]:
            _ = flight_key
            return ()

        def list_scheduled_flights(
            self, *, start_utc: datetime, end_utc: datetime
        ) -> tuple[ScheduledFlight, ...]:
            _ = (start_utc, end_utc)
            return (_make_flight(dep_brt=(2025, 8, 1, 10, 0)),)

    valid_scenario = ReplayScenarioDefinition(
        scenario_id="fog_2026",
        name="SBKP/SBSP Fog",
        description="Valid 2026 holdout scenario.",
        start_date_brt=date(2026, 6, 24),
        end_date_brt=date(2026, 6, 26),
    )
    leaky_use_case = ListReplayScenarios(
        schedule_repo=LeakyScheduleRepo(),
        scenarios=(valid_scenario,),
    )
    with pytest.raises(HoldoutFirewallError):
        leaky_use_case.execute()


# ---------------------------------------------------------------------------
# Use Case 3: FindBackupFlights
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_find_backup_flights_window_boundaries_and_metropolitan_flexibility() -> None:
    target = _make_flight(
        airline="GLO",
        number="1000",
        origin="SBSP",
        dest="SBRJ",
        dep_brt=(2026, 4, 9, 12, 0),
    )
    # Boundaries around [13:00, 18:00] BRT
    too_early = _make_flight(
        airline="GLO",
        number="1001",
        origin="SBSP",
        dest="SBRJ",
        dep_brt=(2026, 4, 9, 12, 59),
    )
    exact_min_same_airport = _make_flight(
        airline="TAM",
        number="1002",
        origin="SBSP",
        dest="SBRJ",
        dep_brt=(2026, 4, 9, 13, 0),
    )
    metro_origin_and_dest = _make_flight(
        airline="AZU",
        number="1003",
        origin="SBGR",
        dest="SBGL",
        dep_brt=(2026, 4, 9, 14, 0),
    )
    exact_max_same_airport = _make_flight(
        airline="TAM",
        number="1004",
        origin="SBSP",
        dest="SBRJ",
        dep_brt=(2026, 4, 9, 18, 0),
    )
    too_late = _make_flight(
        airline="TAM",
        number="1005",
        origin="SBSP",
        dest="SBRJ",
        dep_brt=(2026, 4, 9, 18, 1),
    )
    different_route = _make_flight(
        airline="TAM",
        number="1006",
        origin="SBSP",
        dest="SBCF",
        dep_brt=(2026, 4, 9, 14, 0),
    )

    repo = InMemoryScheduleRepository(
        [
            target,
            too_early,
            exact_min_same_airport,
            metro_origin_and_dest,
            exact_max_same_airport,
            too_late,
            different_route,
        ]
    )
    use_case = FindBackupFlights(schedule_repo=repo)

    # With metropolitan flexibility enabled: exact matches first, then metro alternative
    result_metro = use_case.execute(
        FindBackupFlightsRequest(flight_key=target.flight_key, allow_metropolitan=True)
    )
    assert [c.flight.flight_number for c in result_metro.candidates] == ["1002", "1004", "1003"]
    assert result_metro.candidates[0].departure_delta_minutes == 60
    assert result_metro.candidates[0].requires_airport_change is False
    assert result_metro.candidates[1].departure_delta_minutes == 360
    assert result_metro.candidates[2].requires_airport_change is True
    assert result_metro.candidates[2].origin_airport_changed is True
    assert result_metro.candidates[2].dest_airport_changed is True
    assert result_metro.candidates[2].ground_transfer_validated is False
    assert result_metro.overnight_stay_required is False
    assert result_metro.ground_transfer_notice == GROUND_TRANSFER_NOT_VALIDATED_NOTICE

    # With metropolitan flexibility disabled: only exact SBSP->SBRJ matches
    result_exact = use_case.execute(
        FindBackupFlightsRequest(flight_key=target.flight_key, allow_metropolitan=False)
    )
    assert [c.flight.flight_number for c in result_exact.candidates] == ["1002", "1004"]


@pytest.mark.unit
def test_find_backup_flights_overnight_rule_and_same_day_brt_cutoff() -> None:
    evening_1800 = _make_flight(
        number="2000", origin="SBSP", dest="SBCF", dep_brt=(2026, 9, 26, 18, 0)
    )
    pre_evening_1759 = _make_flight(
        number="2001", origin="SBSP", dest="SBCF", dep_brt=(2026, 9, 26, 17, 59)
    )
    # Departs 2026-09-27 00:05 BRT (within +6h of 18:05, but next BRT calendar day -> excluded!)
    next_day_flight = _make_flight(
        number="2002", origin="SBSP", dest="SBCF", dep_brt=(2026, 9, 27, 0, 5)
    )
    late_evening_2100 = _make_flight(
        number="2003", origin="SBSP", dest="SBCF", dep_brt=(2026, 9, 26, 21, 0)
    )

    repo = InMemoryScheduleRepository(
        [evening_1800, pre_evening_1759, next_day_flight, late_evening_2100]
    )
    use_case = FindBackupFlights(schedule_repo=repo)

    # 18:00 BRT has 21:00 BRT alternative -> no overnight required
    res_1800 = use_case.execute(FindBackupFlightsRequest(flight_key=evening_1800.flight_key))
    assert [c.flight.flight_number for c in res_1800.candidates] == ["2003"]
    assert res_1800.overnight_stay_required is False

    # 21:00 BRT has only a next-BRT-day flight -> 0 same-day candidates -> overnight required
    res_2100 = use_case.execute(FindBackupFlightsRequest(flight_key=late_evening_2100.flight_key))
    assert res_2100.candidates == ()
    assert res_2100.overnight_stay_required is True

    # 17:59 BRT with no same-day candidates -> overnight NOT required (< 18h BRT)
    repo_no_alt = InMemoryScheduleRepository([pre_evening_1759])
    res_1759 = FindBackupFlights(schedule_repo=repo_no_alt).execute(
        FindBackupFlightsRequest(flight_key=pre_evening_1759.flight_key)
    )
    assert res_1759.candidates == ()
    assert res_1759.overnight_stay_required is False


@pytest.mark.unit
def test_find_backup_flights_errors_and_firewall() -> None:
    flight_2025 = _make_flight(dep_brt=(2025, 5, 10, 12, 0))
    use_case = FindBackupFlights(schedule_repo=InMemoryScheduleRepository([flight_2025]))

    with pytest.raises(HoldoutFirewallError) as exc_fw:
        use_case.execute(FindBackupFlightsRequest(flight_key=flight_2025.flight_key))
    assert exc_fw.value.code == "HOLDOUT_FIREWALL_VIOLATION"

    missing_2026 = _make_flight(dep_brt=(2026, 4, 9, 12, 0)).flight_key
    with pytest.raises(FlightNotFoundError) as exc_missing:
        use_case.execute(FindBackupFlightsRequest(flight_key=missing_2026))
    assert exc_missing.value.code == "FLIGHT_NOT_FOUND"

    with pytest.raises(InvalidBackupSearchError) as exc_bad_params:
        FindBackupFlightsRequest(
            flight_key=missing_2026,
            min_offset_hours=4.0,
            max_offset_hours=2.0,
        )
    assert exc_bad_params.value.code == "INVALID_BACKUP_SEARCH"
