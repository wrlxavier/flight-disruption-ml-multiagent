"""Application-layer use cases for the ML engine (`M2-01`).

Implements the three core Layer 1 use cases strictly over application ports and
domain entities:

1. :class:`PredictTactical` — resolves a scheduled flight, enforces the 2026
   holdout firewall, builds its T-2 h :class:`ContextSnapshot`, invokes
   :class:`PredictorPort`, applies the criticality-specific asymmetric cost
   threshold ``t*``, and returns a validated :class:`TacticalPrediction`.
2. :class:`ListReplayScenarios` — enforces the 2026 holdout firewall on every
   replay scenario window and flight, returning deterministic, ordered batches
   from the scheduled population with zero post-cutoff outcome fields.
3. :class:`FindBackupFlights` — searches same-day scheduled alternatives within
   ``[dep_sched + 1 h, dep_sched + 6 h]`` with SP/RJ metropolitan flexibility,
   flags airport changes without claiming validated ground-transfer times, and
   flags overnight stay requirements for evening departures (>= 18h BRT) with
   no same-day alternative.

Allowed dependencies:
    Python standard library and ``flight_ml.domain`` only.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from flight_ml.application.holdout_firewall import (
    assert_brt_date_in_holdout,
    assert_flight_in_holdout,
    assert_timestamp_in_holdout_window,
    assert_window_in_holdout,
)
from flight_ml.application.ports import (
    ContextSnapshotPort,
    ModelRegistryPort,
    PredictorPort,
    ScheduleRepositoryPort,
)
from flight_ml.domain import (
    RJ_METRO_ICAOS,
    SP_METRO_ICAOS,
    AmbiguousFlightKeyError,
    CriticalityThresholdPolicy,
    FlightKey,
    FlightNotFoundError,
    InvalidBackupSearchError,
    InvalidSnapshotError,
    ModelNotReadyError,
    ScenarioNotFoundError,
    ScheduledFlight,
    TacticalPrediction,
    TripCriticality,
    VersionedThresholdPolicy,
    brt_wall_to_utc,
    utc_to_brt,
)

DEFAULT_BACKUP_MIN_OFFSET_HOURS: float = 1.0
DEFAULT_BACKUP_MAX_OFFSET_HOURS: float = 6.0
OVERNIGHT_DEPARTURE_HOUR_BRT: int = 18
GROUND_TRANSFER_NOT_VALIDATED_NOTICE: str = (
    "Ground-transfer time between metropolitan airports is not validated; "
    "verify terminal transfer feasibility before rebooking."
)

_METROPOLITAN_GROUPS: tuple[frozenset[str], ...] = (SP_METRO_ICAOS, RJ_METRO_ICAOS)


def _metropolitan_airports_for(icao: str, *, allow_metropolitan: bool) -> frozenset[str]:
    """Return the set of acceptable ICAO codes for ``icao``."""
    if not allow_metropolitan:
        return frozenset({icao})
    for group in _METROPOLITAN_GROUPS:
        if icao in group:
            return group
    return frozenset({icao})


def _resolve_unique_flight(
    schedule_repo: ScheduleRepositoryPort,
    flight_key: FlightKey,
) -> ScheduledFlight:
    """Resolve a single scheduled flight or raise a distinct domain error."""
    matches = schedule_repo.find_by_flight_key(flight_key)
    if len(matches) == 0:
        raise FlightNotFoundError(f"No scheduled flight found for flight_key {flight_key.value!r}.")
    if len(matches) > 1:
        raise AmbiguousFlightKeyError(
            f"Ambiguous flight_key {flight_key.value!r}: matched {len(matches)} scheduled records."
        )
    return matches[0]


# ---------------------------------------------------------------------------
# Use Case 1: PredictTactical
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PredictTacticalRequest:
    """Input command for :class:`PredictTactical`."""

    flight_key: str | FlightKey
    criticality: str | TripCriticality

    def resolved_flight_key(self) -> FlightKey:
        """Return a validated :class:`FlightKey`."""
        if isinstance(self.flight_key, FlightKey):
            return self.flight_key
        return FlightKey.parse(self.flight_key)

    def resolved_criticality(self) -> TripCriticality:
        """Return a validated :class:`TripCriticality`."""
        if isinstance(self.criticality, TripCriticality):
            return self.criticality
        return TripCriticality.from_str(self.criticality)


class PredictTactical:
    """Compute a calibrated, explained, firewall-checked T-2 h prediction."""

    def __init__(
        self,
        *,
        schedule_repo: ScheduleRepositoryPort,
        snapshot_port: ContextSnapshotPort,
        predictor: PredictorPort,
        threshold_policy: CriticalityThresholdPolicy | VersionedThresholdPolicy,
        model_registry: ModelRegistryPort | None = None,
        enforce_holdout_firewall: bool = True,
    ) -> None:
        self._schedule_repo = schedule_repo
        self._snapshot_port = snapshot_port
        self._predictor = predictor
        self._threshold_policy = threshold_policy
        self._model_registry = model_registry
        self._enforce_holdout_firewall = enforce_holdout_firewall

    def execute(self, request: PredictTacticalRequest) -> TacticalPrediction:
        """Execute tactical disruption prediction for one scheduled flight."""
        flight_key = request.resolved_flight_key()
        criticality = request.resolved_criticality()

        if self._enforce_holdout_firewall:
            assert_timestamp_in_holdout_window(flight_key.dep_sched_utc)

        if self._model_registry is not None:
            champion = self._model_registry.get_active_champion()
            if champion is None:
                raise ModelNotReadyError(
                    "No active @champion model is loaded; tactical inference is unavailable."
                )

        flight = _resolve_unique_flight(self._schedule_repo, flight_key)

        if self._enforce_holdout_firewall:
            assert_flight_in_holdout(flight)

        snapshot = self._snapshot_port.get_snapshot(flight)
        if snapshot.flight_key != flight.flight_key:
            raise InvalidSnapshotError(
                f"ContextSnapshot flight_key {snapshot.flight_key.value!r} does not match "
                f"requested flight_key {flight.flight_key.value!r}."
            )

        decision_threshold = self._threshold_policy.for_criticality(criticality)
        result = self._predictor.predict(snapshot)

        return TacticalPrediction.from_snapshot(
            snapshot=snapshot,
            calibrated_probability=result.calibrated_probability,
            decision_threshold=decision_threshold,
            model_version=result.model_version,
            target=result.target,
            top_drivers=result.top_drivers,
            raw_score=result.raw_score,
        )


# ---------------------------------------------------------------------------
# Use Case 2: ListReplayScenarios
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReplayScenarioDefinition:
    """Declarative specification for one historical crisis replay scenario."""

    scenario_id: str
    name: str
    description: str
    start_date_brt: date
    end_date_brt: date
    focus_airports: tuple[str, ...] = ()
    max_flights: int | None = None
    selection_rule: str = "chronological_scheduled_departure"

    def __post_init__(self) -> None:
        if not isinstance(self.scenario_id, str) or not self.scenario_id.strip():
            raise ValueError("ReplayScenarioDefinition.scenario_id must be a non-empty string.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ReplayScenarioDefinition.name must be a non-empty string.")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("ReplayScenarioDefinition.description must be a non-empty string.")
        if not isinstance(self.start_date_brt, date) or isinstance(self.start_date_brt, datetime):
            raise ValueError("ReplayScenarioDefinition.start_date_brt must be a calendar date.")
        if not isinstance(self.end_date_brt, date) or isinstance(self.end_date_brt, datetime):
            raise ValueError("ReplayScenarioDefinition.end_date_brt must be a calendar date.")
        if self.end_date_brt < self.start_date_brt:
            raise ValueError(
                f"ReplayScenarioDefinition.end_date_brt ({self.end_date_brt.isoformat()}) "
                f"must be on or after start_date_brt ({self.start_date_brt.isoformat()})."
            )
        if self.max_flights is not None and (
            isinstance(self.max_flights, bool)
            or not isinstance(self.max_flights, int)
            or self.max_flights <= 0
        ):
            raise ValueError(
                f"ReplayScenarioDefinition.max_flights must be a positive int when set; "
                f"got {self.max_flights!r}."
            )
        if not isinstance(self.selection_rule, str) or not self.selection_rule.strip():
            raise ValueError("ReplayScenarioDefinition.selection_rule must be a non-empty string.")

        cleaned_airports = tuple(
            airport.strip().upper()
            for airport in self.focus_airports
            if isinstance(airport, str) and airport.strip()
        )
        object.__setattr__(self, "scenario_id", self.scenario_id.strip())
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "description", self.description.strip())
        object.__setattr__(self, "focus_airports", cleaned_airports)
        object.__setattr__(self, "selection_rule", self.selection_rule.strip())

    @property
    def start_utc(self) -> datetime:
        """Inclusive UTC start instant corresponding to ``start_date_brt 00:00 BRT``."""
        return brt_wall_to_utc(
            self.start_date_brt.year,
            self.start_date_brt.month,
            self.start_date_brt.day,
        )

    @property
    def end_utc(self) -> datetime:
        """Exclusive UTC end instant corresponding to ``(end_date_brt + 1 day) 00:00 BRT``."""
        next_day = self.end_date_brt + timedelta(days=1)
        return brt_wall_to_utc(next_day.year, next_day.month, next_day.day)


@dataclass(frozen=True, slots=True)
class ReplayScenarioBatch:
    """Deterministic, outcome-free scheduled flight batch for a replay scenario."""

    scenario: ReplayScenarioDefinition
    flights: tuple[ScheduledFlight, ...]
    total_matching_flights: int


class ListReplayScenarios:
    """List deterministic 2026 replay scenario batches under the holdout firewall."""

    def __init__(
        self,
        *,
        schedule_repo: ScheduleRepositoryPort,
        scenarios: Sequence[ReplayScenarioDefinition],
    ) -> None:
        self._schedule_repo = schedule_repo
        scenario_list = tuple(scenarios)
        seen_ids: set[str] = set()
        for scenario in scenario_list:
            if scenario.scenario_id in seen_ids:
                raise ValueError(f"Duplicate replay scenario_id {scenario.scenario_id!r}.")
            seen_ids.add(scenario.scenario_id)
        self._scenarios: tuple[ReplayScenarioDefinition, ...] = scenario_list

    def execute(self, *, scenario_id: str | None = None) -> tuple[ReplayScenarioBatch, ...]:
        """Return deterministic scheduled batches for all scenarios or one ``scenario_id``."""
        if scenario_id is not None:
            cleaned_id = scenario_id.strip()
            selected = tuple(s for s in self._scenarios if s.scenario_id == cleaned_id)
            if not selected:
                raise ScenarioNotFoundError(f"Unknown replay scenario_id {scenario_id!r}.")
        else:
            selected = self._scenarios

        batches: list[ReplayScenarioBatch] = []
        for scenario in selected:
            # Enforce the 2026 holdout firewall on every scenario boundary.
            assert_brt_date_in_holdout(scenario.start_date_brt)
            assert_brt_date_in_holdout(scenario.end_date_brt)
            start_utc, end_utc = assert_window_in_holdout(scenario.start_utc, scenario.end_utc)

            raw_flights = self._schedule_repo.list_scheduled_flights(
                start_utc=start_utc,
                end_utc=end_utc,
            )

            filtered: list[ScheduledFlight] = []
            focus_set = frozenset(scenario.focus_airports)
            for flight in raw_flights:
                assert_flight_in_holdout(flight)
                if not (start_utc <= flight.dep_sched_utc < end_utc):
                    continue
                if (
                    focus_set
                    and flight.origin_icao not in focus_set
                    and flight.dest_icao not in focus_set
                ):
                    continue
                filtered.append(flight)

            filtered.sort(key=lambda f: (f.dep_sched_utc, f.flight_key.value))
            total_matching = len(filtered)
            if scenario.max_flights is not None:
                filtered = filtered[: scenario.max_flights]

            batches.append(
                ReplayScenarioBatch(
                    scenario=scenario,
                    flights=tuple(filtered),
                    total_matching_flights=total_matching,
                )
            )
        return tuple(batches)


# ---------------------------------------------------------------------------
# Use Case 3: FindBackupFlights
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FindBackupFlightsRequest:
    """Input command for :class:`FindBackupFlights`."""

    flight_key: str | FlightKey
    allow_metropolitan: bool = True
    min_offset_hours: float = DEFAULT_BACKUP_MIN_OFFSET_HOURS
    max_offset_hours: float = DEFAULT_BACKUP_MAX_OFFSET_HOURS

    def __post_init__(self) -> None:
        if not isinstance(self.allow_metropolitan, bool):
            raise InvalidBackupSearchError(
                f"allow_metropolitan must be a bool; got {type(self.allow_metropolitan).__name__}."
            )
        if isinstance(self.min_offset_hours, bool) or not isinstance(
            self.min_offset_hours, (int, float)
        ):
            raise InvalidBackupSearchError("min_offset_hours must be a finite real number.")
        if isinstance(self.max_offset_hours, bool) or not isinstance(
            self.max_offset_hours, (int, float)
        ):
            raise InvalidBackupSearchError("max_offset_hours must be a finite real number.")
        min_h = float(self.min_offset_hours)
        max_h = float(self.max_offset_hours)
        if not math.isfinite(min_h) or min_h <= 0.0:
            raise InvalidBackupSearchError(
                f"min_offset_hours must be strictly positive; got {self.min_offset_hours!r}."
            )
        if not math.isfinite(max_h) or max_h < min_h:
            raise InvalidBackupSearchError(
                f"max_offset_hours ({self.max_offset_hours!r}) must be >= "
                f"min_offset_hours ({self.min_offset_hours!r})."
            )
        object.__setattr__(self, "min_offset_hours", min_h)
        object.__setattr__(self, "max_offset_hours", max_h)

    def resolved_flight_key(self) -> FlightKey:
        """Return a validated :class:`FlightKey`."""
        if isinstance(self.flight_key, FlightKey):
            return self.flight_key
        return FlightKey.parse(self.flight_key)


@dataclass(frozen=True, slots=True)
class BackupFlightCandidate:
    """Single real scheduled alternative flight with airport-change flags."""

    flight: ScheduledFlight
    departure_delta_minutes: int
    requires_airport_change: bool
    origin_airport_changed: bool
    dest_airport_changed: bool
    ground_transfer_validated: bool = False


@dataclass(frozen=True, slots=True)
class BackupFlightSearchResult:
    """Outcome-free result of searching same-day scheduled backup flights."""

    target_flight: ScheduledFlight
    search_window_start_utc: datetime
    search_window_end_utc: datetime
    allow_metropolitan: bool
    candidates: tuple[BackupFlightCandidate, ...]
    overnight_stay_required: bool
    ground_transfer_notice: str = GROUND_TRANSFER_NOT_VALIDATED_NOTICE


class FindBackupFlights:
    """Find same-day real scheduled backup flights without hindsight filtering."""

    def __init__(
        self,
        *,
        schedule_repo: ScheduleRepositoryPort,
        enforce_holdout_firewall: bool = True,
    ) -> None:
        self._schedule_repo = schedule_repo
        self._enforce_holdout_firewall = enforce_holdout_firewall

    def execute(self, request: FindBackupFlightsRequest) -> BackupFlightSearchResult:
        """Search same-day backup flights within ``[dep_sched + 1h, dep_sched + 6h]``."""
        flight_key = request.resolved_flight_key()

        if self._enforce_holdout_firewall:
            assert_timestamp_in_holdout_window(flight_key.dep_sched_utc)

        target_flight = _resolve_unique_flight(self._schedule_repo, flight_key)

        if self._enforce_holdout_firewall:
            assert_flight_in_holdout(target_flight)

        dep_brt = utc_to_brt(target_flight.dep_sched_utc)
        target_brt_date = dep_brt.date()
        next_brt_date = target_brt_date + timedelta(days=1)
        same_day_end_utc = brt_wall_to_utc(
            next_brt_date.year,
            next_brt_date.month,
            next_brt_date.day,
        )

        window_start_utc = target_flight.dep_sched_utc + timedelta(hours=request.min_offset_hours)
        window_end_inclusive_utc = target_flight.dep_sched_utc + timedelta(
            hours=request.max_offset_hours
        )
        # Exclusive upper bound for repository query: min(window_end_inclusive + 1us, same_day_end).
        query_end_exclusive_utc = min(
            window_end_inclusive_utc + timedelta(microseconds=1),
            same_day_end_utc,
        )

        allowed_origins = _metropolitan_airports_for(
            target_flight.origin_icao,
            allow_metropolitan=request.allow_metropolitan,
        )
        allowed_dests = _metropolitan_airports_for(
            target_flight.dest_icao,
            allow_metropolitan=request.allow_metropolitan,
        )

        candidates: list[BackupFlightCandidate] = []
        if window_start_utc < query_end_exclusive_utc:
            raw_candidates = self._schedule_repo.list_scheduled_flights(
                start_utc=window_start_utc,
                end_utc=query_end_exclusive_utc,
            )
            for cand in raw_candidates:
                if cand.flight_key == target_flight.flight_key:
                    continue
                if not (window_start_utc <= cand.dep_sched_utc <= window_end_inclusive_utc):
                    continue
                if utc_to_brt(cand.dep_sched_utc).date() != target_brt_date:
                    continue
                if cand.origin_icao not in allowed_origins or cand.dest_icao not in allowed_dests:
                    continue

                origin_changed = cand.origin_icao != target_flight.origin_icao
                dest_changed = cand.dest_icao != target_flight.dest_icao
                delta_min = round(
                    (cand.dep_sched_utc - target_flight.dep_sched_utc).total_seconds() / 60.0
                )
                candidates.append(
                    BackupFlightCandidate(
                        flight=cand,
                        departure_delta_minutes=delta_min,
                        requires_airport_change=origin_changed or dest_changed,
                        origin_airport_changed=origin_changed,
                        dest_airport_changed=dest_changed,
                        ground_transfer_validated=False,
                    )
                )

        candidates.sort(
            key=lambda item: (
                item.requires_airport_change,
                item.flight.dep_sched_utc,
                item.flight.arr_sched_utc,
                item.flight.flight_key.value,
            )
        )

        overnight_stay_required = (
            dep_brt.hour >= OVERNIGHT_DEPARTURE_HOUR_BRT and len(candidates) == 0
        )

        return BackupFlightSearchResult(
            target_flight=target_flight,
            search_window_start_utc=window_start_utc,
            search_window_end_utc=min(
                window_end_inclusive_utc,
                same_day_end_utc - timedelta(microseconds=1),
            ),
            allow_metropolitan=request.allow_metropolitan,
            candidates=tuple(candidates),
            overnight_stay_required=overnight_stay_required,
            ground_transfer_notice=GROUND_TRANSFER_NOT_VALIDATED_NOTICE,
        )
