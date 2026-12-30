"""Core domain entities and value objects for tactical flight disruption risk.

Defines:
- :class:`FlightKey` and :class:`ScheduledFlight` (pre-cutoff schedule identity)
- :class:`ObservationSource`, :class:`TimestampedObservation`, and
  :class:`ContextSnapshot` (point-in-time causal feature snapshot at T-2 h)
- :class:`DriverDirection`, :class:`FeatureDriver`, :class:`GateDecision`, and
  :class:`TacticalPrediction` (calibrated probability, decision gate, drivers)

Post-cutoff outcome fields (actual departure/arrival times, realized delays,
actual duration, cancellation outcome, and target columns) are structurally
absent from :class:`ScheduledFlight` and explicitly rejected if passed inside
:class:`ContextSnapshot` features.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from types import MappingProxyType

from flight_ml.domain.criticality import (
    DecisionThreshold,
    TripCriticality,
    validate_probability,
)
from flight_ml.domain.cutoff import CausalCutoff, compute_cutoff_utc, ensure_utc_datetime
from flight_ml.domain.errors import (
    CausalCutoffViolationError,
    InvalidFlightError,
    InvalidPredictionError,
    InvalidSnapshotError,
    PostCutoffFeatureError,
)
from flight_ml.domain.targets import TargetName

type FeatureValue = float | int | bool | str | None

_AIRLINE_ICAO_RE = re.compile(r"^[A-Z0-9]{2,4}$")
_AERODROME_ICAO_RE = re.compile(r"^[A-Z0-9]{4}$")
_FLIGHT_NUMBER_RE = re.compile(r"^[A-Z0-9]+$")
_FLIGHT_KEY_TS_FORMAT = "%Y%m%dT%H%MZ"

FORBIDDEN_POST_CUTOFF_FEATURE_NAMES: frozenset[str] = frozenset(
    {
        "arr_act",
        "arr_act_raw",
        "arr_act_utc",
        "arr_delay_min",
        "arr_status",
        "dep_act",
        "dep_act_raw",
        "dep_act_utc",
        "dep_delay_min",
        "dep_status",
        "dur_act_min",
        "flight_status",
        "is_cancelled",
        "justificativa",
        "justification",
        "sit_chegada",
        "sit_partida",
        "y_del15",
        "y_sev45",
        "y_sev60",
    }
)


def _normalize_code(
    value: str,
    *,
    field_name: str,
    pattern: re.Pattern[str],
    description: str,
) -> str:
    if not isinstance(value, str):
        raise InvalidFlightError(f"{field_name} must be a string; got {type(value).__name__}.")
    cleaned = value.strip().upper()
    if not pattern.match(cleaned):
        raise InvalidFlightError(f"{field_name} must be {description}; got {value!r}.")
    return cleaned


def _validate_feature_value(value: FeatureValue, *, field_name: str) -> FeatureValue:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidSnapshotError(
                f"Feature {field_name!r} must be finite when float; got {value!r}."
            )
        return value
    raise InvalidSnapshotError(
        f"Feature {field_name!r} has unsupported type {type(value).__name__}; "
        "expected float, int, bool, str, or None."
    )


@dataclass(frozen=True, slots=True)
class FlightKey:
    """Canonical natural identifier for a scheduled flight leg.

    Matches the deterministic ``flight_key`` string produced by VRA
    sanitization:
    ``{airline_icao}_{flight_number}_{origin_icao}_{dest_icao}_{dep_sched_utc:%Y%m%dT%H%MZ}``.
    """

    airline_icao: str
    flight_number: str
    origin_icao: str
    dest_icao: str
    dep_sched_utc: datetime

    def __post_init__(self) -> None:
        airline = _normalize_code(
            self.airline_icao,
            field_name="airline_icao",
            pattern=_AIRLINE_ICAO_RE,
            description="a 2-4 character uppercase alphanumeric ICAO airline designator",
        )
        flight_number = _normalize_code(
            self.flight_number,
            field_name="flight_number",
            pattern=_FLIGHT_NUMBER_RE,
            description="a non-empty alphanumeric flight number without spaces or underscores",
        )
        origin = _normalize_code(
            self.origin_icao,
            field_name="origin_icao",
            pattern=_AERODROME_ICAO_RE,
            description="a 4-character uppercase alphanumeric ICAO aerodrome code",
        )
        dest = _normalize_code(
            self.dest_icao,
            field_name="dest_icao",
            pattern=_AERODROME_ICAO_RE,
            description="a 4-character uppercase alphanumeric ICAO aerodrome code",
        )
        if origin == dest:
            raise InvalidFlightError(
                f"origin_icao and dest_icao must differ; both were {origin!r}."
            )
        dep_utc = ensure_utc_datetime(self.dep_sched_utc, field_name="dep_sched_utc")

        object.__setattr__(self, "airline_icao", airline)
        object.__setattr__(self, "flight_number", flight_number)
        object.__setattr__(self, "origin_icao", origin)
        object.__setattr__(self, "dest_icao", dest)
        object.__setattr__(self, "dep_sched_utc", dep_utc)

    @property
    def value(self) -> str:
        """Canonical string representation matching VRA sanitization."""
        ts = self.dep_sched_utc.strftime(_FLIGHT_KEY_TS_FORMAT)
        return f"{self.airline_icao}_{self.flight_number}_{self.origin_icao}_{self.dest_icao}_{ts}"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def parse(cls, raw_key: str) -> FlightKey:
        """Parse a canonical ``flight_key`` string into a :class:`FlightKey`."""
        if not isinstance(raw_key, str):
            raise InvalidFlightError(f"flight_key must be a string; got {type(raw_key).__name__}.")
        cleaned = raw_key.strip()
        parts = cleaned.split("_")
        if len(parts) != 5:
            raise InvalidFlightError(
                f"Invalid flight_key {raw_key!r}; expected 5 underscore-separated segments "
                "(<airline>_<flight_number>_<origin>_<dest>_<YYYYMMDDTHHMMZ>)."
            )
        airline, flight_number, origin, dest, ts_token = parts
        try:
            dep_utc = datetime.strptime(ts_token, _FLIGHT_KEY_TS_FORMAT).replace(tzinfo=UTC)
        except ValueError as exc:
            raise InvalidFlightError(
                f"Invalid UTC departure timestamp segment {ts_token!r} in flight_key {raw_key!r}; "
                "expected YYYYMMDDTHHMMZ."
            ) from exc
        return cls(
            airline_icao=airline,
            flight_number=flight_number,
            origin_icao=origin,
            dest_icao=dest,
            dep_sched_utc=dep_utc,
        )


@dataclass(frozen=True, slots=True)
class ScheduledFlight:
    """Domain entity for a published scheduled domestic flight leg.

    Intentionally excludes all post-cutoff outcome fields (actual times,
    realized delays, actual duration, and cancellation status) so schedule
    entities cannot leak future outcomes into decision logic.
    """

    airline_icao: str
    flight_number: str
    origin_icao: str
    dest_icao: str
    dep_sched_utc: datetime
    arr_sched_utc: datetime
    equipment_model: str | None = None
    seat_count: int | None = None
    codeshare: str | None = None

    def __post_init__(self) -> None:
        key = FlightKey(
            airline_icao=self.airline_icao,
            flight_number=self.flight_number,
            origin_icao=self.origin_icao,
            dest_icao=self.dest_icao,
            dep_sched_utc=self.dep_sched_utc,
        )
        arr_utc = ensure_utc_datetime(self.arr_sched_utc, field_name="arr_sched_utc")
        if arr_utc <= key.dep_sched_utc:
            raise InvalidFlightError(
                f"arr_sched_utc ({arr_utc.isoformat()}) must be strictly after "
                f"dep_sched_utc ({key.dep_sched_utc.isoformat()})."
            )

        equipment: str | None = None
        if self.equipment_model is not None:
            if not isinstance(self.equipment_model, str):
                raise InvalidFlightError(
                    f"equipment_model must be a string or None; "
                    f"got {type(self.equipment_model).__name__}."
                )
            stripped_equipment = self.equipment_model.strip().upper()
            equipment = stripped_equipment or None

        seats: int | None = None
        if self.seat_count is not None:
            if (
                isinstance(self.seat_count, bool)
                or not isinstance(self.seat_count, int)
                or self.seat_count <= 0
            ):
                raise InvalidFlightError(
                    f"seat_count must be a positive integer when provided; got {self.seat_count!r}."
                )
            seats = self.seat_count

        codeshare_clean: str | None = None
        if self.codeshare is not None:
            if not isinstance(self.codeshare, str):
                raise InvalidFlightError(
                    f"codeshare must be a string or None; got {type(self.codeshare).__name__}."
                )
            stripped_codeshare = self.codeshare.strip()
            codeshare_clean = stripped_codeshare or None

        object.__setattr__(self, "airline_icao", key.airline_icao)
        object.__setattr__(self, "flight_number", key.flight_number)
        object.__setattr__(self, "origin_icao", key.origin_icao)
        object.__setattr__(self, "dest_icao", key.dest_icao)
        object.__setattr__(self, "dep_sched_utc", key.dep_sched_utc)
        object.__setattr__(self, "arr_sched_utc", arr_utc)
        object.__setattr__(self, "equipment_model", equipment)
        object.__setattr__(self, "seat_count", seats)
        object.__setattr__(self, "codeshare", codeshare_clean)

    @property
    def flight_key(self) -> FlightKey:
        """Canonical :class:`FlightKey` identifying this scheduled flight."""
        return FlightKey(
            airline_icao=self.airline_icao,
            flight_number=self.flight_number,
            origin_icao=self.origin_icao,
            dest_icao=self.dest_icao,
            dep_sched_utc=self.dep_sched_utc,
        )

    @property
    def route(self) -> str:
        """Canonical origin-destination pair (``ORIG-DEST``)."""
        return f"{self.origin_icao}-{self.dest_icao}"

    @property
    def causal_cutoff(self) -> CausalCutoff:
        """The T-2 h :class:`CausalCutoff` value object for this flight."""
        return CausalCutoff.for_departure(self.dep_sched_utc)

    @property
    def cutoff_utc(self) -> datetime:
        """The exact T-2 h causal cutoff timestamp in UTC."""
        return compute_cutoff_utc(self.dep_sched_utc)

    @property
    def scheduled_duration(self) -> timedelta:
        """Scheduled block duration (``arr_sched_utc - dep_sched_utc``)."""
        return self.arr_sched_utc - self.dep_sched_utc

    @property
    def scheduled_duration_minutes(self) -> float:
        """Scheduled block duration in minutes."""
        return self.scheduled_duration.total_seconds() / 60.0


class ObservationSource(StrEnum):
    """Data source category for a timestamped observation feeding a snapshot."""

    ORIGIN_METAR = "origin_metar"
    DEST_METAR = "dest_metar"
    NETWORK_DEPARTURE = "network_departure"
    NETWORK_ARRIVAL = "network_arrival"
    HISTORICAL_STATS = "historical_stats"
    SCHEDULE = "schedule"
    CALENDAR = "calendar"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class TimestampedObservation:
    """Single source observation with its authoritative UTC availability timestamp."""

    source: ObservationSource
    observed_at_utc: datetime
    identifier: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.source, ObservationSource):
            raise InvalidSnapshotError(
                f"source must be an ObservationSource; got {type(self.source).__name__}."
            )
        obs_utc = ensure_utc_datetime(self.observed_at_utc, field_name="observed_at_utc")
        if not isinstance(self.identifier, str):
            raise InvalidSnapshotError(
                f"identifier must be a string; got {type(self.identifier).__name__}."
            )
        object.__setattr__(self, "observed_at_utc", obs_utc)
        object.__setattr__(self, "identifier", self.identifier.strip())

    @property
    def label(self) -> str:
        """Human-readable source label used in causal violation diagnostics."""
        if self.identifier:
            return f"{self.source.value}:{self.identifier}"
        return self.source.value


@dataclass(frozen=True, slots=True)
class ContextSnapshot:
    """Point-in-time feature and observation snapshot strictly bounded by T-2 h.

    Enforces three causal invariants upon construction:
        1. ``as_of_utc <= flight.cutoff_utc``.
        2. Every observation satisfies ``observed_at_utc <= as_of_utc <= flight.cutoff_utc``.
        3. ``features`` contains zero forbidden post-cutoff outcome or target keys.
    """

    flight: ScheduledFlight
    as_of_utc: datetime
    observations: tuple[TimestampedObservation, ...]
    features: Mapping[str, FeatureValue]
    metar_missing: bool
    historical_cancellation_rate: float | None = None
    feature_registry_version: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.flight, ScheduledFlight):
            raise InvalidSnapshotError(
                f"flight must be a ScheduledFlight; got {type(self.flight).__name__}."
            )
        if not isinstance(self.metar_missing, bool):
            raise InvalidSnapshotError(
                f"metar_missing must be a bool; got {type(self.metar_missing).__name__}."
            )

        cutoff = self.flight.causal_cutoff
        as_of = cutoff.assert_causal(self.as_of_utc, source="snapshot.as_of_utc")

        raw_observations: object = self.observations
        if isinstance(raw_observations, (str, bytes)) or not isinstance(raw_observations, Sequence):
            raise InvalidSnapshotError(
                "observations must be a sequence of TimestampedObservation instances."
            )
        validated_obs: list[TimestampedObservation] = []
        for idx, obs in enumerate(raw_observations):
            if not isinstance(obs, TimestampedObservation):
                raise InvalidSnapshotError(
                    f"observations[{idx}] must be a TimestampedObservation; "
                    f"got {type(obs).__name__}."
                )
            # First enforce the flight's T-2 h cutoff, then the snapshot's as_of_utc.
            cutoff.assert_causal(obs.observed_at_utc, source=obs.label)
            if obs.observed_at_utc > as_of:
                raise CausalCutoffViolationError(
                    cutoff_utc=as_of,
                    observed_at_utc=obs.observed_at_utc,
                    source=obs.label,
                )
            validated_obs.append(obs)

        if not isinstance(self.features, Mapping):
            raise InvalidSnapshotError(
                f"features must be a Mapping; got {type(self.features).__name__}."
            )
        clean_features: dict[str, FeatureValue] = {}
        forbidden_found: list[str] = []
        for raw_key, raw_val in self.features.items():
            if not isinstance(raw_key, str) or not raw_key.strip():
                raise InvalidSnapshotError(
                    f"Feature names must be non-empty strings; got {raw_key!r}."
                )
            key = raw_key.strip()
            if key.lower() in FORBIDDEN_POST_CUTOFF_FEATURE_NAMES:
                forbidden_found.append(key)
                continue
            clean_features[key] = _validate_feature_value(raw_val, field_name=key)

        if forbidden_found:
            raise PostCutoffFeatureError(tuple(sorted(set(forbidden_found))))

        cancel_rate: float | None = None
        if self.historical_cancellation_rate is not None:
            cancel_rate = validate_probability(
                self.historical_cancellation_rate,
                field_name="historical_cancellation_rate",
            )

        registry_version: str | None = None
        if self.feature_registry_version is not None:
            if (
                not isinstance(self.feature_registry_version, str)
                or not self.feature_registry_version.strip()
            ):
                raise InvalidSnapshotError(
                    "feature_registry_version must be a non-empty string when provided."
                )
            registry_version = self.feature_registry_version.strip()

        object.__setattr__(self, "as_of_utc", as_of)
        object.__setattr__(self, "observations", tuple(validated_obs))
        object.__setattr__(self, "features", MappingProxyType(clean_features))
        object.__setattr__(self, "historical_cancellation_rate", cancel_rate)
        object.__setattr__(self, "feature_registry_version", registry_version)

    @classmethod
    def at_cutoff(
        cls,
        *,
        flight: ScheduledFlight,
        observations: Sequence[TimestampedObservation],
        features: Mapping[str, FeatureValue],
        metar_missing: bool,
        historical_cancellation_rate: float | None = None,
        feature_registry_version: str | None = None,
    ) -> ContextSnapshot:
        """Construct a snapshot stamped exactly at ``flight.cutoff_utc``."""
        if not isinstance(flight, ScheduledFlight):
            raise InvalidSnapshotError(
                f"flight must be a ScheduledFlight; got {type(flight).__name__}."
            )
        return cls(
            flight=flight,
            as_of_utc=flight.cutoff_utc,
            observations=tuple(observations),
            features=features,
            metar_missing=metar_missing,
            historical_cancellation_rate=historical_cancellation_rate,
            feature_registry_version=feature_registry_version,
        )

    @property
    def flight_key(self) -> FlightKey:
        """Canonical :class:`FlightKey` of the underlying scheduled flight."""
        return self.flight.flight_key

    @property
    def cutoff_utc(self) -> datetime:
        """Authoritative T-2 h causal cutoff timestamp in UTC."""
        return self.flight.cutoff_utc

    @property
    def latest_observation_utc(self) -> datetime | None:
        """Most recent observation timestamp in the snapshot, or None if empty."""
        if not self.observations:
            return None
        return max(obs.observed_at_utc for obs in self.observations)


class DriverDirection(StrEnum):
    """Signed direction of a local TreeSHAP log-odds contribution."""

    INCREASES_RISK = "increases_risk"
    DECREASES_RISK = "decreases_risk"
    NEUTRAL = "neutral"


@dataclass(frozen=True, slots=True)
class FeatureDriver:
    """Single local feature explanation driver (uncalibrated log-odds association).

    TreeSHAP contributions explain the model's uncalibrated log-odds score
    rather than the calibrated probability and represent model associations,
    not proven physical causation.
    """

    feature_name: str
    feature_value: FeatureValue
    contribution: float
    direction: DriverDirection
    label: str

    def __post_init__(self) -> None:
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            raise InvalidPredictionError("feature_name must be a non-empty string.")
        if not isinstance(self.label, str) or not self.label.strip():
            raise InvalidPredictionError("label must be a non-empty string.")
        if isinstance(self.contribution, bool) or not isinstance(self.contribution, (int, float)):
            raise InvalidPredictionError(
                "contribution must be a finite real number; "
                f"got {type(self.contribution).__name__}."
            )
        contrib = float(self.contribution)
        if not math.isfinite(contrib):
            raise InvalidPredictionError(f"contribution must be finite; got {self.contribution!r}.")
        try:
            clean_val = _validate_feature_value(
                self.feature_value,
                field_name=self.feature_name.strip(),
            )
        except InvalidSnapshotError as exc:
            raise InvalidPredictionError(str(exc)) from exc

        if not isinstance(self.direction, DriverDirection):
            raise InvalidPredictionError(
                f"direction must be a DriverDirection; got {type(self.direction).__name__}."
            )
        expected_dir = _direction_for_contribution(contrib)
        if self.direction is not expected_dir:
            raise InvalidPredictionError(
                f"Driver direction {self.direction.value!r} is inconsistent with "
                f"contribution {contrib!r} (expected {expected_dir.value!r})."
            )

        object.__setattr__(self, "feature_name", self.feature_name.strip())
        object.__setattr__(self, "feature_value", clean_val)
        object.__setattr__(self, "contribution", contrib)
        object.__setattr__(self, "label", self.label.strip())

    @classmethod
    def from_contribution(
        cls,
        *,
        feature_name: str,
        feature_value: FeatureValue,
        contribution: float,
        label: str,
    ) -> FeatureDriver:
        """Build a :class:`FeatureDriver` deriving ``direction`` from ``contribution``."""
        if isinstance(contribution, bool) or not isinstance(contribution, (int, float)):
            raise InvalidPredictionError(
                f"contribution must be a finite real number; got {type(contribution).__name__}."
            )
        contrib = float(contribution)
        if not math.isfinite(contrib):
            raise InvalidPredictionError(f"contribution must be finite; got {contribution!r}.")
        return cls(
            feature_name=feature_name,
            feature_value=feature_value,
            contribution=contrib,
            direction=_direction_for_contribution(contrib),
            label=label,
        )


def _direction_for_contribution(contribution: float) -> DriverDirection:
    if contribution > 0.0:
        return DriverDirection.INCREASES_RISK
    if contribution < 0.0:
        return DriverDirection.DECREASES_RISK
    return DriverDirection.NEUTRAL


class GateDecision(StrEnum):
    """Deterministic zero-LLM probabilistic gate outcome."""

    DISCARDED = "discarded"
    PROCEED = "proceed"


@dataclass(frozen=True, slots=True)
class TacticalPrediction:
    """Calibrated T-2 h disruption risk prediction and deterministic gate outcome."""

    flight_key: FlightKey
    cutoff_utc: datetime
    calibrated_probability: float
    decision_threshold: DecisionThreshold
    gate_decision: GateDecision
    metar_missing: bool
    model_version: str
    target: TargetName = TargetName.Y_SEV60
    top_drivers: tuple[FeatureDriver, ...] = ()
    historical_cancellation_rate: float | None = None
    raw_score: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.flight_key, FlightKey):
            raise InvalidPredictionError(
                f"flight_key must be a FlightKey; got {type(self.flight_key).__name__}."
            )
        cutoff = ensure_utc_datetime(self.cutoff_utc, field_name="cutoff_utc")
        expected_cutoff = compute_cutoff_utc(self.flight_key.dep_sched_utc)
        if cutoff != expected_cutoff:
            raise InvalidPredictionError(
                f"cutoff_utc ({cutoff.isoformat()}) does not match flight_key's T-2 h cutoff "
                f"({expected_cutoff.isoformat()})."
            )

        prob = validate_probability(
            self.calibrated_probability,
            field_name="calibrated_probability",
        )
        if not isinstance(self.decision_threshold, DecisionThreshold):
            raise InvalidPredictionError(
                f"decision_threshold must be a DecisionThreshold; "
                f"got {type(self.decision_threshold).__name__}."
            )
        if not isinstance(self.gate_decision, GateDecision):
            raise InvalidPredictionError(
                f"gate_decision must be a GateDecision; got {type(self.gate_decision).__name__}."
            )
        expected_gate = (
            GateDecision.PROCEED
            if self.decision_threshold.should_proceed(prob)
            else GateDecision.DISCARDED
        )
        if self.gate_decision is not expected_gate:
            raise InvalidPredictionError(
                f"gate_decision {self.gate_decision.value!r} is inconsistent with "
                f"calibrated_probability={prob!r} and "
                f"threshold={self.decision_threshold.threshold!r} "
                f"(expected {expected_gate.value!r})."
            )
        if not isinstance(self.metar_missing, bool):
            raise InvalidPredictionError(
                f"metar_missing must be a bool; got {type(self.metar_missing).__name__}."
            )
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise InvalidPredictionError("model_version must be a non-empty string.")
        if not isinstance(self.target, TargetName):
            raise InvalidPredictionError(
                f"target must be a TargetName; got {type(self.target).__name__}."
            )

        raw_drivers: object = self.top_drivers
        if isinstance(raw_drivers, (str, bytes)) or not isinstance(raw_drivers, Sequence):
            raise InvalidPredictionError(
                "top_drivers must be a sequence of FeatureDriver instances."
            )
        validated_drivers: list[FeatureDriver] = []
        seen_names: set[str] = set()
        for idx, driver in enumerate(raw_drivers):
            if not isinstance(driver, FeatureDriver):
                raise InvalidPredictionError(
                    f"top_drivers[{idx}] must be a FeatureDriver; got {type(driver).__name__}."
                )
            if driver.feature_name in seen_names:
                raise InvalidPredictionError(
                    f"Duplicate feature driver {driver.feature_name!r} in top_drivers."
                )
            seen_names.add(driver.feature_name)
            validated_drivers.append(driver)

        cancel_rate: float | None = None
        if self.historical_cancellation_rate is not None:
            cancel_rate = validate_probability(
                self.historical_cancellation_rate,
                field_name="historical_cancellation_rate",
            )

        raw: float | None = None
        if self.raw_score is not None:
            if isinstance(self.raw_score, bool) or not isinstance(self.raw_score, (int, float)):
                raise InvalidPredictionError(
                    f"raw_score must be a finite real number or None; "
                    f"got {type(self.raw_score).__name__}."
                )
            raw = float(self.raw_score)
            if not math.isfinite(raw):
                raise InvalidPredictionError(f"raw_score must be finite; got {self.raw_score!r}.")

        object.__setattr__(self, "cutoff_utc", cutoff)
        object.__setattr__(self, "calibrated_probability", prob)
        object.__setattr__(self, "model_version", self.model_version.strip())
        object.__setattr__(self, "top_drivers", tuple(validated_drivers))
        object.__setattr__(self, "historical_cancellation_rate", cancel_rate)
        object.__setattr__(self, "raw_score", raw)

    @classmethod
    def from_snapshot(
        cls,
        *,
        snapshot: ContextSnapshot,
        calibrated_probability: float,
        decision_threshold: DecisionThreshold,
        model_version: str,
        target: TargetName = TargetName.Y_SEV60,
        top_drivers: Sequence[FeatureDriver] = (),
        raw_score: float | None = None,
    ) -> TacticalPrediction:
        """Create a consistent :class:`TacticalPrediction` directly from a validated snapshot."""
        if not isinstance(snapshot, ContextSnapshot):
            raise InvalidPredictionError(
                f"snapshot must be a ContextSnapshot; got {type(snapshot).__name__}."
            )
        if not isinstance(decision_threshold, DecisionThreshold):
            raise InvalidPredictionError(
                f"decision_threshold must be a DecisionThreshold; "
                f"got {type(decision_threshold).__name__}."
            )
        prob = validate_probability(
            calibrated_probability,
            field_name="calibrated_probability",
        )
        gate = (
            GateDecision.PROCEED
            if decision_threshold.should_proceed(prob)
            else GateDecision.DISCARDED
        )
        return cls(
            flight_key=snapshot.flight_key,
            cutoff_utc=snapshot.cutoff_utc,
            calibrated_probability=prob,
            decision_threshold=decision_threshold,
            gate_decision=gate,
            metar_missing=snapshot.metar_missing,
            model_version=model_version,
            target=target,
            top_drivers=tuple(top_drivers),
            historical_cancellation_rate=snapshot.historical_cancellation_rate,
            raw_score=raw_score,
        )

    @property
    def criticality(self) -> TripCriticality:
        """Trip criticality level used to compute ``t*``."""
        return self.decision_threshold.criticality

    @property
    def threshold(self) -> float:
        """Decision threshold ``t*`` applied at the probabilistic gate."""
        return self.decision_threshold.threshold

    @property
    def passes_gate(self) -> bool:
        """Return True iff the prediction cleared ``t*`` and proceeds past the gate."""
        return self.gate_decision is GateDecision.PROCEED
