"""Application-layer port interfaces for the ML engine (`M2-01`).

Defines the four outbound dependency-inversion ports required by Layer 1 use
cases before any concrete Polars, LightGBM, or MLflow adapter is written:

1. :class:`ContextSnapshotPort` — constructs a T-2 h causal
   :class:`~flight_ml.domain.ContextSnapshot` for a scheduled flight.
2. :class:`PredictorPort` — scores a validated :class:`ContextSnapshot` and
   returns calibrated probability, uncalibrated log-odds score, and TreeSHAP
   drivers.
3. :class:`ModelRegistryPort` — exposes the currently loaded ``@champion``
   model metadata and atomic reload capability.
4. :class:`ScheduleRepositoryPort` — queries the published scheduled flight
   population (including flights later cancelled, with zero post-cutoff outcome
   fields).

Allowed dependencies:
    Python standard library and ``flight_ml.domain`` only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, runtime_checkable

from flight_ml.domain import (
    ContextSnapshot,
    FeatureDriver,
    FlightKey,
    InvalidPredictionError,
    ScheduledFlight,
    TargetName,
    ensure_utc_datetime,
    validate_probability,
)


@dataclass(frozen=True, slots=True)
class PredictorResult:
    """Framework-free output of :class:`PredictorPort` for a single snapshot."""

    calibrated_probability: float
    model_version: str
    top_drivers: tuple[FeatureDriver, ...] = ()
    raw_score: float | None = None
    target: TargetName = TargetName.Y_SEV60

    def __post_init__(self) -> None:
        prob = validate_probability(
            self.calibrated_probability,
            field_name="calibrated_probability",
        )
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise InvalidPredictionError("PredictorResult.model_version must be a non-empty str.")
        if not isinstance(self.target, TargetName):
            raise InvalidPredictionError(
                f"PredictorResult.target must be a TargetName; got {type(self.target).__name__}."
            )
        raw: float | None = None
        if self.raw_score is not None:
            if isinstance(self.raw_score, bool) or not isinstance(self.raw_score, (int, float)):
                raise InvalidPredictionError(
                    "PredictorResult.raw_score must be a finite real number or None; "
                    f"got {type(self.raw_score).__name__}."
                )
            raw = float(self.raw_score)
            if not math.isfinite(raw):
                raise InvalidPredictionError(
                    f"PredictorResult.raw_score must be finite; got {self.raw_score!r}."
                )
        drivers = tuple(self.top_drivers)
        for idx, driver in enumerate(drivers):
            if not isinstance(driver, FeatureDriver):
                raise InvalidPredictionError(
                    f"PredictorResult.top_drivers[{idx}] must be a FeatureDriver; "
                    f"got {type(driver).__name__}."
                )
        object.__setattr__(self, "calibrated_probability", prob)
        object.__setattr__(self, "model_version", self.model_version.strip())
        object.__setattr__(self, "top_drivers", drivers)
        object.__setattr__(self, "raw_score", raw)


@dataclass(frozen=True, slots=True)
class ChampionModelInfo:
    """Resolved metadata for the active ``@champion`` model version."""

    model_name: str
    version: str
    alias: str = "champion"
    model_uri: str = ""
    feature_registry_version: str | None = None
    loaded_at_utc: datetime | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("ChampionModelInfo.model_name must be a non-empty string.")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("ChampionModelInfo.version must be a non-empty string.")
        if not isinstance(self.alias, str) or not self.alias.strip():
            raise ValueError("ChampionModelInfo.alias must be a non-empty string.")
        if not isinstance(self.model_uri, str):
            raise ValueError("ChampionModelInfo.model_uri must be a string.")

        reg_ver: str | None = None
        if self.feature_registry_version is not None:
            if (
                not isinstance(self.feature_registry_version, str)
                or not self.feature_registry_version.strip()
            ):
                raise ValueError(
                    "ChampionModelInfo.feature_registry_version must be non-empty when provided."
                )
            reg_ver = self.feature_registry_version.strip()

        loaded_utc: datetime | None = None
        if self.loaded_at_utc is not None:
            loaded_utc = ensure_utc_datetime(self.loaded_at_utc, field_name="loaded_at_utc")

        cleaned_name = self.model_name.strip()
        cleaned_alias = self.alias.strip().lstrip("@")
        uri = self.model_uri.strip() or f"models:/{cleaned_name}@{cleaned_alias}"

        object.__setattr__(self, "model_name", cleaned_name)
        object.__setattr__(self, "version", self.version.strip())
        object.__setattr__(self, "alias", cleaned_alias)
        object.__setattr__(self, "model_uri", uri)
        object.__setattr__(self, "feature_registry_version", reg_ver)
        object.__setattr__(self, "loaded_at_utc", loaded_utc)


@runtime_checkable
class ContextSnapshotPort(Protocol):
    """Outbound port that builds a point-in-time T-2 h :class:`ContextSnapshot`."""

    def get_snapshot(self, flight: ScheduledFlight) -> ContextSnapshot:
        """Build or fetch the causal T-2 h context snapshot for ``flight``."""
        ...


@runtime_checkable
class PredictorPort(Protocol):
    """Outbound port that scores a validated T-2 h :class:`ContextSnapshot`."""

    def predict(self, snapshot: ContextSnapshot) -> PredictorResult:
        """Return calibrated probability, raw score, and TreeSHAP drivers for ``snapshot``."""
        ...


@runtime_checkable
class ModelRegistryPort(Protocol):
    """Outbound port exposing active ``@champion`` model resolution and reload."""

    def get_active_champion(self) -> ChampionModelInfo | None:
        """Return active ``@champion`` metadata, or ``None`` if no champion is loaded."""
        ...

    def reload_champion(self) -> ChampionModelInfo:
        """Attempt to reload the ``@champion`` model atomically and return its metadata."""
        ...


@runtime_checkable
class ScheduleRepositoryPort(Protocol):
    """Outbound port for querying the published scheduled flight population.

    Implementations MUST query the full scheduled population (including flights
    later cancelled) and MUST return :class:`ScheduledFlight` entities carrying
    zero post-cutoff outcome fields.
    """

    def find_by_flight_key(self, flight_key: FlightKey) -> tuple[ScheduledFlight, ...]:
        """Return all scheduled flights matching ``flight_key`` (0 = missing, >1 = ambiguous)."""
        ...

    def list_scheduled_flights(
        self,
        *,
        start_utc: datetime,
        end_utc: datetime,
    ) -> tuple[ScheduledFlight, ...]:
        """Return scheduled flights with ``start_utc <= dep_sched_utc < end_utc``."""
        ...
