"""T-2 h causal cutoff value object and UTC timestamp invariants.

The predictive engine operates strictly at T-2 h before scheduled departure:

    cutoff_utc = dep_sched_utc - 2 h

Every observation used to construct features or snapshots must satisfy
``observed_at_utc <= cutoff_utc``. Any observation timestamp strictly later
than ``cutoff_utc`` (even by one microsecond) is rejected as a causal violation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from flight_ml.domain.errors import (
    CausalCutoffViolationError,
    InvalidFeatureParameterError,
    InvalidTimestampError,
)

CAUSAL_CUTOFF_HOURS: int = 2
CAUSAL_CUTOFF_HORIZON: timedelta = timedelta(hours=CAUSAL_CUTOFF_HOURS)

METAR_ASOF_TOLERANCE_HOURS: int = 2
METAR_ASOF_TOLERANCE: timedelta = timedelta(hours=METAR_ASOF_TOLERANCE_HOURS)


def validate_metar_tolerance(
    tolerance: timedelta,
    *,
    field_name: str = "tolerance",
) -> timedelta:
    """Validate that a backward METAR as-of tolerance is a non-negative timedelta."""
    if not isinstance(tolerance, timedelta):
        raise InvalidFeatureParameterError(
            f"{field_name} must be a timedelta instance; got {type(tolerance).__name__}."
        )
    if tolerance < timedelta(0):
        raise InvalidFeatureParameterError(
            f"{field_name} must be non-negative (>= 0 s) to preserve backward T-2 h "
            f"causality; got {tolerance!r} ({tolerance.total_seconds():.6f} s)."
        )
    return tolerance


def validate_causal_window(
    window: timedelta,
    *,
    field_name: str = "window",
) -> timedelta:
    """Validate that a backward rolling causal lookback window is strictly positive."""
    if not isinstance(window, timedelta):
        raise InvalidFeatureParameterError(
            f"{field_name} must be a timedelta instance; got {type(window).__name__}."
        )
    if window <= timedelta(0):
        raise InvalidFeatureParameterError(
            f"{field_name} must be strictly positive (> 0 s); "
            f"got {window!r} ({window.total_seconds():.6f} s)."
        )
    return window


def ensure_utc_datetime(value: datetime, *, field_name: str = "timestamp") -> datetime:
    """Validate that ``value`` is a timezone-aware datetime and normalize it to UTC.

    Timezone-naive datetimes are rejected unconditionally so local/BRT wall times
    can never be silently compared against UTC timestamps.
    """
    if not isinstance(value, datetime):
        raise InvalidTimestampError(
            f"{field_name} must be a datetime instance; got {type(value).__name__}."
        )
    if value.tzinfo is None or value.utcoffset() is None:
        raise InvalidTimestampError(
            f"{field_name} must be timezone-aware (UTC); got naive datetime {value.isoformat()!r}."
        )
    return value.astimezone(UTC)


def compute_cutoff_utc(dep_sched_utc: datetime) -> datetime:
    """Compute ``cutoff_utc = dep_sched_utc - 2 h`` normalized to UTC."""
    dep_utc = ensure_utc_datetime(dep_sched_utc, field_name="dep_sched_utc")
    return dep_utc - CAUSAL_CUTOFF_HORIZON


@dataclass(frozen=True, slots=True)
class CausalCutoff:
    """Immutable value object representing a flight's T-2 h causal boundary."""

    dep_sched_utc: datetime
    cutoff_utc: datetime

    def __post_init__(self) -> None:
        dep_utc = ensure_utc_datetime(self.dep_sched_utc, field_name="dep_sched_utc")
        cutoff_utc = ensure_utc_datetime(self.cutoff_utc, field_name="cutoff_utc")
        expected_cutoff = dep_utc - CAUSAL_CUTOFF_HORIZON
        if cutoff_utc != expected_cutoff:
            raise InvalidTimestampError(
                f"cutoff_utc must equal dep_sched_utc - {CAUSAL_CUTOFF_HOURS}h "
                f"({expected_cutoff.isoformat()}); got {cutoff_utc.isoformat()}."
            )
        object.__setattr__(self, "dep_sched_utc", dep_utc)
        object.__setattr__(self, "cutoff_utc", cutoff_utc)

    @classmethod
    def for_departure(cls, dep_sched_utc: datetime) -> CausalCutoff:
        """Construct the canonical T-2 h causal cutoff for ``dep_sched_utc``."""
        dep_utc = ensure_utc_datetime(dep_sched_utc, field_name="dep_sched_utc")
        return cls(dep_sched_utc=dep_utc, cutoff_utc=dep_utc - CAUSAL_CUTOFF_HORIZON)

    def is_causal(self, observed_at_utc: datetime) -> bool:
        """Return True iff ``observed_at_utc <= cutoff_utc``."""
        obs_utc = ensure_utc_datetime(observed_at_utc, field_name="observed_at_utc")
        return obs_utc <= self.cutoff_utc

    def assert_causal(
        self,
        observed_at_utc: datetime,
        *,
        source: str = "observation",
    ) -> datetime:
        """Assert ``observed_at_utc <= cutoff_utc`` and return the UTC-normalized timestamp."""
        obs_utc = ensure_utc_datetime(
            observed_at_utc,
            field_name=f"{source}.observed_at_utc",
        )
        if obs_utc > self.cutoff_utc:
            raise CausalCutoffViolationError(
                cutoff_utc=self.cutoff_utc,
                observed_at_utc=obs_utc,
                source=source,
            )
        return obs_utc
