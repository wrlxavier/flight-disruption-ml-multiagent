"""Causal historical availability lag invariants and metropolitan aerodrome sets.

Defines framework-free constants and point-in-time history cutoff formulas:

1. **ANAC VRA publication lag vs. live status feed:**
   ANAC publishes monthly VRA flight tables with an approximate 27-day lag
   (:data:`ANAC_VRA_PUBLICATION_LAG`). Operating with ``history_lag = 0``
   (:data:`LIVE_FEED_LAG`) therefore implies a real-time flight-status feed at
   serving time.

2. **Operated delay history cutoff:**
   ``effective_delay_cutoff_utc = (dep_sched_utc - 2 h) - history_lag``, with
   ``history_lag >= 0`` enforced strictly so historical aggregations can never
   peek past a flight's T-2 h causal cutoff.

3. **Scheduled cancellation history cutoff (minimum 48-hour resolution buffer):**
   Because ANAC VRA ``CANCELADO`` records carry 100% null actual departure and
   arrival timestamps and sanitized operated flights can accumulate up to
   ``+2,880`` minutes (``48 h``) of delay before landing or being cancelled at
   the gate, indexing scheduled history at ``arr_sched_utc <= cutoff_utc`` when
   ``history_lag = 0`` would leak unresolved same-day crisis outcomes. The
   cancellation stream therefore enforces:
   ``effective_cancel_cutoff_utc = (dep_sched_utc - 2 h) - max(history_lag, 48 h)``.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from flight_ml.domain.cutoff import compute_cutoff_utc
from flight_ml.domain.errors import InvalidHistoryLagError

ANAC_VRA_PUBLICATION_LAG_DAYS: int = 27
ANAC_VRA_PUBLICATION_LAG: timedelta = timedelta(days=ANAC_VRA_PUBLICATION_LAG_DAYS)
LIVE_FEED_LAG: timedelta = timedelta(0)

CANCELLATION_RESOLUTION_BUFFER_HOURS: int = 48
CANCELLATION_RESOLUTION_BUFFER: timedelta = timedelta(hours=CANCELLATION_RESOLUTION_BUFFER_HOURS)

# Canonical Brazilian multi-airport metropolitan groups (SCOPE.md Sections 1 & 4).
SP_METRO_ICAOS: frozenset[str] = frozenset({"SBSP", "SBGR", "SBKP"})
RJ_METRO_ICAOS: frozenset[str] = frozenset({"SBRJ", "SBGL"})
METRO_HUB_ICAOS: frozenset[str] = SP_METRO_ICAOS | RJ_METRO_ICAOS


def validate_history_lag(
    lag: timedelta,
    *,
    field_name: str = "history_lag",
) -> timedelta:
    """Validate that ``lag`` is a non-negative :class:`datetime.timedelta`."""
    if not isinstance(lag, timedelta):
        raise InvalidHistoryLagError(
            f"{field_name} must be a timedelta instance; got {type(lag).__name__}."
        )
    if lag < timedelta(0):
        raise InvalidHistoryLagError(
            f"{field_name} must be non-negative (>= 0 s) to preserve T-2 h causality; "
            f"got {lag!r} ({lag.total_seconds():.6f} s)."
        )
    return lag


def compute_effective_history_cutoff_utc(
    dep_sched_utc: datetime,
    *,
    history_lag: timedelta = LIVE_FEED_LAG,
) -> datetime:
    """Compute ``(dep_sched_utc - 2 h) - history_lag`` normalized to UTC."""
    validated_lag = validate_history_lag(history_lag, field_name="history_lag")
    cutoff_utc = compute_cutoff_utc(dep_sched_utc)
    return cutoff_utc - validated_lag


def compute_effective_cancellation_cutoff_utc(
    dep_sched_utc: datetime,
    *,
    history_lag: timedelta = LIVE_FEED_LAG,
    min_resolution_buffer: timedelta = CANCELLATION_RESOLUTION_BUFFER,
) -> datetime:
    """Compute ``(dep_sched_utc - 2 h) - max(history_lag, min_resolution_buffer)`` in UTC."""
    validated_lag = validate_history_lag(history_lag, field_name="history_lag")
    validated_buffer = validate_history_lag(
        min_resolution_buffer,
        field_name="min_resolution_buffer",
    )
    cutoff_utc = compute_cutoff_utc(dep_sched_utc)
    effective_offset = validated_lag if validated_lag >= validated_buffer else validated_buffer
    return cutoff_utc - effective_offset
