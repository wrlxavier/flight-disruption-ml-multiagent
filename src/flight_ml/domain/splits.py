"""Temporal split boundaries, dual-condition purge rules, and rolling-origin fold specs.

All calendar boundaries in ``SCOPE.md`` are defined in Brazilian official time
(``BRT = UTC-03:00``, uniform across 2023-2026 since Brazil abolished DST in
2019) and normalized to exact UTC half-open intervals ``[start_utc, end_utc)``:

- **Initial training:** ``2023-01-01`` through ``2024-12-29`` BRT inclusive
  (``[2023-01-01T03:00:00Z, 2024-12-30T03:00:00Z)``), followed by a 48-hour
  scheduled-departure purge before ``2025-01-01 00:00 BRT`` plus an
  arrival-completion cutoff check.
- **Rolling-origin validation (Jan-Dec/2025):** 12 monthly BRT evaluation folds
  (``2025-01`` .. ``2025-12``) covering
  ``[2025-01-01T03:00:00Z, 2026-01-01T03:00:00Z)``.
- **Blind holdout (Jan-Oct/2026):**
  ``[2026-01-01T03:00:00Z, 2026-11-01T03:00:00Z)``. Any scheduled departure at
  or after ``2026-11-01 00:00 BRT`` (such as the audited ``GLO 7756`` record in
  ``VRA_2026_10.csv``) is classified as ``OUT_OF_SCOPE_POST_HOLDOUT``.

Why a dual-condition purge is required for every training fold:
    Sanitized operated flights allow ``dep_delay_min <= +2,880`` min (48 h) and
    ``dur_act_min <= 720`` min (12 h), so ``arr_act_utc - dep_sched_utc`` can
    legally reach 60 hours. A 48-hour departure-date purge alone does **not**
    guarantee that all training flights landed before the evaluation boundary.
    Therefore, for any evaluation boundary ``eval_start_utc``, training
    eligibility requires **both**:
    1. ``dep_sched_utc < eval_start_utc - departure_purge_horizon`` (48 h), and
    2. ``arr_act_utc <= eval_start_utc - CAUSAL_CUTOFF_HORIZON`` (2 h), the
       earliest T-2 h decision cutoff of any flight in the evaluation window
       (which strictly guarantees ``arr_act_utc < eval_start_utc``).

    Conversely, evaluation-window membership (``VALIDATION`` folds and
    ``HOLDOUT``) is assigned **strictly by ``dep_sched_utc`` alone**, never
    conditioned on ``arr_act_utc``, preventing post-cutoff selection bias.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from enum import StrEnum

from flight_ml.domain.cutoff import CAUSAL_CUTOFF_HORIZON, ensure_utc_datetime
from flight_ml.domain.errors import InvalidSplitBoundaryError

BRT_UTC_OFFSET: timedelta = timedelta(hours=-3)
BRT_TIMEZONE: timezone = timezone(BRT_UTC_OFFSET, name="BRT")

DEFAULT_DEPARTURE_PURGE_HOURS: int = 48
DEFAULT_DEPARTURE_PURGE_HORIZON: timedelta = timedelta(hours=DEFAULT_DEPARTURE_PURGE_HOURS)

ROLLING_ORIGIN_VALIDATION_YEAR: int = 2025
ROLLING_ORIGIN_FOLD_COUNT: int = 12

# Reference row counts from SCOPE.md Section 3 & M1 exit criteria.
REFERENCE_INITIAL_TRAIN_APPROX_COUNT: int = 1_500_000
REFERENCE_VALIDATION_2025_COUNT: int = 769_429
REFERENCE_HOLDOUT_2026_COUNT: int = 646_115


def brt_wall_to_utc(
    year: int,
    month: int,
    day: int,
    hour: int = 0,
    minute: int = 0,
    second: int = 0,
    microsecond: int = 0,
) -> datetime:
    """Convert a BRT (UTC-03:00) calendar wall-clock timestamp to UTC."""
    return datetime(
        year,
        month,
        day,
        hour,
        minute,
        second,
        microsecond,
        tzinfo=BRT_TIMEZONE,
    ).astimezone(UTC)


def utc_to_brt(timestamp_utc: datetime) -> datetime:
    """Normalize a timezone-aware datetime to BRT (UTC-03:00)."""
    normalized_utc = ensure_utc_datetime(timestamp_utc, field_name="timestamp_utc")
    return normalized_utc.astimezone(BRT_TIMEZONE)


# Canonical BRT-aligned UTC split boundaries:
# - 2023-01-01 00:00:00 BRT -> 2023-01-01 03:00:00 UTC
# - 2024-12-30 00:00:00 BRT -> 2024-12-30 03:00:00 UTC (end of 2024-12-29 BRT)
# - 2025-01-01 00:00:00 BRT -> 2025-01-01 03:00:00 UTC
# - 2026-01-01 00:00:00 BRT -> 2026-01-01 03:00:00 UTC
# - 2026-11-01 00:00:00 BRT -> 2026-11-01 03:00:00 UTC (end of Oct/2026 BRT)
TRAIN_START_UTC: datetime = brt_wall_to_utc(2023, 1, 1)
INITIAL_TRAIN_END_UTC: datetime = brt_wall_to_utc(2024, 12, 30)
VALIDATION_START_UTC: datetime = brt_wall_to_utc(2025, 1, 1)
HOLDOUT_START_UTC: datetime = brt_wall_to_utc(2026, 1, 1)
HOLDOUT_END_UTC: datetime = brt_wall_to_utc(2026, 11, 1)


class SplitPartition(StrEnum):
    """Top-level temporal partition assigned strictly from ``dep_sched_utc``.

    Note:
        ``INITIAL_TRAIN`` in this enum denotes scheduled-departure membership
        in ``[TRAIN_START_UTC, INITIAL_TRAIN_END_UTC)``. Constructing an actual
        training fold must also apply the arrival-completion cutoff check in
        :class:`PurgeWindowSpec`.
    """

    OUT_OF_SCOPE_PRE_2023 = "out_of_scope_pre_2023"
    INITIAL_TRAIN = "initial_train"
    PURGED_2024_2025 = "purged_2024_2025"
    VALIDATION = "validation"
    HOLDOUT = "holdout"
    OUT_OF_SCOPE_POST_HOLDOUT = "out_of_scope_post_holdout"


class HoldoutAccessPurpose(StrEnum):
    """Explicitly permitted operational intents for reading the 2026 holdout."""

    FINAL_EVALUATION = "final_evaluation"
    OPERATIONAL_REPLAY = "operational_replay"


@dataclass(frozen=True, slots=True)
class PurgeWindowSpec:
    """Dual-condition causal purge specification before an evaluation boundary.

    Attributes:
        eval_start_utc: Inclusive UTC start instant of the evaluation window
            being protected (e.g., ``2025-01-01T03:00:00Z`` for ``2025-01-01
            00:00 BRT``).
        departure_purge_horizon: Scheduled-departure buffer subtracted from
            ``eval_start_utc`` (defaults to ``48 h``). Must be at least the
            T-2 h causal cutoff horizon (``>= 2 h``).
    """

    eval_start_utc: datetime
    departure_purge_horizon: timedelta = DEFAULT_DEPARTURE_PURGE_HORIZON

    def __post_init__(self) -> None:
        eval_utc = ensure_utc_datetime(self.eval_start_utc, field_name="eval_start_utc")
        if not isinstance(self.departure_purge_horizon, timedelta):
            raise InvalidSplitBoundaryError(
                "departure_purge_horizon must be a timedelta; "
                f"got {type(self.departure_purge_horizon).__name__}."
            )
        if self.departure_purge_horizon < CAUSAL_CUTOFF_HORIZON:
            raise InvalidSplitBoundaryError(
                "departure_purge_horizon must be at least the T-2 h causal cutoff horizon "
                f"({CAUSAL_CUTOFF_HORIZON}); got {self.departure_purge_horizon}."
            )
        object.__setattr__(self, "eval_start_utc", eval_utc)

    @property
    def departure_cutoff_utc(self) -> datetime:
        """Exclusive upper bound on ``dep_sched_utc`` for training rows."""
        return self.eval_start_utc - self.departure_purge_horizon

    @property
    def earliest_eval_cutoff_utc(self) -> datetime:
        """Earliest T-2 h prediction cutoff of any flight in the evaluation window."""
        return self.eval_start_utc - CAUSAL_CUTOFF_HORIZON

    @property
    def arrival_completion_cutoff_utc(self) -> datetime:
        """Inclusive upper bound on ``arr_act_utc`` for training rows.

        Equals ``eval_start_utc - 2 h`` so every training label is realized at
        or before the earliest T-2 h decision cutoff in the evaluation window,
        which also strictly guarantees ``arr_act_utc < eval_start_utc``.
        """
        return self.earliest_eval_cutoff_utc

    def is_departure_purged(self, dep_sched_utc: datetime) -> bool:
        """Return True iff ``dep_sched_utc`` falls in ``[departure_cutoff_utc, eval_start_utc)``."""
        dep_utc = ensure_utc_datetime(dep_sched_utc, field_name="dep_sched_utc")
        return self.departure_cutoff_utc <= dep_utc < self.eval_start_utc

    def is_arrival_tail_purged(
        self,
        *,
        dep_sched_utc: datetime,
        arr_act_utc: datetime,
    ) -> bool:
        """Return True iff a pre-cutoff departure landed after ``arrival_completion_cutoff_utc``."""
        dep_utc = ensure_utc_datetime(dep_sched_utc, field_name="dep_sched_utc")
        arr_utc = ensure_utc_datetime(arr_act_utc, field_name="arr_act_utc")
        return dep_utc < self.departure_cutoff_utc and arr_utc > self.arrival_completion_cutoff_utc

    def is_training_eligible(
        self,
        *,
        dep_sched_utc: datetime,
        arr_act_utc: datetime,
        window_start_utc: datetime = TRAIN_START_UTC,
    ) -> bool:
        """Return True iff a flight satisfies both departure and arrival-completion bounds."""
        start_utc = ensure_utc_datetime(window_start_utc, field_name="window_start_utc")
        if start_utc >= self.departure_cutoff_utc:
            raise InvalidSplitBoundaryError(
                f"window_start_utc ({start_utc.isoformat()}) must precede "
                f"departure_cutoff_utc ({self.departure_cutoff_utc.isoformat()})."
            )
        dep_utc = ensure_utc_datetime(dep_sched_utc, field_name="dep_sched_utc")
        arr_utc = ensure_utc_datetime(arr_act_utc, field_name="arr_act_utc")
        return (
            start_utc <= dep_utc < self.departure_cutoff_utc
            and arr_utc <= self.arrival_completion_cutoff_utc
        )


@dataclass(frozen=True, slots=True)
class RollingOriginFoldSpec:
    """Immutable specification of one expanding-window rolling-origin fold."""

    fold_index: int
    fold_label: str
    train_start_utc: datetime
    purge_spec: PurgeWindowSpec
    val_start_utc: datetime
    val_end_utc: datetime

    def __post_init__(self) -> None:
        if isinstance(self.fold_index, bool) or not isinstance(self.fold_index, int):
            raise InvalidSplitBoundaryError(
                f"fold_index must be an integer; got {type(self.fold_index).__name__}."
            )
        if self.fold_index < 1:
            raise InvalidSplitBoundaryError(f"fold_index must be >= 1; got {self.fold_index}.")
        if not isinstance(self.fold_label, str) or not self.fold_label.strip():
            raise InvalidSplitBoundaryError("fold_label must be a non-empty string.")
        if not isinstance(self.purge_spec, PurgeWindowSpec):
            raise InvalidSplitBoundaryError(
                f"purge_spec must be a PurgeWindowSpec; got {type(self.purge_spec).__name__}."
            )

        tr_start = ensure_utc_datetime(self.train_start_utc, field_name="train_start_utc")
        v_start = ensure_utc_datetime(self.val_start_utc, field_name="val_start_utc")
        v_end = ensure_utc_datetime(self.val_end_utc, field_name="val_end_utc")

        if self.purge_spec.eval_start_utc != v_start:
            raise InvalidSplitBoundaryError(
                f"purge_spec.eval_start_utc ({self.purge_spec.eval_start_utc.isoformat()}) "
                f"must equal val_start_utc ({v_start.isoformat()})."
            )
        if tr_start >= self.purge_spec.departure_cutoff_utc:
            raise InvalidSplitBoundaryError(
                f"train_start_utc ({tr_start.isoformat()}) must precede "
                f"purge_spec.departure_cutoff_utc "
                f"({self.purge_spec.departure_cutoff_utc.isoformat()})."
            )
        if v_end <= v_start:
            raise InvalidSplitBoundaryError(
                f"val_end_utc ({v_end.isoformat()}) must be strictly after "
                f"val_start_utc ({v_start.isoformat()})."
            )
        if v_end > HOLDOUT_START_UTC:
            raise InvalidSplitBoundaryError(
                f"Rolling-origin validation fold {self.fold_label!r} val_end_utc "
                f"({v_end.isoformat()}) must not cross HOLDOUT_START_UTC "
                f"({HOLDOUT_START_UTC.isoformat()})."
            )

        object.__setattr__(self, "fold_label", self.fold_label.strip())
        object.__setattr__(self, "train_start_utc", tr_start)
        object.__setattr__(self, "val_start_utc", v_start)
        object.__setattr__(self, "val_end_utc", v_end)

    @property
    def train_departure_end_utc(self) -> datetime:
        """Exclusive upper bound on ``dep_sched_utc`` for this fold's training set."""
        return self.purge_spec.departure_cutoff_utc

    @property
    def train_arrival_cutoff_utc(self) -> datetime:
        """Inclusive upper bound on ``arr_act_utc`` for this fold's training set."""
        return self.purge_spec.arrival_completion_cutoff_utc


def classify_scheduled_departure(dep_sched_utc: datetime) -> SplitPartition:
    """Assign a scheduled departure timestamp strictly to its canonical BRT partition.

    Never inspects file names, ``reference_date``, or post-cutoff outcomes.
    """
    dep_utc = ensure_utc_datetime(dep_sched_utc, field_name="dep_sched_utc")
    if dep_utc < TRAIN_START_UTC:
        return SplitPartition.OUT_OF_SCOPE_PRE_2023
    if dep_utc < INITIAL_TRAIN_END_UTC:
        return SplitPartition.INITIAL_TRAIN
    if dep_utc < VALIDATION_START_UTC:
        return SplitPartition.PURGED_2024_2025
    if dep_utc < HOLDOUT_START_UTC:
        return SplitPartition.VALIDATION
    if dep_utc < HOLDOUT_END_UTC:
        return SplitPartition.HOLDOUT
    return SplitPartition.OUT_OF_SCOPE_POST_HOLDOUT


def build_initial_train_purge_spec(
    *,
    departure_purge_horizon: timedelta = DEFAULT_DEPARTURE_PURGE_HORIZON,
) -> PurgeWindowSpec:
    """Build the canonical 2024/2025 boundary purge spec (``eval_start_utc = 2025-01-01 BRT``)."""
    return PurgeWindowSpec(
        eval_start_utc=VALIDATION_START_UTC,
        departure_purge_horizon=departure_purge_horizon,
    )


def build_2025_2026_boundary_purge_spec(
    *,
    departure_purge_horizon: timedelta = DEFAULT_DEPARTURE_PURGE_HORIZON,
) -> PurgeWindowSpec:
    """Build the canonical 2025/2026 boundary purge spec (``eval_start_utc = 2026-01-01 BRT``).

    Used whenever 2025 labels are consumed as supervised fitting targets for an
    artifact deployed onto the 2026 holdout (e.g., fitting the post-hoc
    ``FrozenEstimator`` calibrator on 2025 out-of-fold predictions in M1-10/M1-12).
    """
    return PurgeWindowSpec(
        eval_start_utc=HOLDOUT_START_UTC,
        departure_purge_horizon=departure_purge_horizon,
    )


def build_2025_rolling_origin_fold_specs(
    *,
    departure_purge_horizon: timedelta = DEFAULT_DEPARTURE_PURGE_HORIZON,
) -> tuple[RollingOriginFoldSpec, ...]:
    """Build the 12 expanding-window monthly BRT folds covering Jan-Dec/2025."""
    folds: list[RollingOriginFoldSpec] = []
    for month in range(1, ROLLING_ORIGIN_FOLD_COUNT + 1):
        val_start_utc = brt_wall_to_utc(ROLLING_ORIGIN_VALIDATION_YEAR, month, 1)
        val_end_utc = (
            HOLDOUT_START_UTC
            if month == ROLLING_ORIGIN_FOLD_COUNT
            else brt_wall_to_utc(ROLLING_ORIGIN_VALIDATION_YEAR, month + 1, 1)
        )
        purge_spec = PurgeWindowSpec(
            eval_start_utc=val_start_utc,
            departure_purge_horizon=departure_purge_horizon,
        )
        folds.append(
            RollingOriginFoldSpec(
                fold_index=month,
                fold_label=f"{ROLLING_ORIGIN_VALIDATION_YEAR:04d}-{month:02d}",
                train_start_utc=TRAIN_START_UTC,
                purge_spec=purge_spec,
                val_start_utc=val_start_utc,
                val_end_utc=val_end_utc,
            )
        )
    return tuple(folds)
