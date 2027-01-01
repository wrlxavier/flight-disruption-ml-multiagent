"""Polars schedule repository adapter implementing :class:`ScheduleRepositoryPort`.

Serves the full published scheduled flight population (including flights later
cancelled) strictly without post-cutoff outcome fields. Uses a pre-sorted
``(dep_sched_utc, flight_key)`` Polars table with ``Series.search_sorted`` over
physical ``Int64`` UTC epoch-microseconds for $O(\\log N)$ lookups within the
``< 25 ms`` P95 CPU serving budget.

For 2026 operational replay serving, loads data exclusively through the
outcome-free :func:`~flight_ml.infrastructure.data.holdout_entrypoints.load_holdout_for_replay`
entrypoint, preserving the 2026 Replay Firewall Boundary Contract.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from common.logging import StructuredLogger
from flight_ml.domain import (
    FlightKey,
    InvalidFlightError,
    InvalidTimestampError,
    ScheduledFlight,
    ensure_utc_datetime,
)
from flight_ml.infrastructure.data.holdout_entrypoints import load_holdout_for_replay
from flight_ml.infrastructure.data.vra_sanitizer import VRA_SCHEDULED_FILENAME

_EPOCH_UTC: datetime = datetime(1970, 1, 1, tzinfo=UTC)
_MICROSECOND: timedelta = timedelta(microseconds=1)
_MINUTE_US: int = 60_000_000

_REQUIRED_SCHEDULE_COLUMNS: tuple[str, ...] = (
    "flight_key",
    "airline_icao",
    "flight_number",
    "origin_icao",
    "dest_icao",
    "dep_sched_utc",
    "arr_sched_utc",
)

_OPTIONAL_SCHEDULE_COLUMNS: tuple[str, ...] = (
    "equipment_model",
    "seat_count",
    "codeshare",
)

_AIRLINE_PATTERN = r"^[A-Z0-9]{2,4}$"
_FLIGHT_NUMBER_PATTERN = r"^[A-Z0-9]+$"
_AERODROME_PATTERN = r"^[A-Z0-9]{4}$"

_SCHEDULE_LOGGER = StructuredLogger(
    logging.getLogger("flight_disruption.ml_engine.schedule_adapter"),
    service="ml-engine",
)


def _datetime_to_epoch_us(ts_utc: datetime) -> int:
    """Convert a UTC datetime to exact integer epoch microseconds without float drift."""
    return (ts_utc - _EPOCH_UTC) // _MICROSECOND


def _require_utc_datetime_col(df: pl.DataFrame, col_name: str) -> None:
    if col_name not in df.columns:
        raise InvalidTimestampError(f"Schedule DataFrame is missing required column {col_name!r}.")
    dtype = df.schema[col_name]
    if not isinstance(dtype, pl.Datetime) or dtype.time_zone != "UTC":
        raise InvalidTimestampError(
            f"Schedule column {col_name!r} must have dtype Datetime(_, 'UTC'); got {dtype!r}."
        )


def _row_to_scheduled_flight(row: dict[str, Any]) -> ScheduledFlight:
    seat_raw = row.get("seat_count")
    seat_count: int | None = int(seat_raw) if seat_raw is not None and int(seat_raw) > 0 else None
    return ScheduledFlight(
        airline_icao=str(row["airline_icao"]),
        flight_number=str(row["flight_number"]),
        origin_icao=str(row["origin_icao"]),
        dest_icao=str(row["dest_icao"]),
        dep_sched_utc=row["dep_sched_utc"],
        arr_sched_utc=row["arr_sched_utc"],
        equipment_model=row.get("equipment_model"),
        seat_count=seat_count,
        codeshare=row.get("codeshare"),
    )


class PolarsScheduleRepositoryAdapter:
    """Concrete :class:`~flight_ml.application.ports.ScheduleRepositoryPort` over Polars.

    Structurally drops any post-cutoff outcome, status, or cancellation column
    at construction time while retaining 100% of valid scheduled flights
    (including flights later cancelled).
    """

    def __init__(
        self,
        scheduled_df: pl.DataFrame,
        *,
        logger: StructuredLogger | None = None,
    ) -> None:
        if not isinstance(scheduled_df, pl.DataFrame):
            raise TypeError(
                f"scheduled_df must be a Polars DataFrame; got {type(scheduled_df).__name__}."
            )
        missing = [c for c in _REQUIRED_SCHEDULE_COLUMNS if c not in scheduled_df.columns]
        if missing:
            raise ValueError(
                f"scheduled_df is missing required schedule column(s): {', '.join(missing)}"
            )
        _require_utc_datetime_col(scheduled_df, "dep_sched_utc")
        _require_utc_datetime_col(scheduled_df, "arr_sched_utc")

        self._logger = logger or _SCHEDULE_LOGGER

        # Structural quarantine: project strictly to pre-cutoff schedule columns only.
        has_equip = "equipment_model" in scheduled_df.columns
        has_seats = "seat_count" in scheduled_df.columns
        has_codeshare = "codeshare" in scheduled_df.columns

        equip_expr = (
            pl.col("equipment_model")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .replace("", None)
            if has_equip
            else pl.lit(None, dtype=pl.String)
        )
        # Match schedule_calendar.py: non-positive seat_count normalized to None.
        seat_raw = pl.col("seat_count").cast(pl.Int64, strict=False) if has_seats else None
        seat_expr = (
            pl.when(seat_raw.is_not_null() & (seat_raw > 0)).then(seat_raw).otherwise(None)
            if seat_raw is not None
            else pl.lit(None, dtype=pl.Int64)
        )
        codeshare_expr = (
            pl.col("codeshare").cast(pl.String).str.strip_chars().replace("", None)
            if has_codeshare
            else pl.lit(None, dtype=pl.String)
        )

        normalized = scheduled_df.select(
            pl.col("flight_key").cast(pl.String).str.strip_chars().alias("flight_key"),
            pl.col("airline_icao")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .alias("airline_icao"),
            pl.col("flight_number")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .alias("flight_number"),
            pl.col("origin_icao")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .alias("origin_icao"),
            pl.col("dest_icao")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .alias("dest_icao"),
            pl.col("dep_sched_utc").cast(pl.Datetime("us", "UTC")).alias("dep_sched_utc"),
            pl.col("arr_sched_utc").cast(pl.Datetime("us", "UTC")).alias("arr_sched_utc"),
            equip_expr.alias("equipment_model"),
            seat_expr.alias("seat_count"),
            codeshare_expr.alias("codeshare"),
        )

        valid_mask = (
            pl.col("flight_key").is_not_null()
            & (pl.col("flight_key") != "")
            & pl.col("airline_icao").is_not_null()
            & pl.col("airline_icao").str.contains(_AIRLINE_PATTERN)
            & pl.col("flight_number").is_not_null()
            & pl.col("flight_number").str.contains(_FLIGHT_NUMBER_PATTERN)
            & pl.col("origin_icao").is_not_null()
            & pl.col("origin_icao").str.contains(_AERODROME_PATTERN)
            & pl.col("dest_icao").is_not_null()
            & pl.col("dest_icao").str.contains(_AERODROME_PATTERN)
            & (pl.col("origin_icao") != pl.col("dest_icao"))
            & pl.col("dep_sched_utc").is_not_null()
            & pl.col("arr_sched_utc").is_not_null()
            & (pl.col("arr_sched_utc") > pl.col("dep_sched_utc"))
        )

        valid_df = normalized.filter(valid_mask).sort(["dep_sched_utc", "flight_key"]).rechunk()
        skipped_count = normalized.height - valid_df.height
        if skipped_count > 0:
            self._logger.warning(
                "schedule_adapter_skipped_invalid_rows",
                skipped_count=skipped_count,
                retained_count=valid_df.height,
            )

        self._df: pl.DataFrame = valid_df
        self._dep_epoch_us: pl.Series = valid_df["dep_sched_utc"].dt.epoch("us").rechunk()
        self._skipped_invalid_row_count: int = skipped_count

    @classmethod
    def from_holdout_replay(
        cls,
        source: pl.DataFrame | Path,
        *,
        logger: StructuredLogger | None = None,
    ) -> PolarsScheduleRepositoryAdapter:
        """Load the 2026 holdout scheduled population strictly via ``load_holdout_for_replay``."""
        replay_df = load_holdout_for_replay(source)
        return cls(replay_df, logger=logger)

    @classmethod
    def from_replay_interim_dir(
        cls,
        interim_dir: Path,
        *,
        logger: StructuredLogger | None = None,
    ) -> PolarsScheduleRepositoryAdapter:
        """Load 2026 scheduled flights (including cancellations) from ``interim_dir``."""
        sched_path = interim_dir.resolve() / VRA_SCHEDULED_FILENAME
        if not sched_path.is_file():
            raise FileNotFoundError(f"Required scheduled VRA Parquet file not found: {sched_path}")
        return cls.from_holdout_replay(sched_path, logger=logger)

    @property
    def flight_count(self) -> int:
        """Number of valid scheduled flights indexed by this repository."""
        return self._df.height

    @property
    def skipped_invalid_row_count(self) -> int:
        """Count of malformed upstream schedule rows skipped at initialization."""
        return self._skipped_invalid_row_count

    @property
    def indexed_columns(self) -> tuple[str, ...]:
        """Exact columns retained in memory (strictly pre-cutoff schedule fields)."""
        return tuple(self._df.columns)

    def find_by_flight_key(self, flight_key: FlightKey) -> tuple[ScheduledFlight, ...]:
        """Return all scheduled flights matching ``flight_key`` in $O(\\log N)$ time."""
        if not isinstance(flight_key, FlightKey):
            raise InvalidFlightError(
                f"flight_key must be a FlightKey; got {type(flight_key).__name__}."
            )
        if self._df.height == 0:
            return ()

        # FlightKey formats dep_sched_utc to minute precision; search the exact 1-minute bucket.
        dep_us = _datetime_to_epoch_us(flight_key.dep_sched_utc)
        minute_start_us = (dep_us // _MINUTE_US) * _MINUTE_US
        minute_end_us = minute_start_us + _MINUTE_US

        lo = int(self._dep_epoch_us.search_sorted(minute_start_us, side="left"))
        hi = int(self._dep_epoch_us.search_sorted(minute_end_us, side="left"))
        if hi <= lo:
            return ()

        bucket = self._df.slice(lo, hi - lo).filter(pl.col("flight_key") == flight_key.value)
        if bucket.height == 0:
            return ()
        return tuple(_row_to_scheduled_flight(row) for row in bucket.iter_rows(named=True))

    def list_scheduled_flights(
        self,
        *,
        start_utc: datetime,
        end_utc: datetime,
    ) -> tuple[ScheduledFlight, ...]:
        """Return scheduled flights with ``start_utc <= dep_sched_utc < end_utc``."""
        start = ensure_utc_datetime(start_utc, field_name="start_utc")
        end = ensure_utc_datetime(end_utc, field_name="end_utc")
        if end <= start or self._df.height == 0:
            return ()

        start_us = _datetime_to_epoch_us(start)
        end_us = _datetime_to_epoch_us(end)

        lo = int(self._dep_epoch_us.search_sorted(start_us, side="left"))
        hi = int(self._dep_epoch_us.search_sorted(end_us, side="left"))
        if hi <= lo:
            return ()

        window_df = self._df.slice(lo, hi - lo)
        return tuple(_row_to_scheduled_flight(row) for row in window_df.iter_rows(named=True))
