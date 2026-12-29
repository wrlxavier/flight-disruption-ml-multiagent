"""Schedule, route, airline, airport, and Brazilian calendar/holiday features.

Computes the 25 non-historical Step 1 features knowable deterministically from
each flight's published schedule, OurAirports Brazilian aerodrome metadata, and
the statutory Brazilian holiday calendar — with zero reliance on post-cutoff
fields or future flight rows.

Key design guarantees:
- **Uniform BRT wall-clock decomposition:** scheduled timestamps are shifted
  from validated UTC to BRT (``UTC-03:00``) before extracting integer
  ``dep_hour_brt`` (``0..23``), minute-of-day cyclical encodings, ISO weekday,
  leap-year-aware day-of-year cyclical encodings (``366.0`` in leap years vs.
  ``365.0`` in non-leap years), and statutory holiday proximity.
- **Cross-year & empty-holiday safety:** ``is_holiday_eve_brt``,
  ``is_day_after_holiday_brt``, ``is_bridge_day_brt``, and
  ``days_to_nearest_holiday_brt`` operate across all years present in
  ``holidays_df`` (so ``2025-12-31`` sees ``2026-01-01``) and degrade cleanly
  to ``0`` / ``30`` when ``holidays_df`` is empty.
- **Zero ``NaN`` / ``±inf`` & unmapped-ICAO resilience:** invalid ``seat_count <= 0``,
  ``dur_sched_min <= 0``, or missing aerodrome coordinates emit Polars ``null``
  (Python ``None``, accepted by :class:`flight_ml.domain.ContextSnapshot`)
  rather than IEEE ``NaN`` or ``±inf``.
- **Input order invariance:** temporary ``_row_idx`` tracking preserves exact
  caller row ordering across sorted ``join_asof`` lookups, even on unsorted or
  randomly shuffled inputs.
"""

from __future__ import annotations

import math

import polars as pl

from flight_ml.domain import METRO_HUB_ICAOS, InvalidTimestampError
from flight_ml.infrastructure.data.auxiliary_ingestion import build_aerodrome_code_lookup
from flight_ml.infrastructure.features.math_helpers import (
    EARTH_MEAN_RADIUS_KM,
    MAX_HOLIDAY_DISTANCE_DAYS,
    MIN_VALID_ROUTE_DISTANCE_KM,
)

UNKNOWN_EQUIPMENT_TOKEN = "UNKNOWN"
_UTC_TO_BRT_OFFSET = "-3h"

SCHEDULE_CALENDAR_OUTPUT_COLUMNS: tuple[str, ...] = (
    "airline_icao",
    "origin_icao",
    "dest_icao",
    "equipment_model",
    "dur_sched_min",
    "dep_hour_brt",
    "dep_tod_sin",
    "dep_tod_cos",
    "seat_count",
    "is_codeshare",
    "route_distance_km",
    "sched_block_min_per_100km",
    "origin_elevation_ft",
    "dest_elevation_ft",
    "origin_is_metro_hub",
    "dest_is_metro_hub",
    "dep_dow_brt",
    "is_weekend_brt",
    "dep_doy_sin",
    "dep_doy_cos",
    "is_holiday_brt",
    "is_holiday_eve_brt",
    "is_day_after_holiday_brt",
    "is_bridge_day_brt",
    "days_to_nearest_holiday_brt",
)

_EMPTY_SCHEDULE_CALENDAR_SCHEMA: pl.Schema = pl.Schema(
    {
        "flight_key": pl.String,
        "airline_icao": pl.String,
        "origin_icao": pl.String,
        "dest_icao": pl.String,
        "equipment_model": pl.String,
        "dur_sched_min": pl.Float64,
        "dep_hour_brt": pl.Int8,
        "dep_tod_sin": pl.Float64,
        "dep_tod_cos": pl.Float64,
        "seat_count": pl.Float64,
        "is_codeshare": pl.Int8,
        "route_distance_km": pl.Float64,
        "sched_block_min_per_100km": pl.Float64,
        "origin_elevation_ft": pl.Float64,
        "dest_elevation_ft": pl.Float64,
        "origin_is_metro_hub": pl.Int8,
        "dest_is_metro_hub": pl.Int8,
        "dep_dow_brt": pl.Int8,
        "is_weekend_brt": pl.Int8,
        "dep_doy_sin": pl.Float64,
        "dep_doy_cos": pl.Float64,
        "is_holiday_brt": pl.Int8,
        "is_holiday_eve_brt": pl.Int8,
        "is_day_after_holiday_brt": pl.Int8,
        "is_bridge_day_brt": pl.Int8,
        "days_to_nearest_holiday_brt": pl.Int16,
    }
)


def _require_utc_column(df: pl.DataFrame, col_name: str) -> None:
    if col_name not in df.columns:
        raise InvalidTimestampError(f"Expected required UTC timestamp column {col_name!r}.")
    dtype = df.schema[col_name]
    if not isinstance(dtype, pl.Datetime) or dtype.time_zone != "UTC":
        raise InvalidTimestampError(
            f"Column {col_name!r} must have dtype Datetime(_, 'UTC'); got {dtype!r}."
        )
    null_count = df[col_name].null_count()
    if null_count > 0:
        raise InvalidTimestampError(f"Column {col_name!r} contains {null_count} null timestamp(s).")


def _prepare_unique_aerodromes(aerodromes_df: pl.DataFrame) -> tuple[dict[str, str], pl.DataFrame]:
    required = ("canonical_icao", "latitude_deg", "longitude_deg", "elevation_ft")
    missing = [col for col in required if col not in aerodromes_df.columns]
    if missing:
        raise ValueError(f"aerodromes_df is missing required column(s): {', '.join(missing)}")

    lookup = build_aerodrome_code_lookup(aerodromes_df)
    code_to_canonical = {code: match.canonical_icao for code, match in lookup.items()}

    sort_cols = [
        col for col in ("canonical_icao", "ident", "airport_id") if col in aerodromes_df.columns
    ]
    unique_aero = (
        aerodromes_df.sort(sort_cols, nulls_last=True)
        .unique(subset=["canonical_icao"], keep="first", maintain_order=True)
        .select(
            pl.col("canonical_icao").cast(pl.String),
            pl.col("latitude_deg").cast(pl.Float64),
            pl.col("longitude_deg").cast(pl.Float64),
            pl.col("elevation_ft").cast(pl.Float64),
        )
    )
    return code_to_canonical, unique_aero


def _extract_sorted_holiday_dates(holidays_df: pl.DataFrame) -> pl.DataFrame:
    if "holiday_date" not in holidays_df.columns:
        raise ValueError("holidays_df is missing required column 'holiday_date'.")
    if holidays_df.schema["holiday_date"] != pl.Date:
        raise ValueError(
            f"holidays_df['holiday_date'] must have dtype Date; "
            f"got {holidays_df.schema['holiday_date']!r}."
        )
    return (
        holidays_df.select(pl.col("holiday_date"))
        .filter(pl.col("holiday_date").is_not_null())
        .unique()
        .sort("holiday_date")
    )


def _haversine_expr(
    lat1_col: str,
    lon1_col: str,
    lat2_col: str,
    lon2_col: str,
) -> pl.Expr:
    lat1 = pl.col(lat1_col).radians()
    lon1 = pl.col(lon1_col).radians()
    lat2 = pl.col(lat2_col).radians()
    lon2 = pl.col(lon2_col).radians()

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (dlat / 2.0).sin().pow(2) + lat1.cos() * lat2.cos() * (dlon / 2.0).sin().pow(2)
    a_clamped = a.clip(0.0, 1.0)
    return (2.0 * EARTH_MEAN_RADIUS_KM * a_clamped.sqrt().arcsin()).cast(pl.Float64)


def build_schedule_and_calendar_features(
    flights_df: pl.DataFrame,
    *,
    aerodromes_df: pl.DataFrame,
    holidays_df: pl.DataFrame,
) -> pl.DataFrame:
    """Build the 25 Step 1 schedule, route, airport, calendar, and holiday features.

    Args:
        flights_df: Input scheduled or clean flight DataFrame containing at least
            ``flight_key``, ``airline_icao``, ``origin_icao``, ``dest_icao``,
            ``dep_sched_utc``, and ``arr_sched_utc`` (plus optional
            ``dur_sched_min``, ``equipment_model``, ``seat_count``, ``codeshare``).
        aerodromes_df: Canonical Brazilian OurAirports table (``aerodromes_br.parquet``).
        holidays_df: Statutory Brazilian holidays table (``holidays_br.parquet``).

    Returns:
        DataFrame preserving ``flights_df`` row order with ``flight_key`` followed
        by :data:`SCHEDULE_CALENDAR_OUTPUT_COLUMNS`.
    """
    required_cols = (
        "flight_key",
        "airline_icao",
        "origin_icao",
        "dest_icao",
        "dep_sched_utc",
        "arr_sched_utc",
    )
    missing_cols = [col for col in required_cols if col not in flights_df.columns]
    if missing_cols:
        raise ValueError(f"flights_df is missing required column(s): {', '.join(missing_cols)}")

    _require_utc_column(flights_df, "dep_sched_utc")
    _require_utc_column(flights_df, "arr_sched_utc")

    code_to_canonical, unique_aero = _prepare_unique_aerodromes(aerodromes_df)
    unique_holidays = _extract_sorted_holiday_dates(holidays_df)

    if flights_df.height == 0:
        return pl.DataFrame(schema=_EMPTY_SCHEDULE_CALENDAR_SCHEMA)

    metro_list = sorted(METRO_HUB_ICAOS)

    has_dur_sched = "dur_sched_min" in flights_df.columns
    has_equipment = "equipment_model" in flights_df.columns
    has_seat_count = "seat_count" in flights_df.columns
    has_codeshare = "codeshare" in flights_df.columns

    dur_expr = (
        pl.col("dur_sched_min").cast(pl.Float64)
        if has_dur_sched
        else (
            (pl.col("arr_sched_utc") - pl.col("dep_sched_utc")).dt.total_seconds().cast(pl.Float64)
            / 60.0
        )
    )

    if has_equipment:
        equip_clean = pl.col("equipment_model").cast(pl.String).str.strip_chars().str.to_uppercase()
        equip_expr = (
            pl.when(equip_clean.is_null() | (equip_clean == ""))
            .then(pl.lit(UNKNOWN_EQUIPMENT_TOKEN, dtype=pl.String))
            .otherwise(equip_clean)
        )
    else:
        equip_expr = pl.lit(UNKNOWN_EQUIPMENT_TOKEN, dtype=pl.String)

    if has_seat_count:
        raw_seats = pl.col("seat_count").cast(pl.Float64, strict=False)
        seat_expr = (
            pl.when(raw_seats.is_not_null() & (raw_seats > 0.0))
            .then(raw_seats)
            .otherwise(pl.lit(None, dtype=pl.Float64))
        )
    else:
        seat_expr = pl.lit(None, dtype=pl.Float64)

    if has_codeshare:
        cs_clean = pl.col("codeshare").cast(pl.String).str.strip_chars()
        codeshare_expr = (cs_clean.is_not_null() & (cs_clean != "")).cast(pl.Int8)
    else:
        codeshare_expr = pl.lit(0, dtype=pl.Int8)

    orig_norm = pl.col("origin_icao").cast(pl.String).str.strip_chars().str.to_uppercase()
    dest_norm = pl.col("dest_icao").cast(pl.String).str.strip_chars().str.to_uppercase()

    base = (
        flights_df.with_row_index("_row_idx")
        .with_columns(
            pl.col("flight_key").cast(pl.String).alias("flight_key"),
            pl.col("airline_icao")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_uppercase()
            .alias("airline_icao"),
            orig_norm.replace_strict(
                code_to_canonical,
                default=orig_norm,
                return_dtype=pl.String,
            ).alias("origin_icao"),
            dest_norm.replace_strict(
                code_to_canonical,
                default=dest_norm,
                return_dtype=pl.String,
            ).alias("dest_icao"),
            equip_expr.alias("equipment_model"),
            dur_expr.alias("dur_sched_min"),
            seat_expr.alias("seat_count"),
            codeshare_expr.alias("is_codeshare"),
            pl.col("dep_sched_utc")
            .dt.replace_time_zone(None)
            .dt.offset_by(_UTC_TO_BRT_OFFSET)
            .alias("_dep_brt"),
        )
        .select(
            [
                "_row_idx",
                "flight_key",
                "airline_icao",
                "origin_icao",
                "dest_icao",
                "equipment_model",
                "dur_sched_min",
                "seat_count",
                "is_codeshare",
                "_dep_brt",
            ]
        )
    )

    # Join origin and destination aerodrome coordinates & elevations.
    orig_aero = unique_aero.rename(
        {
            "canonical_icao": "origin_icao",
            "latitude_deg": "_orig_lat",
            "longitude_deg": "_orig_lon",
            "elevation_ft": "origin_elevation_ft",
        }
    )
    dest_aero = unique_aero.rename(
        {
            "canonical_icao": "dest_icao",
            "latitude_deg": "_dest_lat",
            "longitude_deg": "_dest_lon",
            "elevation_ft": "dest_elevation_ft",
        }
    )

    dep_min_of_day = (
        pl.col("_dep_brt").dt.hour().cast(pl.Float64) * 60.0
        + pl.col("_dep_brt").dt.minute().cast(pl.Float64)
        + pl.col("_dep_brt").dt.second().cast(pl.Float64) / 60.0
    )
    days_in_year = (
        pl.when(pl.col("_dep_date_brt").dt.is_leap_year())
        .then(pl.lit(366.0, dtype=pl.Float64))
        .otherwise(pl.lit(365.0, dtype=pl.Float64))
    )
    doy_zero_based = pl.col("_dep_date_brt").dt.ordinal_day().cast(pl.Float64) - 1.0

    enriched = (
        base.join(orig_aero, on="origin_icao", how="left")
        .join(dest_aero, on="dest_icao", how="left")
        .with_columns(
            pl.col("_dep_brt").dt.date().alias("_dep_date_brt"),
            pl.col("_dep_brt").dt.hour().cast(pl.Int8).alias("dep_hour_brt"),
            ((2.0 * math.pi * dep_min_of_day) / 1440.0).sin().cast(pl.Float64).alias("dep_tod_sin"),
            ((2.0 * math.pi * dep_min_of_day) / 1440.0).cos().cast(pl.Float64).alias("dep_tod_cos"),
            _haversine_expr("_orig_lat", "_orig_lon", "_dest_lat", "_dest_lon").alias(
                "route_distance_km"
            ),
            pl.col("origin_icao").is_in(metro_list).cast(pl.Int8).alias("origin_is_metro_hub"),
            pl.col("dest_icao").is_in(metro_list).cast(pl.Int8).alias("dest_is_metro_hub"),
        )
        .with_columns(
            pl.when(
                pl.col("dur_sched_min").is_not_null()
                & (pl.col("dur_sched_min") > 0.0)
                & pl.col("route_distance_km").is_not_null()
                & (pl.col("route_distance_km") > MIN_VALID_ROUTE_DISTANCE_KM)
            )
            .then(pl.col("dur_sched_min") / (pl.col("route_distance_km") / 100.0))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("sched_block_min_per_100km"),
            pl.col("_dep_date_brt").dt.weekday().cast(pl.Int8).alias("dep_dow_brt"),
            ((2.0 * math.pi * doy_zero_based) / days_in_year)
            .sin()
            .cast(pl.Float64)
            .alias("dep_doy_sin"),
            ((2.0 * math.pi * doy_zero_based) / days_in_year)
            .cos()
            .cast(pl.Float64)
            .alias("dep_doy_cos"),
        )
        .with_columns(
            pl.col("dep_dow_brt").is_in([6, 7]).cast(pl.Int8).alias("is_weekend_brt"),
        )
    )

    if unique_holidays.height == 0:
        with_holidays = enriched.with_columns(
            pl.lit(0, dtype=pl.Int8).alias("is_holiday_brt"),
            pl.lit(0, dtype=pl.Int8).alias("is_holiday_eve_brt"),
            pl.lit(0, dtype=pl.Int8).alias("is_day_after_holiday_brt"),
            pl.lit(0, dtype=pl.Int8).alias("is_bridge_day_brt"),
            pl.lit(MAX_HOLIDAY_DISTANCE_DAYS, dtype=pl.Int16).alias("days_to_nearest_holiday_brt"),
        )
    else:
        holiday_list = unique_holidays["holiday_date"].to_list()
        hol_prev_tbl = unique_holidays.rename({"holiday_date": "_prev_hol"})
        hol_next_tbl = unique_holidays.rename({"holiday_date": "_next_hol"})

        sorted_dates = enriched.select(["_row_idx", "_dep_date_brt"]).sort("_dep_date_brt")
        prev_joined = sorted_dates.join_asof(
            hol_prev_tbl,
            left_on="_dep_date_brt",
            right_on="_prev_hol",
            strategy="backward",
            allow_exact_matches=True,
            check_sortedness=True,
        )
        next_joined = prev_joined.join_asof(
            hol_next_tbl,
            left_on="_dep_date_brt",
            right_on="_next_hol",
            strategy="forward",
            allow_exact_matches=True,
            check_sortedness=True,
        ).select(
            "_row_idx",
            pl.min_horizontal(
                (pl.col("_dep_date_brt") - pl.col("_prev_hol")).dt.total_days().abs(),
                (pl.col("_next_hol") - pl.col("_dep_date_brt")).dt.total_days().abs(),
            )
            .fill_null(MAX_HOLIDAY_DISTANCE_DAYS)
            .clip(0, MAX_HOLIDAY_DISTANCE_DAYS)
            .cast(pl.Int16)
            .alias("days_to_nearest_holiday_brt"),
        )

        next_day_expr = pl.col("_dep_date_brt") + pl.duration(days=1)
        prev_day_expr = pl.col("_dep_date_brt") - pl.duration(days=1)

        with_holidays = (
            enriched.join(next_joined, on="_row_idx", how="left")
            .with_columns(
                pl.col("_dep_date_brt").is_in(holiday_list).cast(pl.Int8).alias("is_holiday_brt"),
                next_day_expr.is_in(holiday_list).cast(pl.Int8).alias("is_holiday_eve_brt"),
                prev_day_expr.is_in(holiday_list).cast(pl.Int8).alias("is_day_after_holiday_brt"),
            )
            .with_columns(
                (
                    (pl.col("is_holiday_brt") == 0)
                    & (
                        ((pl.col("dep_dow_brt") == 5) & (pl.col("is_day_after_holiday_brt") == 1))
                        | ((pl.col("dep_dow_brt") == 1) & (pl.col("is_holiday_eve_brt") == 1))
                    )
                )
                .cast(pl.Int8)
                .alias("is_bridge_day_brt"),
            )
        )

    return (
        with_holidays.sort("_row_idx")
        .select(["flight_key", *SCHEDULE_CALENDAR_OUTPUT_COLUMNS])
        .rechunk()
    )
