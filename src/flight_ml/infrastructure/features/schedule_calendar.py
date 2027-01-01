"""Schedule, route, airline, airport, and Brazilian calendar/holiday features.

Computes the 25 non-historical Step 1 features knowable deterministically from
each flight's published schedule, OurAirports Brazilian aerodrome metadata, and
the statutory Brazilian holiday calendar — with zero reliance on post-cutoff
fields or future flight rows.

Two-stage serving parity:
1. :func:`build_schedule_calendar_index` — precomputes canonical ICAO mappings,
   aerodrome coordinates/elevations, and sorted statutory holiday dates once so
   low-latency single-flight serving (``M2-02``) avoids rebuilding the 8,154-row
   OurAirports lookup table on every request.
2. :func:`query_schedule_and_calendar_features` — executes an O(M log H) pure-Python
   fast path for small/single-row serving batches (``<= 64`` rows) and vectorized
   Polars joins for large offline training batches, verified to ``<= 1e-12`` parity.
   :func:`build_schedule_and_calendar_features` remains a backwards-compatible
   convenience wrapper.
"""

from __future__ import annotations

import calendar
import math
from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from types import MappingProxyType
from typing import Literal

import polars as pl

from flight_ml.domain import METRO_HUB_ICAOS, InvalidTimestampError
from flight_ml.infrastructure.data.auxiliary_ingestion import build_aerodrome_code_lookup
from flight_ml.infrastructure.features.math_helpers import (
    EARTH_MEAN_RADIUS_KM,
    MAX_HOLIDAY_DISTANCE_DAYS,
    MIN_VALID_ROUTE_DISTANCE_KM,
    haversine_distance_km,
)

UNKNOWN_EQUIPMENT_TOKEN = "UNKNOWN"
_UTC_TO_BRT_OFFSET = "-3h"
_UTC_TO_BRT_DELTA = timedelta(hours=3)
_FAST_PATH_MAX_ROWS: int = 64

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


@dataclass(frozen=True)
class ScheduleCalendarIndex:
    """Immutable pre-indexed OurAirports and statutory holiday reference tables."""

    code_to_canonical: Mapping[str, str]
    aerodrome_meta: Mapping[str, tuple[float | None, float | None, float | None]]
    unique_aerodromes: pl.DataFrame
    holiday_dates_sorted: tuple[date, ...]
    holiday_dates_set: frozenset[date]
    unique_holidays: pl.DataFrame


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
        .rechunk()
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
        .rechunk()
    )


def build_schedule_calendar_index(
    aerodromes_df: pl.DataFrame,
    holidays_df: pl.DataFrame,
) -> ScheduleCalendarIndex:
    """Precompute immutable aerodrome and Brazilian holiday lookups for fast serving."""
    code_to_canonical, unique_aero = _prepare_unique_aerodromes(aerodromes_df)
    unique_holidays = _extract_sorted_holiday_dates(holidays_df)

    aero_meta: dict[str, tuple[float | None, float | None, float | None]] = {}
    for row in unique_aero.iter_rows(named=True):
        icao = str(row["canonical_icao"])
        lat = float(row["latitude_deg"]) if row["latitude_deg"] is not None else None
        lon = float(row["longitude_deg"]) if row["longitude_deg"] is not None else None
        elev = float(row["elevation_ft"]) if row["elevation_ft"] is not None else None
        aero_meta[icao] = (lat, lon, elev)

    sorted_dates = tuple(unique_holidays["holiday_date"].to_list())
    return ScheduleCalendarIndex(
        code_to_canonical=MappingProxyType(code_to_canonical),
        aerodrome_meta=MappingProxyType(aero_meta),
        unique_aerodromes=unique_aero,
        holiday_dates_sorted=sorted_dates,
        holiday_dates_set=frozenset(sorted_dates),
        unique_holidays=unique_holidays,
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


def _parse_positive_seat_count(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        try:
            val = float(stripped)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val


def _query_schedule_calendar_fast(
    flights_df: pl.DataFrame,
    index: ScheduleCalendarIndex,
) -> pl.DataFrame:
    """O(M log H) fast serving path matching vectorized Polars batch math to <= 1e-12."""
    code_to_canonical = index.code_to_canonical
    aero_meta = index.aerodrome_meta
    hol_sorted = index.holiday_dates_sorted
    hol_set = index.holiday_dates_set
    n_hols = len(hol_sorted)

    has_dur = "dur_sched_min" in flights_df.columns
    has_equip = "equipment_model" in flights_df.columns
    has_seats = "seat_count" in flights_df.columns
    has_codeshare = "codeshare" in flights_df.columns

    flight_keys = [str(v) for v in flights_df["flight_key"].to_list()]
    airlines_raw = flights_df["airline_icao"].to_list()
    origins_raw = flights_df["origin_icao"].to_list()
    dests_raw = flights_df["dest_icao"].to_list()
    dep_scheds = flights_df["dep_sched_utc"].to_list()
    arr_scheds = flights_df["arr_sched_utc"].to_list()
    durs_raw = flights_df["dur_sched_min"].to_list() if has_dur else None
    equips_raw = flights_df["equipment_model"].to_list() if has_equip else None
    seats_raw = flights_df["seat_count"].to_list() if has_seats else None
    cs_raw = flights_df["codeshare"].to_list() if has_codeshare else None

    out_airline: list[str] = []
    out_orig: list[str] = []
    out_dest: list[str] = []
    out_equip: list[str] = []
    out_dur: list[float | None] = []
    out_hour: list[int] = []
    out_tod_sin: list[float] = []
    out_tod_cos: list[float] = []
    out_seats: list[float | None] = []
    out_cs: list[int] = []
    out_dist: list[float | None] = []
    out_pad: list[float | None] = []
    out_oelev: list[float | None] = []
    out_delev: list[float | None] = []
    out_ometro: list[int] = []
    out_dmetro: list[int] = []
    out_dow: list[int] = []
    out_wknd: list[int] = []
    out_doy_sin: list[float] = []
    out_doy_cos: list[float] = []
    out_hol: list[int] = []
    out_eve: list[int] = []
    out_after: list[int] = []
    out_bridge: list[int] = []
    out_hol_dist: list[int] = []

    two_pi = 2.0 * math.pi
    for i in range(len(flight_keys)):
        airline = str(airlines_raw[i]).strip().upper()
        orig_norm = str(origins_raw[i]).strip().upper()
        dest_norm = str(dests_raw[i]).strip().upper()
        orig = code_to_canonical.get(orig_norm, orig_norm)
        dest = code_to_canonical.get(dest_norm, dest_norm)

        if equips_raw is None or equips_raw[i] is None:
            equip = UNKNOWN_EQUIPMENT_TOKEN
        else:
            cleaned_eq = str(equips_raw[i]).strip().upper()
            equip = cleaned_eq if cleaned_eq else UNKNOWN_EQUIPMENT_TOKEN

        dep_dt: datetime = dep_scheds[i].astimezone(UTC)
        arr_dt: datetime = arr_scheds[i].astimezone(UTC)

        if durs_raw is not None:
            raw_dur = durs_raw[i]
            dur_val: float | None = float(raw_dur) if raw_dur is not None else None
        else:
            # Match Polars (arr_sched_utc - dep_sched_utc).dt.total_seconds() / 60.0
            delta = arr_dt - dep_dt
            total_whole_sec = delta.days * 86_400 + delta.seconds
            dur_val = float(total_whole_sec) / 60.0

        seat_val = _parse_positive_seat_count(seats_raw[i]) if seats_raw is not None else None

        if cs_raw is None or cs_raw[i] is None:
            is_cs = 0
        else:
            is_cs = 1 if str(cs_raw[i]).strip() != "" else 0

        dep_brt = (dep_dt - _UTC_TO_BRT_DELTA).replace(tzinfo=None)
        dep_hour = dep_brt.hour
        min_of_day = dep_hour * 60.0 + float(dep_brt.minute) + float(dep_brt.second) / 60.0
        # Polars constant-folds ``/ 1440.0`` to ``* (1.0 / 1440.0)`` in batch mode;
        # match that exact IEEE 754 order so LightGBM splits on discrete 5-min bins
        # never flip on a 1-ULP difference between batch training and fast serving.
        tod_angle = (two_pi * min_of_day) * (1.0 / 1440.0)
        tod_sin = math.sin(tod_angle)
        tod_cos = math.cos(tod_angle)

        o_lat, o_lon, o_elev = aero_meta.get(orig, (None, None, None))
        d_lat, d_lon, d_elev = aero_meta.get(dest, (None, None, None))

        if o_lat is not None and o_lon is not None and d_lat is not None and d_lon is not None:
            dist_km: float | None = haversine_distance_km(o_lat, o_lon, d_lat, d_lon)
        else:
            dist_km = None

        if (
            dur_val is not None
            and dur_val > 0.0
            and dist_km is not None
            and dist_km > MIN_VALID_ROUTE_DISTANCE_KM
        ):
            # Match Polars constant-folded ``dur_sched_min / (route_distance_km / 100.0)``.
            block_pad: float | None = dur_val / (dist_km * (1.0 / 100.0))
        else:
            block_pad = None

        o_metro = 1 if orig in METRO_HUB_ICAOS else 0
        d_metro = 1 if dest in METRO_HUB_ICAOS else 0

        dep_date = dep_brt.date()
        dow = dep_date.isoweekday()
        is_wknd = 1 if dow in (6, 7) else 0
        days_in_yr = 366.0 if calendar.isleap(dep_date.year) else 365.0
        doy_zero = float(dep_date.timetuple().tm_yday - 1)
        doy_angle = (two_pi * doy_zero) / days_in_yr
        doy_sin = math.sin(doy_angle)
        doy_cos = math.cos(doy_angle)

        if n_hols == 0:
            is_hol = 0
            is_eve = 0
            is_after = 0
            is_bridge = 0
            nearest_days = MAX_HOLIDAY_DISTANCE_DAYS
        else:
            is_hol = 1 if dep_date in hol_set else 0
            is_eve = 1 if (dep_date + timedelta(days=1)) in hol_set else 0
            is_after = 1 if (dep_date - timedelta(days=1)) in hol_set else 0
            is_bridge = (
                1
                if (is_hol == 0 and ((dow == 5 and is_after == 1) or (dow == 1 and is_eve == 1)))
                else 0
            )
            pos = bisect_left(hol_sorted, dep_date)
            best = MAX_HOLIDAY_DISTANCE_DAYS
            if pos < n_hols:
                cand_next = abs((hol_sorted[pos] - dep_date).days)
                if cand_next < best:
                    best = cand_next
            if pos > 0:
                cand_prev = abs((dep_date - hol_sorted[pos - 1]).days)
                if cand_prev < best:
                    best = cand_prev
            nearest_days = best

        out_airline.append(airline)
        out_orig.append(orig)
        out_dest.append(dest)
        out_equip.append(equip)
        out_dur.append(dur_val)
        out_hour.append(dep_hour)
        out_tod_sin.append(tod_sin)
        out_tod_cos.append(tod_cos)
        out_seats.append(seat_val)
        out_cs.append(is_cs)
        out_dist.append(dist_km)
        out_pad.append(block_pad)
        out_oelev.append(o_elev)
        out_delev.append(d_elev)
        out_ometro.append(o_metro)
        out_dmetro.append(d_metro)
        out_dow.append(dow)
        out_wknd.append(is_wknd)
        out_doy_sin.append(doy_sin)
        out_doy_cos.append(doy_cos)
        out_hol.append(is_hol)
        out_eve.append(is_eve)
        out_after.append(is_after)
        out_bridge.append(is_bridge)
        out_hol_dist.append(nearest_days)

    return pl.DataFrame(
        {
            "flight_key": flight_keys,
            "airline_icao": out_airline,
            "origin_icao": out_orig,
            "dest_icao": out_dest,
            "equipment_model": out_equip,
            "dur_sched_min": out_dur,
            "dep_hour_brt": out_hour,
            "dep_tod_sin": out_tod_sin,
            "dep_tod_cos": out_tod_cos,
            "seat_count": out_seats,
            "is_codeshare": out_cs,
            "route_distance_km": out_dist,
            "sched_block_min_per_100km": out_pad,
            "origin_elevation_ft": out_oelev,
            "dest_elevation_ft": out_delev,
            "origin_is_metro_hub": out_ometro,
            "dest_is_metro_hub": out_dmetro,
            "dep_dow_brt": out_dow,
            "is_weekend_brt": out_wknd,
            "dep_doy_sin": out_doy_sin,
            "dep_doy_cos": out_doy_cos,
            "is_holiday_brt": out_hol,
            "is_holiday_eve_brt": out_eve,
            "is_day_after_holiday_brt": out_after,
            "is_bridge_day_brt": out_bridge,
            "days_to_nearest_holiday_brt": out_hol_dist,
        },
        schema=_EMPTY_SCHEDULE_CALENDAR_SCHEMA,
    )


def _query_schedule_calendar_batch(
    flights_df: pl.DataFrame,
    index: ScheduleCalendarIndex,
) -> pl.DataFrame:
    """Vectorized Polars batch path over pre-indexed aerodromes and holidays."""
    code_to_canonical = dict(index.code_to_canonical)
    unique_aero = index.unique_aerodromes
    unique_holidays = index.unique_holidays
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
        holiday_list = list(index.holiday_dates_sorted)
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


def query_schedule_and_calendar_features(
    flights_df: pl.DataFrame,
    index: ScheduleCalendarIndex,
    *,
    _execution_path: Literal["auto", "fast", "batch"] = "auto",
) -> pl.DataFrame:
    """Query the 25 schedule, route, airport, calendar, and holiday features using ``index``."""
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

    if flights_df.height == 0:
        return pl.DataFrame(schema=_EMPTY_SCHEDULE_CALENDAR_SCHEMA)

    use_fast = _execution_path == "fast" or (
        _execution_path == "auto" and flights_df.height <= _FAST_PATH_MAX_ROWS
    )
    if use_fast:
        return _query_schedule_calendar_fast(flights_df, index)
    return _query_schedule_calendar_batch(flights_df, index)


def build_schedule_and_calendar_features(
    flights_df: pl.DataFrame,
    *,
    aerodromes_df: pl.DataFrame,
    holidays_df: pl.DataFrame,
) -> pl.DataFrame:
    """Build the 25 Step 1 schedule, route, airport, calendar, and holiday features.

    Convenience wrapper building :class:`ScheduleCalendarIndex` and calling
    :func:`query_schedule_and_calendar_features`.
    """
    index = build_schedule_calendar_index(aerodromes_df, holidays_df)
    return query_schedule_and_calendar_features(flights_df, index)
