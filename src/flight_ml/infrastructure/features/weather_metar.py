"""Causal T-2 h METAR weather feature builder (Step 3).

Provides a two-stage point-in-time weather feature engine so offline batch
training matrices and low-latency 1-row online serving (``M2-02``, ``< 25 ms``
P95 SLO) produce bit-for-bit identical outputs strictly bounded by the T-2 h
causal cutoff:

1. :func:`build_weather_metar_index` — validates unique ``(aerodrome_icao,
   valid_utc)`` METAR observations, canonicalizes station ICAOs via
   OurAirports, pre-derives non-null ``Int8`` present-weather indicators
   (``has_fog_mist``, ``has_thunderstorm``, ``has_precip``) and raw
   ``dewpoint_spread_c = temp_c - dewpoint_c`` **prior** to joining, and
   precomputes zero-copy per-station ``(offset, length)`` slices over a sorted
   physical epoch-microsecond timestamp array.

2. :func:`query_weather_metar_features` — performs a backward as-of lookup at
   ``cutoff_utc = dep_sched_utc - 2 h`` with closed tolerance interval
   ``[cutoff_utc - tolerance, cutoff_utc]`` (default ``tolerance = 2 h``) for
   both origin and destination aerodromes:
   - Emits ``origin_metar_missing`` (``0``/``1``), ``dest_metar_missing``
     (``0``/``1``), and composite ``metar_missing = origin_metar_missing |
     dest_metar_missing`` (designated via :data:`SNAPSHOT_METAR_MISSING_COLUMN`
     for :attr:`flight_ml.domain.ContextSnapshot.metar_missing` and Layer 3
     guardrail warnings).
   - Matched clear-sky bulletins (``wxcodes is null``) yield ``0`` for
     ``*_has_fog_mist``, ``*_has_thunderstorm``, and ``*_has_precip``, while
     unmatched endpoints (``*_metar_missing == 1``) yield Polars ``null`` for
     all meteorological features (never zero-imputing visibility, ceiling, or
     weather indicators).
   - Uses an $O(\\log N_{\\text{station}})$ ``Series.search_sorted`` fast path
     for small/single-row serving batches (``<= 64`` rows) and vectorized
     Polars backward ``join_asof`` for large offline batches, verified to be
     bit-for-bit identical.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from typing import Literal

import polars as pl

from flight_ml.domain import (
    CAUSAL_CUTOFF_HORIZON,
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    METAR_ASOF_TOLERANCE,
    CausalCutoffViolationError,
    InvalidSnapshotError,
    InvalidTimestampError,
    PostCutoffFeatureError,
    validate_metar_tolerance,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import build_aerodrome_code_lookup

# Boundary-safe WMO/ICAO Table 4678 regexes audited over 2023-2025 dev METAR.
THUNDERSTORM_WX_REGEX: str = r"(?:^|\s)[+-]?(?:VC)?TS[A-Z]*(?:\s|$)"
PRECIP_WX_REGEX: str = r"(?:^|\s)[+-]?(?:VC)?(?:SH|TS|FZ)?(?:DZ|RA|GR|GS|SH)(?:[A-Z]*)(?:\s|$)"

# Canonical column designated to populate ContextSnapshot.metar_missing.
SNAPSHOT_METAR_MISSING_COLUMN: str = "metar_missing"

WEATHER_ORIGIN_MISSING_COLUMN: str = "origin_metar_missing"
WEATHER_DEST_MISSING_COLUMN: str = "dest_metar_missing"

WEATHER_ORIGIN_VALUE_COLUMNS: tuple[str, ...] = (
    "origin_visibility_sm",
    "origin_ceiling_ft",
    "origin_has_fog_mist",
    "origin_has_thunderstorm",
    "origin_has_precip",
    "origin_wind_speed_kt",
    "origin_temp_c",
    "origin_dewpoint_spread_c",
)

WEATHER_DEST_VALUE_COLUMNS: tuple[str, ...] = (
    "dest_visibility_sm",
    "dest_ceiling_ft",
    "dest_has_fog_mist",
    "dest_has_thunderstorm",
    "dest_has_precip",
    "dest_wind_speed_kt",
    "dest_temp_c",
    "dest_dewpoint_spread_c",
)

WEATHER_ORIGIN_INDICATOR_COLUMNS: tuple[str, ...] = (
    "origin_has_fog_mist",
    "origin_has_thunderstorm",
    "origin_has_precip",
)

WEATHER_DEST_INDICATOR_COLUMNS: tuple[str, ...] = (
    "dest_has_fog_mist",
    "dest_has_thunderstorm",
    "dest_has_precip",
)

WEATHER_NON_NEGATIVE_FLOAT_COLUMNS: tuple[str, ...] = (
    "origin_visibility_sm",
    "origin_ceiling_ft",
    "origin_wind_speed_kt",
    "dest_visibility_sm",
    "dest_ceiling_ft",
    "dest_wind_speed_kt",
)

WEATHER_METAR_OUTPUT_COLUMNS: tuple[str, ...] = (
    WEATHER_ORIGIN_MISSING_COLUMN,
    *WEATHER_ORIGIN_VALUE_COLUMNS,
    WEATHER_DEST_MISSING_COLUMN,
    *WEATHER_DEST_VALUE_COLUMNS,
    SNAPSHOT_METAR_MISSING_COLUMN,
)

# Internal audit/snapshot timestamp helper columns (never allowed as model features).
WEATHER_OBSERVATION_TIMESTAMP_COLUMNS: tuple[str, str] = (
    "_origin_metar_valid_utc",
    "_dest_metar_valid_utc",
)

_FAST_PATH_MAX_ROWS: int = 64

_BASE_OUTPUT_SCHEMA: dict[str, pl.DataType] = {
    "flight_key": pl.String(),
    "origin_metar_missing": pl.Int8(),
    "origin_visibility_sm": pl.Float64(),
    "origin_ceiling_ft": pl.Float64(),
    "origin_has_fog_mist": pl.Int8(),
    "origin_has_thunderstorm": pl.Int8(),
    "origin_has_precip": pl.Int8(),
    "origin_wind_speed_kt": pl.Float64(),
    "origin_temp_c": pl.Float64(),
    "origin_dewpoint_spread_c": pl.Float64(),
    "dest_metar_missing": pl.Int8(),
    "dest_visibility_sm": pl.Float64(),
    "dest_ceiling_ft": pl.Float64(),
    "dest_has_fog_mist": pl.Int8(),
    "dest_has_thunderstorm": pl.Int8(),
    "dest_has_precip": pl.Int8(),
    "dest_wind_speed_kt": pl.Float64(),
    "dest_temp_c": pl.Float64(),
    "dest_dewpoint_spread_c": pl.Float64(),
    "metar_missing": pl.Int8(),
}

_OBS_TS_SCHEMA: dict[str, pl.DataType] = {
    "_origin_metar_valid_utc": pl.Datetime("us", "UTC"),
    "_dest_metar_valid_utc": pl.Datetime("us", "UTC"),
}

_INDEX_METAR_SCHEMA: dict[str, pl.DataType] = {
    "aerodrome_icao": pl.String(),
    "valid_utc": pl.Datetime("us", "UTC"),
    "visibility_sm": pl.Float64(),
    "ceiling_ft": pl.Float64(),
    "has_fog_mist_i8": pl.Int8(),
    "has_thunderstorm_i8": pl.Int8(),
    "has_precip_i8": pl.Int8(),
    "wind_speed_kt": pl.Float64(),
    "temp_c": pl.Float64(),
    "dewpoint_spread_c": pl.Float64(),
}


def _timedelta_to_us(delta: timedelta) -> int:
    return delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds


def _require_utc_column(df: pl.DataFrame, col_name: str, *, table_label: str) -> None:
    if col_name not in df.columns:
        raise InvalidTimestampError(
            f"{table_label} is missing required UTC timestamp column {col_name!r}."
        )
    dtype = df.schema[col_name]
    if not isinstance(dtype, pl.Datetime) or dtype.time_zone != "UTC":
        raise InvalidTimestampError(
            f"{table_label}[{col_name!r}] must have dtype Datetime(_, 'UTC'); got {dtype!r}."
        )
    null_count = df[col_name].null_count()
    if null_count > 0:
        raise InvalidTimestampError(
            f"{table_label}[{col_name!r}] contains {null_count} null timestamp(s)."
        )


def _build_canonical_code_map(aerodromes_df: pl.DataFrame | None) -> dict[str, str]:
    if aerodromes_df is None:
        return {}
    lookup = build_aerodrome_code_lookup(aerodromes_df)
    return {code: match.canonical_icao for code, match in lookup.items()}


def _canonicalize_icao_expr(col_name: str, code_to_canonical: Mapping[str, str]) -> pl.Expr:
    norm = pl.col(col_name).cast(pl.String).str.strip_chars().str.to_uppercase()
    if code_to_canonical:
        return norm.replace_strict(
            dict(code_to_canonical),
            default=norm,
            return_dtype=pl.String,
        )
    return norm


def _compute_group_slices(sorted_df: pl.DataFrame, group_col: str) -> dict[str, tuple[int, int]]:
    if sorted_df.height == 0:
        return {}
    grouped = (
        sorted_df.select(pl.col(group_col))
        .with_row_index("_idx")
        .group_by(group_col, maintain_order=True)
        .agg(
            pl.col("_idx").first().alias("_offset"),
            pl.len().alias("_length"),
        )
    )
    return {
        str(row[group_col]): (int(row["_offset"]), int(row["_length"]))
        for row in grouped.iter_rows(named=True)
    }


def _search_sorted_int(series: pl.Series, value: int, *, side: Literal["left", "right"]) -> int:
    pos = series.search_sorted(value, side=side)
    if not isinstance(pos, int):
        raise TypeError(f"Expected int index from Series.search_sorted; got {type(pos).__name__}.")
    return pos


@dataclass(frozen=True)
class WeatherMetarIndex:
    """Immutable pre-indexed METAR table for fast O(log N) and batch T-2 h joins."""

    code_to_canonical: Mapping[str, str]
    metar_table: pl.DataFrame
    valid_utc_us: pl.Series
    station_slices: Mapping[str, tuple[int, int]]
    observation_count: int


def build_weather_metar_index(
    metar_df: pl.DataFrame,
    *,
    aerodromes_df: pl.DataFrame | None = None,
) -> WeatherMetarIndex:
    """Validate, enrich, and index cleaned Brazilian METAR observations.

    Pre-derives non-null ``Int8`` present-weather indicators (``has_fog_mist``,
    ``has_thunderstorm``, ``has_precip``) and unclipped ``dewpoint_spread_c``
    prior to joining so matched clear-sky observations (``wxcodes is null``)
    yield ``0`` while unmatched endpoints (``*_metar_missing == 1``) yield
    ``null`` automatically.

    Args:
        metar_df: Cleaned METAR table (``metar_br.parquet`` schema from M1-02).
        aerodromes_df: Optional canonical Brazilian aerodromes table used to
            resolve station codes to ``canonical_icao``.

    Returns:
        Immutable :class:`WeatherMetarIndex` ready for batch and 1-row serving.
    """
    required_cols = (
        "aerodrome_icao",
        "valid_utc",
        "visibility_sm",
        "ceiling_ft",
        "has_fog_mist",
        "wxcodes",
        "wind_speed_kt",
        "temp_c",
        "dewpoint_c",
    )
    missing_cols = [c for c in required_cols if c not in metar_df.columns]
    if missing_cols:
        raise ValueError(f"metar_df is missing required column(s): {', '.join(missing_cols)}")

    _require_utc_column(metar_df, "valid_utc", table_label="metar_df")
    if metar_df["aerodrome_icao"].null_count() > 0:
        raise ValueError(
            f"metar_df['aerodrome_icao'] contains {metar_df['aerodrome_icao'].null_count()} "
            "null value(s)."
        )

    code_map = _build_canonical_code_map(aerodromes_df)

    if metar_df.height == 0:
        empty_table = pl.DataFrame(schema=_INDEX_METAR_SCHEMA)
        return WeatherMetarIndex(
            code_to_canonical=MappingProxyType(code_map),
            metar_table=empty_table,
            valid_utc_us=empty_table["valid_utc"].to_physical(),
            station_slices=MappingProxyType({}),
            observation_count=0,
        )

    wxcodes_clean = pl.col("wxcodes").cast(pl.String).str.strip_chars().str.to_uppercase()

    prepared = metar_df.select(
        _canonicalize_icao_expr("aerodrome_icao", code_map).alias("aerodrome_icao"),
        pl.col("valid_utc").cast(pl.Datetime("us", "UTC")).alias("valid_utc"),
        pl.col("visibility_sm").cast(pl.Float64).alias("visibility_sm"),
        pl.col("ceiling_ft").cast(pl.Float64).alias("ceiling_ft"),
        pl.col("has_fog_mist")
        .cast(pl.Boolean)
        .fill_null(False)
        .cast(pl.Int8)
        .alias("has_fog_mist_i8"),
        wxcodes_clean.str.contains(THUNDERSTORM_WX_REGEX)
        .fill_null(False)
        .cast(pl.Int8)
        .alias("has_thunderstorm_i8"),
        wxcodes_clean.str.contains(PRECIP_WX_REGEX)
        .fill_null(False)
        .cast(pl.Int8)
        .alias("has_precip_i8"),
        pl.col("wind_speed_kt").cast(pl.Float64).alias("wind_speed_kt"),
        pl.col("temp_c").cast(pl.Float64).alias("temp_c"),
        (pl.col("temp_c").cast(pl.Float64) - pl.col("dewpoint_c").cast(pl.Float64)).alias(
            "dewpoint_spread_c"
        ),
    )

    if (prepared["aerodrome_icao"] == "").any():
        raise ValueError("metar_df['aerodrome_icao'] contains empty string(s).")

    # Reject non-finite source floats before indexing.
    for float_col in (
        "visibility_sm",
        "ceiling_ft",
        "wind_speed_kt",
        "temp_c",
        "dewpoint_spread_c",
    ):
        nan_count = int(prepared[float_col].is_nan().fill_null(False).sum())
        inf_count = int(prepared[float_col].is_infinite().fill_null(False).sum())
        if nan_count > 0 or inf_count > 0:
            raise InvalidSnapshotError(
                f"Source METAR column {float_col!r} contains non-finite value(s): "
                f"nan_count={nan_count}, inf_count={inf_count}."
            )

    # Reject duplicate (aerodrome_icao, valid_utc) keys so backward join_asof is deterministic.
    unique_pairs = prepared.select(["aerodrome_icao", "valid_utc"]).n_unique()
    if unique_pairs != prepared.height:
        dup_count = prepared.height - unique_pairs
        raise ValueError(
            f"metar_df contains {dup_count} duplicate (aerodrome_icao, valid_utc) row(s); "
            "deduplicate METAR observations before building WeatherMetarIndex."
        )

    sorted_table = prepared.sort(["aerodrome_icao", "valid_utc"]).rechunk()
    slices = _compute_group_slices(sorted_table, "aerodrome_icao")
    valid_us = sorted_table["valid_utc"].to_physical()

    return WeatherMetarIndex(
        code_to_canonical=MappingProxyType(code_map),
        metar_table=sorted_table,
        valid_utc_us=valid_us,
        station_slices=MappingProxyType(slices),
        observation_count=sorted_table.height,
    )


def _assert_causal_metar_timestamps(
    cutoff_utc: pl.Series,
    matched_valid_utc: pl.Series,
    *,
    tolerance: timedelta,
    source_label: str,
) -> None:
    """Defensively assert ``cutoff_utc - tolerance <= valid_utc <= cutoff_utc``."""
    if matched_valid_utc.null_count() == matched_valid_utc.len():
        return

    if cutoff_utc.len() == 1:
        obs_dt = matched_valid_utc[0]
        cut_dt = cutoff_utc[0]
        if isinstance(obs_dt, datetime) and isinstance(cut_dt, datetime):
            if obs_dt > cut_dt:
                raise CausalCutoffViolationError(
                    cutoff_utc=cut_dt.astimezone(UTC),
                    observed_at_utc=obs_dt.astimezone(UTC),
                    source=source_label,
                )
            if (cut_dt - obs_dt) > tolerance:
                raise InvalidSnapshotError(
                    f"{source_label} matched 1 observation(s) older than tolerance {tolerance!r}."
                )
        return

    check_df = pl.DataFrame(
        {
            "_cutoff": cutoff_utc,
            "_valid": matched_valid_utc,
        }
    ).filter(pl.col("_valid").is_not_null())

    future_rows = check_df.filter(pl.col("_valid") > pl.col("_cutoff"))
    if future_rows.height > 0:
        row = future_rows.row(0, named=True)
        obs_val: datetime = row["_valid"]
        cut_val: datetime = row["_cutoff"]
        raise CausalCutoffViolationError(
            cutoff_utc=cut_val.astimezone(UTC),
            observed_at_utc=obs_val.astimezone(UTC),
            source=source_label,
        )

    tol_us = _timedelta_to_us(tolerance)
    stale_rows = check_df.filter(
        (pl.col("_cutoff").to_physical() - pl.col("_valid").to_physical()) > tol_us
    )
    if stale_rows.height > 0:
        raise InvalidSnapshotError(
            f"{source_label} matched {stale_rows.height} observation(s) older than tolerance "
            f"{tolerance!r}."
        )


def _query_weather_fast(
    flight_keys: list[str],
    origins: list[str],
    dests: list[str],
    cutoffs_us: list[int],
    index: WeatherMetarIndex,
    *,
    tolerance_us: int,
) -> pl.DataFrame:
    """O(M log N_station) exact backward lookup via zero-copy station slices."""
    station_slices = index.station_slices
    valid_us_series = index.valid_utc_us
    tbl = index.metar_table

    col_valid = tbl["valid_utc"]
    col_vis = tbl["visibility_sm"]
    col_ceil = tbl["ceiling_ft"]
    col_fog = tbl["has_fog_mist_i8"]
    col_ts = tbl["has_thunderstorm_i8"]
    col_pr = tbl["has_precip_i8"]
    col_wind = tbl["wind_speed_kt"]
    col_temp = tbl["temp_c"]
    col_spread = tbl["dewpoint_spread_c"]

    def _lookup_row(icao: str, cutoff_us: int) -> int | None:
        bounds = station_slices.get(icao)
        if bounds is None:
            return None
        offset, length = bounds
        sub = valid_us_series.slice(offset, length)
        pos = _search_sorted_int(sub, cutoff_us, side="right") - 1
        if pos < 0:
            return None
        obs_us = sub[pos]
        if not isinstance(obs_us, int):
            raise TypeError(f"Expected int timestamp; got {type(obs_us).__name__}.")
        if cutoff_us - obs_us > tolerance_us:
            return None
        return offset + pos

    n = len(flight_keys)
    o_miss: list[int] = []
    o_vis: list[float | None] = []
    o_ceil: list[float | None] = []
    o_fog: list[int | None] = []
    o_ts: list[int | None] = []
    o_pr: list[int | None] = []
    o_wind: list[float | None] = []
    o_temp: list[float | None] = []
    o_spread: list[float | None] = []
    o_valid: list[datetime | None] = []

    d_miss: list[int] = []
    d_vis: list[float | None] = []
    d_ceil: list[float | None] = []
    d_fog: list[int | None] = []
    d_ts: list[int | None] = []
    d_pr: list[int | None] = []
    d_wind: list[float | None] = []
    d_temp: list[float | None] = []
    d_spread: list[float | None] = []
    d_valid: list[datetime | None] = []

    combined_miss: list[int] = []

    for i in range(n):
        c_us = int(cutoffs_us[i])
        oi = _lookup_row(str(origins[i]), c_us)
        di = _lookup_row(str(dests[i]), c_us)

        if oi is None:
            om = 1
            o_vis.append(None)
            o_ceil.append(None)
            o_fog.append(None)
            o_ts.append(None)
            o_pr.append(None)
            o_wind.append(None)
            o_temp.append(None)
            o_spread.append(None)
            o_valid.append(None)
        else:
            om = 0
            o_vis.append(col_vis[oi])
            o_ceil.append(col_ceil[oi])
            o_fog.append(col_fog[oi])
            o_ts.append(col_ts[oi])
            o_pr.append(col_pr[oi])
            o_wind.append(col_wind[oi])
            o_temp.append(col_temp[oi])
            o_spread.append(col_spread[oi])
            o_valid.append(col_valid[oi])

        if di is None:
            dm = 1
            d_vis.append(None)
            d_ceil.append(None)
            d_fog.append(None)
            d_ts.append(None)
            d_pr.append(None)
            d_wind.append(None)
            d_temp.append(None)
            d_spread.append(None)
            d_valid.append(None)
        else:
            dm = 0
            d_vis.append(col_vis[di])
            d_ceil.append(col_ceil[di])
            d_fog.append(col_fog[di])
            d_ts.append(col_ts[di])
            d_pr.append(col_pr[di])
            d_wind.append(col_wind[di])
            d_temp.append(col_temp[di])
            d_spread.append(col_spread[di])
            d_valid.append(col_valid[di])

        o_miss.append(om)
        d_miss.append(dm)
        combined_miss.append(1 if (om == 1 or dm == 1) else 0)

    full_schema: dict[str, pl.DataType] = {**_BASE_OUTPUT_SCHEMA, **_OBS_TS_SCHEMA}
    return pl.DataFrame(
        {
            "flight_key": flight_keys,
            "origin_metar_missing": o_miss,
            "origin_visibility_sm": o_vis,
            "origin_ceiling_ft": o_ceil,
            "origin_has_fog_mist": o_fog,
            "origin_has_thunderstorm": o_ts,
            "origin_has_precip": o_pr,
            "origin_wind_speed_kt": o_wind,
            "origin_temp_c": o_temp,
            "origin_dewpoint_spread_c": o_spread,
            "dest_metar_missing": d_miss,
            "dest_visibility_sm": d_vis,
            "dest_ceiling_ft": d_ceil,
            "dest_has_fog_mist": d_fog,
            "dest_has_thunderstorm": d_ts,
            "dest_has_precip": d_pr,
            "dest_wind_speed_kt": d_wind,
            "dest_temp_c": d_temp,
            "dest_dewpoint_spread_c": d_spread,
            "metar_missing": combined_miss,
            "_origin_metar_valid_utc": o_valid,
            "_dest_metar_valid_utc": d_valid,
        },
        schema=full_schema,
    )


def _query_weather_batch(
    q: pl.DataFrame,
    index: WeatherMetarIndex,
    *,
    tolerance: timedelta,
) -> pl.DataFrame:
    """Vectorized Polars backward ``join_asof`` path for large offline batches."""
    if index.observation_count == 0:
        return q.select(
            pl.col("flight_key"),
            pl.lit(1, dtype=pl.Int8).alias("origin_metar_missing"),
            pl.lit(None, dtype=pl.Float64).alias("origin_visibility_sm"),
            pl.lit(None, dtype=pl.Float64).alias("origin_ceiling_ft"),
            pl.lit(None, dtype=pl.Int8).alias("origin_has_fog_mist"),
            pl.lit(None, dtype=pl.Int8).alias("origin_has_thunderstorm"),
            pl.lit(None, dtype=pl.Int8).alias("origin_has_precip"),
            pl.lit(None, dtype=pl.Float64).alias("origin_wind_speed_kt"),
            pl.lit(None, dtype=pl.Float64).alias("origin_temp_c"),
            pl.lit(None, dtype=pl.Float64).alias("origin_dewpoint_spread_c"),
            pl.lit(1, dtype=pl.Int8).alias("dest_metar_missing"),
            pl.lit(None, dtype=pl.Float64).alias("dest_visibility_sm"),
            pl.lit(None, dtype=pl.Float64).alias("dest_ceiling_ft"),
            pl.lit(None, dtype=pl.Int8).alias("dest_has_fog_mist"),
            pl.lit(None, dtype=pl.Int8).alias("dest_has_thunderstorm"),
            pl.lit(None, dtype=pl.Int8).alias("dest_has_precip"),
            pl.lit(None, dtype=pl.Float64).alias("dest_wind_speed_kt"),
            pl.lit(None, dtype=pl.Float64).alias("dest_temp_c"),
            pl.lit(None, dtype=pl.Float64).alias("dest_dewpoint_spread_c"),
            pl.lit(1, dtype=pl.Int8).alias("metar_missing"),
            pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias("_origin_metar_valid_utc"),
            pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias("_dest_metar_valid_utc"),
        )

    metar_tbl = index.metar_table

    orig_joined = (
        q.select(["_row_idx", "_norm_origin", "_cutoff_utc"])
        .sort(["_norm_origin", "_cutoff_utc"])
        .join_asof(
            metar_tbl,
            left_on="_cutoff_utc",
            right_on="valid_utc",
            by_left="_norm_origin",
            by_right="aerodrome_icao",
            strategy="backward",
            tolerance=tolerance,
            allow_exact_matches=True,
            check_sortedness=False,
        )
        .select(
            pl.col("_row_idx"),
            pl.col("valid_utc").is_null().cast(pl.Int8).alias("origin_metar_missing"),
            pl.col("visibility_sm").alias("origin_visibility_sm"),
            pl.col("ceiling_ft").alias("origin_ceiling_ft"),
            pl.col("has_fog_mist_i8").alias("origin_has_fog_mist"),
            pl.col("has_thunderstorm_i8").alias("origin_has_thunderstorm"),
            pl.col("has_precip_i8").alias("origin_has_precip"),
            pl.col("wind_speed_kt").alias("origin_wind_speed_kt"),
            pl.col("temp_c").alias("origin_temp_c"),
            pl.col("dewpoint_spread_c").alias("origin_dewpoint_spread_c"),
            pl.col("valid_utc").alias("_origin_metar_valid_utc"),
        )
    )

    dest_joined = (
        q.select(["_row_idx", "_norm_dest", "_cutoff_utc"])
        .sort(["_norm_dest", "_cutoff_utc"])
        .join_asof(
            metar_tbl,
            left_on="_cutoff_utc",
            right_on="valid_utc",
            by_left="_norm_dest",
            by_right="aerodrome_icao",
            strategy="backward",
            tolerance=tolerance,
            allow_exact_matches=True,
            check_sortedness=False,
        )
        .select(
            pl.col("_row_idx"),
            pl.col("valid_utc").is_null().cast(pl.Int8).alias("dest_metar_missing"),
            pl.col("visibility_sm").alias("dest_visibility_sm"),
            pl.col("ceiling_ft").alias("dest_ceiling_ft"),
            pl.col("has_fog_mist_i8").alias("dest_has_fog_mist"),
            pl.col("has_thunderstorm_i8").alias("dest_has_thunderstorm"),
            pl.col("has_precip_i8").alias("dest_has_precip"),
            pl.col("wind_speed_kt").alias("dest_wind_speed_kt"),
            pl.col("temp_c").alias("dest_temp_c"),
            pl.col("dewpoint_spread_c").alias("dest_dewpoint_spread_c"),
            pl.col("valid_utc").alias("_dest_metar_valid_utc"),
        )
    )

    return (
        q.select(["_row_idx", "flight_key"])
        .join(orig_joined, on="_row_idx", how="left")
        .join(dest_joined, on="_row_idx", how="left")
        .with_columns(
            ((pl.col("origin_metar_missing") == 1) | (pl.col("dest_metar_missing") == 1))
            .cast(pl.Int8)
            .alias("metar_missing")
        )
        .sort("_row_idx")
        .select(
            [
                "flight_key",
                *WEATHER_METAR_OUTPUT_COLUMNS,
                *WEATHER_OBSERVATION_TIMESTAMP_COLUMNS,
            ]
        )
    )


def validate_weather_metar_features(
    df: pl.DataFrame,
    *,
    expect_flight_key: bool = True,
) -> None:
    """Assert schema parity, zero leaks, finiteness, and ``metar_missing`` consistency.

    Enforces finiteness-only validation (no ``NaN``/``±inf``) on
    ``*_dewpoint_spread_c`` so minor negative sensor/rounding noise in unseen
    real-world ASOS data is accepted rather than rejected. Explicitly rejects
    internal observation timestamp helper columns if passed as model features.
    """
    forbidden_found = tuple(
        sorted(col for col in df.columns if col.lower() in FORBIDDEN_POST_CUTOFF_FEATURE_NAMES)
    )
    if forbidden_found:
        raise PostCutoffFeatureError(forbidden_found)

    helper_found = tuple(col for col in WEATHER_OBSERVATION_TIMESTAMP_COLUMNS if col in df.columns)
    if helper_found:
        raise InvalidSnapshotError(
            "Weather observation timestamp helper column(s) cannot be passed as model features: "
            f"{', '.join(helper_found)}."
        )

    expected_cols = (
        ("flight_key", *WEATHER_METAR_OUTPUT_COLUMNS)
        if expect_flight_key
        else WEATHER_METAR_OUTPUT_COLUMNS
    )
    if tuple(df.columns) != expected_cols:
        raise InvalidSnapshotError(
            f"METAR weather feature schema mismatch: expected {expected_cols}, "
            f"got {tuple(df.columns)}."
        )

    if df.height == 0:
        return

    if df.height == 1:
        row = df.row(0, named=True)
        for col_name, dtype in df.schema.items():
            if dtype in (pl.Float32, pl.Float64):
                val = row[col_name]
                if val is not None and (val != val or val in (float("inf"), float("-inf"))):
                    raise InvalidSnapshotError(
                        f"Weather float feature {col_name!r} contains non-finite value(s): "
                        f"value={val!r}."
                    )
        for col_name in WEATHER_NON_NEGATIVE_FLOAT_COLUMNS:
            val = row[col_name]
            if val is not None and val < 0.0:
                raise InvalidSnapshotError(
                    f"Weather feature {col_name!r} contains 1 negative value(s)."
                )
        for flag_col in (
            WEATHER_ORIGIN_MISSING_COLUMN,
            WEATHER_DEST_MISSING_COLUMN,
            SNAPSHOT_METAR_MISSING_COLUMN,
        ):
            fval = row[flag_col]
            if fval not in (0, 1):
                raise InvalidSnapshotError(
                    f"METAR missingness flag {flag_col!r} must be non-null in {{0, 1}}; "
                    f"got {fval!r}."
                )
        expected_comp = (
            1
            if (row[WEATHER_ORIGIN_MISSING_COLUMN] == 1 or row[WEATHER_DEST_MISSING_COLUMN] == 1)
            else 0
        )
        if row[SNAPSHOT_METAR_MISSING_COLUMN] != expected_comp:
            raise InvalidSnapshotError(
                f"Composite '{SNAPSHOT_METAR_MISSING_COLUMN}' disagrees with "
                f"'{WEATHER_ORIGIN_MISSING_COLUMN} | {WEATHER_DEST_MISSING_COLUMN}' on 1 row(s)."
            )
        for miss_col, val_cols, ind_cols in (
            (
                WEATHER_ORIGIN_MISSING_COLUMN,
                WEATHER_ORIGIN_VALUE_COLUMNS,
                WEATHER_ORIGIN_INDICATOR_COLUMNS,
            ),
            (
                WEATHER_DEST_MISSING_COLUMN,
                WEATHER_DEST_VALUE_COLUMNS,
                WEATHER_DEST_INDICATOR_COLUMNS,
            ),
        ):
            if row[miss_col] == 1:
                for vc in val_cols:
                    if row[vc] is not None:
                        raise InvalidSnapshotError(
                            f"Weather feature {vc!r} has 1 non-null value(s) while "
                            f"{miss_col!r} == 1 (missing METAR must not be zero-imputed)."
                        )
            else:
                for ic in ind_cols:
                    if row[ic] not in (0, 1):
                        raise InvalidSnapshotError(
                            f"Matched weather indicator {ic!r} must be non-null in {{0, 1}} "
                            f"when {miss_col!r} == 0; got {row[ic]!r}."
                        )
        return

    for col_name, dtype in df.schema.items():
        if dtype in (pl.Float32, pl.Float64):
            nan_count = int(df[col_name].is_nan().fill_null(False).sum())
            inf_count = int(df[col_name].is_infinite().fill_null(False).sum())
            if nan_count > 0 or inf_count > 0:
                raise InvalidSnapshotError(
                    f"Weather float feature {col_name!r} contains non-finite value(s): "
                    f"nan_count={nan_count}, inf_count={inf_count}."
                )

    for col_name in WEATHER_NON_NEGATIVE_FLOAT_COLUMNS:
        negatives = df.filter(pl.col(col_name).is_not_null() & (pl.col(col_name) < 0.0)).height
        if negatives > 0:
            raise InvalidSnapshotError(
                f"Weather feature {col_name!r} contains {negatives} negative value(s)."
            )

    for flag_col in (
        WEATHER_ORIGIN_MISSING_COLUMN,
        WEATHER_DEST_MISSING_COLUMN,
        SNAPSHOT_METAR_MISSING_COLUMN,
    ):
        nulls = df[flag_col].null_count()
        invalid = df.filter(~pl.col(flag_col).is_in([0, 1])).height
        if nulls > 0 or invalid > 0:
            raise InvalidSnapshotError(
                f"METAR missingness flag {flag_col!r} must be non-null in {{0, 1}}; "
                f"got nulls={nulls}, invalid={invalid}."
            )

    composite_mismatch = df.filter(
        pl.col(SNAPSHOT_METAR_MISSING_COLUMN)
        != (
            (pl.col(WEATHER_ORIGIN_MISSING_COLUMN) == 1)
            | (pl.col(WEATHER_DEST_MISSING_COLUMN) == 1)
        ).cast(pl.Int8)
    ).height
    if composite_mismatch > 0:
        raise InvalidSnapshotError(
            f"Composite '{SNAPSHOT_METAR_MISSING_COLUMN}' disagrees with "
            f"'{WEATHER_ORIGIN_MISSING_COLUMN} | {WEATHER_DEST_MISSING_COLUMN}' on "
            f"{composite_mismatch} row(s)."
        )

    for miss_col, val_cols, ind_cols in (
        (
            WEATHER_ORIGIN_MISSING_COLUMN,
            WEATHER_ORIGIN_VALUE_COLUMNS,
            WEATHER_ORIGIN_INDICATOR_COLUMNS,
        ),
        (
            WEATHER_DEST_MISSING_COLUMN,
            WEATHER_DEST_VALUE_COLUMNS,
            WEATHER_DEST_INDICATOR_COLUMNS,
        ),
    ):
        missing_rows = df.filter(pl.col(miss_col) == 1)
        if missing_rows.height > 0:
            for vc in val_cols:
                non_null = missing_rows.height - missing_rows[vc].null_count()
                if non_null > 0:
                    raise InvalidSnapshotError(
                        f"Weather feature {vc!r} has {non_null} non-null value(s) while "
                        f"{miss_col!r} == 1 (missing METAR must not be zero-imputed)."
                    )

        present_rows = df.filter(pl.col(miss_col) == 0)
        if present_rows.height > 0:
            for ic in ind_cols:
                nulls = present_rows[ic].null_count()
                invalid = present_rows.filter(~pl.col(ic).is_in([0, 1])).height
                if nulls > 0 or invalid > 0:
                    raise InvalidSnapshotError(
                        f"Matched weather indicator {ic!r} must be non-null in {{0, 1}} "
                        f"when {miss_col!r} == 0; got nulls={nulls}, invalid={invalid}."
                    )


def query_weather_metar_features(
    targets: pl.DataFrame,
    index: WeatherMetarIndex,
    *,
    tolerance: timedelta = METAR_ASOF_TOLERANCE,
    aerodromes_df: pl.DataFrame | None = None,
    include_observation_timestamps: bool = False,
    _execution_path: Literal["auto", "fast", "batch"] = "auto",
) -> pl.DataFrame:
    """Query causal T-2 h origin and destination METAR features against ``index``.

    Args:
        targets: Scheduled/target flight table carrying ``flight_key``,
            ``origin_icao``, ``dest_icao``, and ``dep_sched_utc`` (UTC).
        index: Prebuilt :class:`WeatherMetarIndex`.
        tolerance: Backward as-of tolerance (default ``timedelta(hours=2)``).
            Matches closed interval ``[cutoff_utc - tolerance, cutoff_utc]``.
        aerodromes_df: Optional override aerodromes table for canonical ICAO
            resolution (defaults to ``index.code_to_canonical``).
        include_observation_timestamps: When ``True``, appends internal audit
            columns :data:`WEATHER_OBSERVATION_TIMESTAMP_COLUMNS`
            (``_origin_metar_valid_utc``, ``_dest_metar_valid_utc``) for
            constructing :class:`flight_ml.domain.ContextSnapshot` observations.
            These helper columns are rejected by
            :func:`validate_weather_metar_features`.

    Returns:
        DataFrame preserving exact caller row order.
    """
    validated_tolerance = validate_metar_tolerance(tolerance, field_name="tolerance")

    required_cols = ("flight_key", "origin_icao", "dest_icao", "dep_sched_utc")
    missing_cols = [c for c in required_cols if c not in targets.columns]
    if missing_cols:
        raise ValueError(f"targets is missing required column(s): {', '.join(missing_cols)}")

    _require_utc_column(targets, "dep_sched_utc", table_label="targets")

    if targets.height == 0:
        empty_schema = (
            {**_BASE_OUTPUT_SCHEMA, **_OBS_TS_SCHEMA}
            if include_observation_timestamps
            else dict(_BASE_OUTPUT_SCHEMA)
        )
        return pl.DataFrame(schema=empty_schema)

    code_map: Mapping[str, str] = (
        _build_canonical_code_map(aerodromes_df)
        if aerodromes_df is not None
        else index.code_to_canonical
    )
    cutoff_offset_us = _timedelta_to_us(CAUSAL_CUTOFF_HORIZON)
    tolerance_us = _timedelta_to_us(validated_tolerance)

    use_fast = _execution_path == "fast" or (
        _execution_path == "auto" and targets.height <= _FAST_PATH_MAX_ROWS
    )

    if use_fast:
        # Avoid Polars replace_strict dict-hashing overhead on 1..64 row serving calls.
        flight_keys = [str(v) for v in targets["flight_key"].cast(pl.String).to_list()]
        origins = [
            code_map.get(norm, norm)
            for norm in (str(v).strip().upper() for v in targets["origin_icao"].to_list())
        ]
        dests = [
            code_map.get(norm, norm)
            for norm in (str(v).strip().upper() for v in targets["dest_icao"].to_list())
        ]
        cutoff_series = targets["dep_sched_utc"].cast(pl.Datetime("us", "UTC")) - timedelta(
            microseconds=cutoff_offset_us
        )
        cutoffs_us = [int(v) for v in cutoff_series.to_physical().to_list()]
        full_result = _query_weather_fast(
            flight_keys,
            origins,
            dests,
            cutoffs_us,
            index,
            tolerance_us=tolerance_us,
        )
    else:
        q = (
            targets.select(list(required_cols))
            .with_row_index("_row_idx")
            .with_columns(
                pl.col("flight_key").cast(pl.String).alias("flight_key"),
                _canonicalize_icao_expr("origin_icao", code_map).alias("_norm_origin"),
                _canonicalize_icao_expr("dest_icao", code_map).alias("_norm_dest"),
                (
                    pl.col("dep_sched_utc").cast(pl.Datetime("us", "UTC"))
                    - pl.duration(microseconds=cutoff_offset_us)
                ).alias("_cutoff_utc"),
            )
        )
        cutoff_series = q["_cutoff_utc"]
        full_result = _query_weather_batch(q, index, tolerance=validated_tolerance)

    # Defensive post-join causal timestamp assertion on both endpoints.
    _assert_causal_metar_timestamps(
        cutoff_series,
        full_result["_origin_metar_valid_utc"],
        tolerance=validated_tolerance,
        source_label="origin_metar",
    )
    _assert_causal_metar_timestamps(
        cutoff_series,
        full_result["_dest_metar_valid_utc"],
        tolerance=validated_tolerance,
        source_label="dest_metar",
    )

    feature_only = full_result.select(["flight_key", *WEATHER_METAR_OUTPUT_COLUMNS]).rechunk()
    validate_weather_metar_features(feature_only, expect_flight_key=True)

    if include_observation_timestamps:
        return full_result.select(
            [
                "flight_key",
                *WEATHER_METAR_OUTPUT_COLUMNS,
                *WEATHER_OBSERVATION_TIMESTAMP_COLUMNS,
            ]
        ).rechunk()
    return feature_only


def build_weather_metar_features(
    targets: pl.DataFrame,
    *,
    metar_df: pl.DataFrame,
    aerodromes_df: pl.DataFrame | None = None,
    tolerance: timedelta = METAR_ASOF_TOLERANCE,
    include_observation_timestamps: bool = False,
) -> pl.DataFrame:
    """Convenience wrapper building :class:`WeatherMetarIndex` and querying ``targets``."""
    index = build_weather_metar_index(metar_df, aerodromes_df=aerodromes_df)
    return query_weather_metar_features(
        targets,
        index,
        tolerance=tolerance,
        aerodromes_df=aerodromes_df,
        include_observation_timestamps=include_observation_timestamps,
    )
