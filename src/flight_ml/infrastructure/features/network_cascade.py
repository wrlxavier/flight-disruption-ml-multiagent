"""Causal T-2 h network-cascade feature builder (Step 2).

Computes 20 real-time operational delay-propagation features strictly from
flights whose **actual** departure timestamp (``dep_act_utc <= cutoff_utc``) or
**actual** arrival timestamp (``arr_act_utc <= cutoff_utc``) occurred on or
before ``cutoff_utc = dep_sched_utc - 2 h`` — never using scheduled timestamps
as proxies and never leaking airborne arrival outcomes into departure features.

Architecture (two-stage serving parity):
1. :func:`build_network_cascade_index` — validates unique ``flight_key`` rows
   and UTC actual timestamps, structurally separates the departure stream
   (``dep_act_utc`` + ``dep_delay_min`` only) from the arrival stream
   (``arr_act_utc`` + ``arr_delay_min`` only), collapses 1-minute timestamp
   ties prior to cumulative prefix sums, and builds sorted ``flight_key``
   self-exclusion lookups plus zero-copy per-group ``(offset, length)`` slices
   and physical ``Int64`` epoch-microsecond timestamp arrays.

2. :func:`query_network_cascade_features` — evaluates exact half-open
   ``(cutoff_utc - W, cutoff_utc]`` rolling counts, raw signed mean delays, and
   raw delay rates across five aviation propagation channels:
   - Channel A: Origin actual departures (``2 h``, ``4 h``)
   - Channel B: Origin inbound actual arrivals (``2 h``, ``4 h``)
   - Channel C: Same-airline inbound actual arrivals at origin (``3 h``)
   - Channel D: Destination actual arrivals & departures (``2 h``)
   - Channel E: Airline-wide & national system-wide cascade (``2 h``, ``3 h``)

   Applies exact ``flight_key`` self-exclusion across both departure and
   arrival streams (essential because sanitized ``dep_delay_min == -120`` puts
   a flight's own ``dep_act_utc == cutoff_utc``), emits Polars ``null`` for
   means/rates whenever the post-exclusion count is ``0``, and uses a true
   $O(\\log N)$ ``Series.search_sorted`` fast path for 1-row / small-batch
   serving (``<= 64`` rows) verified to ``<= 1e-12`` parity against the
   vectorized batch ``join_asof`` path.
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
    DELAY_15_THRESHOLD_MIN,
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    SEVERE_DELAY_60_THRESHOLD_MIN,
    CausalCutoffViolationError,
    InvalidSnapshotError,
    InvalidTimestampError,
    PostCutoffFeatureError,
    validate_causal_window,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import build_aerodrome_code_lookup

NETWORK_WINDOW_2H: timedelta = validate_causal_window(timedelta(hours=2), field_name="window_2h")
NETWORK_WINDOW_3H: timedelta = validate_causal_window(timedelta(hours=3), field_name="window_3h")
NETWORK_WINDOW_4H: timedelta = validate_causal_window(timedelta(hours=4), field_name="window_4h")
MAX_NETWORK_LOOKBACK_WINDOW: timedelta = NETWORK_WINDOW_4H

NETWORK_CASCADE_COUNT_COLUMNS: tuple[str, ...] = (
    "orig_dep_count_2h",
    "orig_arr_count_2h",
    "airline_orig_arr_count_3h",
    "dest_arr_count_2h",
)

NETWORK_CASCADE_RATE_COLUMNS: tuple[str, ...] = (
    "orig_dep_del15_rate_2h",
    "orig_dep_sev60_rate_2h",
    "orig_arr_sev60_rate_2h",
    "airline_orig_arr_sev60_rate_3h",
    "dest_arr_sev60_rate_2h",
    "airline_arr_sev60_rate_3h",
    "system_arr_sev60_rate_2h",
)

NETWORK_CASCADE_OUTPUT_COLUMNS: tuple[str, ...] = (
    # Channel A: Origin actual departures (dep_act_utc)
    "orig_dep_count_2h",
    "orig_dep_mean_delay_2h",
    "orig_dep_del15_rate_2h",
    "orig_dep_sev60_rate_2h",
    "orig_dep_mean_delay_4h",
    # Channel B: Origin inbound actual arrivals (arr_act_utc, dest == origin)
    "orig_arr_count_2h",
    "orig_arr_mean_delay_2h",
    "orig_arr_sev60_rate_2h",
    "orig_arr_mean_delay_4h",
    # Channel C: Same-airline inbound actual arrivals at origin (arr_act_utc)
    "airline_orig_arr_count_3h",
    "airline_orig_arr_mean_delay_3h",
    "airline_orig_arr_sev60_rate_3h",
    # Channel D: Destination actual arrivals & departures
    "dest_arr_count_2h",
    "dest_arr_mean_delay_2h",
    "dest_arr_sev60_rate_2h",
    "dest_dep_mean_delay_2h",
    # Channel E: Airline-wide & national system-wide cascade
    "airline_dep_mean_delay_2h",
    "airline_arr_sev60_rate_3h",
    "system_dep_mean_delay_2h",
    "system_arr_sev60_rate_2h",
)

# Internal audit/snapshot timestamp helper columns (never allowed as model features).
NETWORK_OBSERVATION_TIMESTAMP_COLUMNS: tuple[str, str] = (
    "_max_network_dep_act_utc",
    "_max_network_arr_act_utc",
)

_COUNT_DERIVED_PAIRS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "orig_dep_count_2h",
        ("orig_dep_mean_delay_2h", "orig_dep_del15_rate_2h", "orig_dep_sev60_rate_2h"),
    ),
    (
        "orig_arr_count_2h",
        ("orig_arr_mean_delay_2h", "orig_arr_sev60_rate_2h"),
    ),
    (
        "airline_orig_arr_count_3h",
        ("airline_orig_arr_mean_delay_3h", "airline_orig_arr_sev60_rate_3h"),
    ),
    (
        "dest_arr_count_2h",
        ("dest_arr_mean_delay_2h", "dest_arr_sev60_rate_2h"),
    ),
)

_FAST_PATH_MAX_ROWS: int = 64

_BASE_OUTPUT_SCHEMA: dict[str, pl.DataType] = {
    "flight_key": pl.String(),
    "orig_dep_count_2h": pl.Int64(),
    "orig_dep_mean_delay_2h": pl.Float64(),
    "orig_dep_del15_rate_2h": pl.Float64(),
    "orig_dep_sev60_rate_2h": pl.Float64(),
    "orig_dep_mean_delay_4h": pl.Float64(),
    "orig_arr_count_2h": pl.Int64(),
    "orig_arr_mean_delay_2h": pl.Float64(),
    "orig_arr_sev60_rate_2h": pl.Float64(),
    "orig_arr_mean_delay_4h": pl.Float64(),
    "airline_orig_arr_count_3h": pl.Int64(),
    "airline_orig_arr_mean_delay_3h": pl.Float64(),
    "airline_orig_arr_sev60_rate_3h": pl.Float64(),
    "dest_arr_count_2h": pl.Int64(),
    "dest_arr_mean_delay_2h": pl.Float64(),
    "dest_arr_sev60_rate_2h": pl.Float64(),
    "dest_dep_mean_delay_2h": pl.Float64(),
    "airline_dep_mean_delay_2h": pl.Float64(),
    "airline_arr_sev60_rate_3h": pl.Float64(),
    "system_dep_mean_delay_2h": pl.Float64(),
    "system_arr_sev60_rate_2h": pl.Float64(),
}

_OBS_TS_SCHEMA: dict[str, pl.DataType] = {
    "_max_network_dep_act_utc": pl.Datetime("us", "UTC"),
    "_max_network_arr_act_utc": pl.Datetime("us", "UTC"),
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


def _assert_unique_non_null_flight_key(df: pl.DataFrame, *, table_label: str) -> None:
    if "flight_key" not in df.columns:
        raise ValueError(f"{table_label} is missing required column 'flight_key'.")
    nulls = df["flight_key"].null_count()
    if nulls > 0:
        raise ValueError(f"{table_label} contains {nulls} null 'flight_key' value(s).")
    if df.height > 0 and df["flight_key"].n_unique() != df.height:
        dup_count = df.height - df["flight_key"].n_unique()
        raise ValueError(
            f"{table_label} contains {dup_count} duplicate 'flight_key' row(s); "
            "history tables must be deduplicated before building NetworkCascadeIndex."
        )


def _build_canonical_code_map(aerodromes_df: pl.DataFrame | None) -> dict[str, str]:
    if aerodromes_df is None:
        return {}
    lookup = build_aerodrome_code_lookup(aerodromes_df)
    return {code: match.canonical_icao for code, match in lookup.items()}


def _canonicalize_identities(
    df: pl.DataFrame,
    code_to_canonical: Mapping[str, str],
) -> pl.DataFrame:
    orig_norm = pl.col("origin_icao").cast(pl.String).str.strip_chars().str.to_uppercase()
    dest_norm = pl.col("dest_icao").cast(pl.String).str.strip_chars().str.to_uppercase()
    airline_norm = pl.col("airline_icao").cast(pl.String).str.strip_chars().str.to_uppercase()

    if code_to_canonical:
        mapping_dict = dict(code_to_canonical)
        orig_expr = orig_norm.replace_strict(
            mapping_dict,
            default=orig_norm,
            return_dtype=pl.String,
        )
        dest_expr = dest_norm.replace_strict(
            mapping_dict,
            default=dest_norm,
            return_dtype=pl.String,
        )
    else:
        orig_expr = orig_norm
        dest_expr = dest_norm

    return df.with_columns(
        airline_norm.alias("_norm_airline"),
        orig_expr.alias("_norm_origin"),
        dest_expr.alias("_norm_dest"),
    )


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


def _search_sorted_int(
    series: pl.Series,
    value: int | str,
    *,
    side: Literal["left", "right"],
) -> int:
    pos = series.search_sorted(value, side=side)
    if not isinstance(pos, int):
        raise TypeError(f"Expected int index from Series.search_sorted; got {type(pos).__name__}.")
    return pos


@dataclass(frozen=True)
class NetworkCascadeIndex:
    """Immutable tie-collapsed actual-departure and actual-arrival prefix index."""

    code_to_canonical: Mapping[str, str]
    # Departure stream (indexed strictly on dep_act_utc)
    system_dep_prefix: pl.DataFrame
    system_dep_ts_us: pl.Series
    system_dep_prev_us: pl.Series
    airport_dep_prefix: pl.DataFrame
    airport_dep_ts_us: pl.Series
    airport_dep_slices: Mapping[str, tuple[int, int]]
    airline_dep_prefix: pl.DataFrame
    airline_dep_ts_us: pl.Series
    airline_dep_slices: Mapping[str, tuple[int, int]]
    self_dep_lookup: pl.DataFrame
    self_dep_ts_us: pl.Series
    # Arrival stream (indexed strictly on arr_act_utc)
    system_arr_prefix: pl.DataFrame
    system_arr_ts_us: pl.Series
    system_arr_prev_us: pl.Series
    airport_arr_prefix: pl.DataFrame
    airport_arr_ts_us: pl.Series
    airport_arr_slices: Mapping[str, tuple[int, int]]
    airline_arr_prefix: pl.DataFrame
    airline_arr_ts_us: pl.Series
    airline_arr_slices: Mapping[str, tuple[int, int]]
    airline_airport_arr_prefix: pl.DataFrame
    airline_airport_arr_ts_us: pl.Series
    airline_airport_arr_slices: Mapping[str, tuple[int, int]]
    self_arr_lookup: pl.DataFrame
    self_arr_ts_us: pl.Series
    event_count: int


def build_network_cascade_index(
    history_clean: pl.DataFrame,
    *,
    aerodromes_df: pl.DataFrame | None = None,
) -> NetworkCascadeIndex:
    """Precompute tie-collapsed prefix-sum tables strictly on actual timestamps.

    Intentionally never reads ``dep_sched_utc`` or ``arr_sched_utc``:
    - Departure prefix tables index exclusively on ``dep_act_utc`` and retain
      only ``dep_delay_min`` (never arrival timestamps or arrival delays).
    - Arrival prefix tables index exclusively on ``arr_act_utc`` and retain
      only ``arr_delay_min`` (never departure timestamps or departure delays).
    """
    required_cols = (
        "flight_key",
        "airline_icao",
        "origin_icao",
        "dest_icao",
        "dep_act_utc",
        "arr_act_utc",
        "dep_delay_min",
        "arr_delay_min",
    )
    missing = [c for c in required_cols if c not in history_clean.columns]
    if missing:
        raise ValueError(f"history_clean is missing required column(s): {', '.join(missing)}")

    _assert_unique_non_null_flight_key(history_clean, table_label="history_clean")
    _require_utc_column(history_clean, "dep_act_utc", table_label="history_clean")
    _require_utc_column(history_clean, "arr_act_utc", table_label="history_clean")

    for delay_col in ("dep_delay_min", "arr_delay_min"):
        if history_clean[delay_col].null_count() > 0:
            raise ValueError(f"history_clean[{delay_col!r}] must not contain null values.")
        f64_series = history_clean[delay_col].cast(pl.Float64)
        if (
            int(f64_series.is_nan().fill_null(False).sum()) > 0
            or int(f64_series.is_infinite().fill_null(False).sum()) > 0
        ):
            raise InvalidSnapshotError(
                f"history_clean[{delay_col!r}] contains non-finite value(s)."
            )

    code_map = _build_canonical_code_map(aerodromes_df)

    # ------------------------------------------------------------------
    # Stream 1: Actual departures ONLY (dep_act_utc, dep_delay_min)
    # ------------------------------------------------------------------
    dep_events = _canonicalize_identities(
        history_clean.select(
            [
                "flight_key",
                "airline_icao",
                "origin_icao",
                "dest_icao",
                "dep_act_utc",
                "dep_delay_min",
            ]
        ),
        code_map,
    ).select(
        pl.col("flight_key").cast(pl.String).alias("flight_key"),
        pl.col("_norm_origin"),
        pl.col("_norm_airline"),
        pl.col("dep_act_utc").cast(pl.Datetime("us", "UTC")).alias("dep_act_utc"),
        pl.col("dep_delay_min").cast(pl.Float64).alias("_dep_delay_f64"),
        (pl.col("dep_delay_min").cast(pl.Float64) > float(DELAY_15_THRESHOLD_MIN))
        .cast(pl.Int64)
        .alias("_dep_del15"),
        (pl.col("dep_delay_min").cast(pl.Float64) > float(SEVERE_DELAY_60_THRESHOLD_MIN))
        .cast(pl.Int64)
        .alias("_dep_sev60"),
    )

    system_dep_prefix = (
        dep_events.group_by("dep_act_utc")
        .agg(
            pl.len().cast(pl.Int64).alias("_bucket_n"),
            pl.col("_dep_delay_f64").sum().cast(pl.Float64).alias("_b_delay"),
        )
        .sort("dep_act_utc")
        .select(
            pl.col("dep_act_utc"),
            pl.col("_bucket_n"),
            pl.col("dep_act_utc").shift(1).alias("_prev_ts_utc"),
            pl.col("_bucket_n").cum_sum().alias("cum_n"),
            pl.col("_b_delay").cum_sum().alias("cum_delay"),
        )
        .set_sorted("dep_act_utc")
        .rechunk()
    )

    airport_dep_prefix = (
        dep_events.group_by(["_norm_origin", "dep_act_utc"])
        .agg(
            pl.len().cast(pl.Int64).alias("_b_n"),
            pl.col("_dep_delay_f64").sum().cast(pl.Float64).alias("_b_delay"),
            pl.col("_dep_del15").sum().cast(pl.Int64).alias("_b_del15"),
            pl.col("_dep_sev60").sum().cast(pl.Int64).alias("_b_sev60"),
        )
        .sort(["_norm_origin", "dep_act_utc"])
        .select(
            "_norm_origin",
            "dep_act_utc",
            pl.col("_b_n").cum_sum().over("_norm_origin").alias("cum_n"),
            pl.col("_b_delay").cum_sum().over("_norm_origin").alias("cum_delay"),
            pl.col("_b_del15").cum_sum().over("_norm_origin").alias("cum_del15"),
            pl.col("_b_sev60").cum_sum().over("_norm_origin").alias("cum_sev60"),
        )
        .rechunk()
    )

    airline_dep_prefix = (
        dep_events.group_by(["_norm_airline", "dep_act_utc"])
        .agg(
            pl.len().cast(pl.Int64).alias("_b_n"),
            pl.col("_dep_delay_f64").sum().cast(pl.Float64).alias("_b_delay"),
        )
        .sort(["_norm_airline", "dep_act_utc"])
        .select(
            "_norm_airline",
            "dep_act_utc",
            pl.col("_b_n").cum_sum().over("_norm_airline").alias("cum_n"),
            pl.col("_b_delay").cum_sum().over("_norm_airline").alias("cum_delay"),
        )
        .rechunk()
    )

    self_dep_lookup = (
        dep_events.select(
            pl.col("flight_key"),
            pl.col("_norm_origin").alias("_self_dep_origin"),
            pl.col("_norm_airline").alias("_self_dep_airline"),
            pl.col("dep_act_utc").alias("_self_dep_ts"),
            pl.col("_dep_delay_f64").alias("_self_dep_delay"),
            pl.col("_dep_del15").alias("_self_dep_del15"),
            pl.col("_dep_sev60").alias("_self_dep_sev60"),
        )
        .sort("flight_key")
        .set_sorted("flight_key")
        .rechunk()
    )

    # ------------------------------------------------------------------
    # Stream 2: Actual arrivals ONLY (arr_act_utc, arr_delay_min)
    # ------------------------------------------------------------------
    arr_events = (
        _canonicalize_identities(
            history_clean.select(
                [
                    "flight_key",
                    "airline_icao",
                    "origin_icao",
                    "dest_icao",
                    "arr_act_utc",
                    "arr_delay_min",
                ]
            ),
            code_map,
        )
        .with_columns(
            pl.concat_str(["_norm_airline", "_norm_dest"], separator="|").alias(
                "_airline_dest_key"
            ),
        )
        .select(
            pl.col("flight_key").cast(pl.String).alias("flight_key"),
            pl.col("_norm_dest"),
            pl.col("_norm_airline"),
            pl.col("_airline_dest_key"),
            pl.col("arr_act_utc").cast(pl.Datetime("us", "UTC")).alias("arr_act_utc"),
            pl.col("arr_delay_min").cast(pl.Float64).alias("_arr_delay_f64"),
            (pl.col("arr_delay_min").cast(pl.Float64) > float(SEVERE_DELAY_60_THRESHOLD_MIN))
            .cast(pl.Int64)
            .alias("_arr_sev60"),
        )
    )

    system_arr_prefix = (
        arr_events.group_by("arr_act_utc")
        .agg(
            pl.len().cast(pl.Int64).alias("_bucket_n"),
            pl.col("_arr_sev60").sum().cast(pl.Int64).alias("_b_sev60"),
        )
        .sort("arr_act_utc")
        .select(
            pl.col("arr_act_utc"),
            pl.col("_bucket_n"),
            pl.col("arr_act_utc").shift(1).alias("_prev_ts_utc"),
            pl.col("_bucket_n").cum_sum().alias("cum_n"),
            pl.col("_b_sev60").cum_sum().alias("cum_sev60"),
        )
        .set_sorted("arr_act_utc")
        .rechunk()
    )

    airport_arr_prefix = (
        arr_events.group_by(["_norm_dest", "arr_act_utc"])
        .agg(
            pl.len().cast(pl.Int64).alias("_b_n"),
            pl.col("_arr_delay_f64").sum().cast(pl.Float64).alias("_b_delay"),
            pl.col("_arr_sev60").sum().cast(pl.Int64).alias("_b_sev60"),
        )
        .sort(["_norm_dest", "arr_act_utc"])
        .select(
            "_norm_dest",
            "arr_act_utc",
            pl.col("_b_n").cum_sum().over("_norm_dest").alias("cum_n"),
            pl.col("_b_delay").cum_sum().over("_norm_dest").alias("cum_delay"),
            pl.col("_b_sev60").cum_sum().over("_norm_dest").alias("cum_sev60"),
        )
        .rechunk()
    )

    airline_arr_prefix = (
        arr_events.group_by(["_norm_airline", "arr_act_utc"])
        .agg(
            pl.len().cast(pl.Int64).alias("_b_n"),
            pl.col("_arr_sev60").sum().cast(pl.Int64).alias("_b_sev60"),
        )
        .sort(["_norm_airline", "arr_act_utc"])
        .select(
            "_norm_airline",
            "arr_act_utc",
            pl.col("_b_n").cum_sum().over("_norm_airline").alias("cum_n"),
            pl.col("_b_sev60").cum_sum().over("_norm_airline").alias("cum_sev60"),
        )
        .rechunk()
    )

    airline_airport_arr_prefix = (
        arr_events.group_by(["_airline_dest_key", "arr_act_utc"])
        .agg(
            pl.len().cast(pl.Int64).alias("_b_n"),
            pl.col("_arr_delay_f64").sum().cast(pl.Float64).alias("_b_delay"),
            pl.col("_arr_sev60").sum().cast(pl.Int64).alias("_b_sev60"),
        )
        .sort(["_airline_dest_key", "arr_act_utc"])
        .select(
            "_airline_dest_key",
            "arr_act_utc",
            pl.col("_b_n").cum_sum().over("_airline_dest_key").alias("cum_n"),
            pl.col("_b_delay").cum_sum().over("_airline_dest_key").alias("cum_delay"),
            pl.col("_b_sev60").cum_sum().over("_airline_dest_key").alias("cum_sev60"),
        )
        .rechunk()
    )

    self_arr_lookup = (
        arr_events.select(
            pl.col("flight_key"),
            pl.col("_norm_dest").alias("_self_arr_dest"),
            pl.col("_norm_airline").alias("_self_arr_airline"),
            pl.col("_airline_dest_key").alias("_self_arr_airline_dest"),
            pl.col("arr_act_utc").alias("_self_arr_ts"),
            pl.col("_arr_delay_f64").alias("_self_arr_delay"),
            pl.col("_arr_sev60").alias("_self_arr_sev60"),
        )
        .sort("flight_key")
        .set_sorted("flight_key")
        .rechunk()
    )

    return NetworkCascadeIndex(
        code_to_canonical=MappingProxyType(code_map),
        system_dep_prefix=system_dep_prefix,
        system_dep_ts_us=system_dep_prefix["dep_act_utc"].to_physical(),
        system_dep_prev_us=system_dep_prefix["_prev_ts_utc"].to_physical(),
        airport_dep_prefix=airport_dep_prefix,
        airport_dep_ts_us=airport_dep_prefix["dep_act_utc"].to_physical(),
        airport_dep_slices=MappingProxyType(
            _compute_group_slices(airport_dep_prefix, "_norm_origin")
        ),
        airline_dep_prefix=airline_dep_prefix,
        airline_dep_ts_us=airline_dep_prefix["dep_act_utc"].to_physical(),
        airline_dep_slices=MappingProxyType(
            _compute_group_slices(airline_dep_prefix, "_norm_airline")
        ),
        self_dep_lookup=self_dep_lookup,
        self_dep_ts_us=self_dep_lookup["_self_dep_ts"].to_physical(),
        system_arr_prefix=system_arr_prefix,
        system_arr_ts_us=system_arr_prefix["arr_act_utc"].to_physical(),
        system_arr_prev_us=system_arr_prefix["_prev_ts_utc"].to_physical(),
        airport_arr_prefix=airport_arr_prefix,
        airport_arr_ts_us=airport_arr_prefix["arr_act_utc"].to_physical(),
        airport_arr_slices=MappingProxyType(
            _compute_group_slices(airport_arr_prefix, "_norm_dest")
        ),
        airline_arr_prefix=airline_arr_prefix,
        airline_arr_ts_us=airline_arr_prefix["arr_act_utc"].to_physical(),
        airline_arr_slices=MappingProxyType(
            _compute_group_slices(airline_arr_prefix, "_norm_airline")
        ),
        airline_airport_arr_prefix=airline_airport_arr_prefix,
        airline_airport_arr_ts_us=airline_airport_arr_prefix["arr_act_utc"].to_physical(),
        airline_airport_arr_slices=MappingProxyType(
            _compute_group_slices(airline_airport_arr_prefix, "_airline_dest_key")
        ),
        self_arr_lookup=self_arr_lookup,
        self_arr_ts_us=self_arr_lookup["_self_arr_ts"].to_physical(),
        event_count=dep_events.height,
    )


def _assert_causal_network_timestamps(
    cutoff_utc: pl.Series,
    max_obs_utc: pl.Series,
    *,
    source_label: str,
) -> None:
    """Defensively assert ``cutoff_utc - 4h < max_obs_utc <= cutoff_utc``."""
    if max_obs_utc.null_count() == max_obs_utc.len():
        return

    if cutoff_utc.len() == 1:
        obs_dt = max_obs_utc[0]
        cut_dt = cutoff_utc[0]
        if isinstance(obs_dt, datetime) and isinstance(cut_dt, datetime):
            if obs_dt > cut_dt:
                raise CausalCutoffViolationError(
                    cutoff_utc=cut_dt.astimezone(UTC),
                    observed_at_utc=obs_dt.astimezone(UTC),
                    source=source_label,
                )
            if (cut_dt - obs_dt) >= MAX_NETWORK_LOOKBACK_WINDOW:
                raise InvalidSnapshotError(
                    f"{source_label} emitted 1 timestamp(s) outside the "
                    f"half-open ({MAX_NETWORK_LOOKBACK_WINDOW!r}) lookback window."
                )
        return

    check_df = pl.DataFrame({"_cutoff": cutoff_utc, "_obs": max_obs_utc}).filter(
        pl.col("_obs").is_not_null()
    )

    future_rows = check_df.filter(pl.col("_obs") > pl.col("_cutoff"))
    if future_rows.height > 0:
        row = future_rows.row(0, named=True)
        obs_val: datetime = row["_obs"]
        cut_val: datetime = row["_cutoff"]
        raise CausalCutoffViolationError(
            cutoff_utc=cut_val.astimezone(UTC),
            observed_at_utc=obs_val.astimezone(UTC),
            source=source_label,
        )

    max_win_us = _timedelta_to_us(MAX_NETWORK_LOOKBACK_WINDOW)
    stale_rows = check_df.filter(
        (pl.col("_cutoff").to_physical() - pl.col("_obs").to_physical()) >= max_win_us
    )
    if stale_rows.height > 0:
        raise InvalidSnapshotError(
            f"{source_label} emitted {stale_rows.height} timestamp(s) outside the "
            f"half-open ({MAX_NETWORK_LOOKBACK_WINDOW!r}) lookback window."
        )


def _query_network_fast(
    flight_keys: list[str],
    origins: list[str],
    dests: list[str],
    airlines: list[str],
    airline_orig_keys: list[str],
    cutoffs_us: list[int],
    index: NetworkCascadeIndex,
) -> pl.DataFrame:
    """True O(M log N) serving path using search_sorted on pre-sorted arrays and slices."""
    w2_us = _timedelta_to_us(NETWORK_WINDOW_2H)
    w3_us = _timedelta_to_us(NETWORK_WINDOW_3H)
    w4_us = _timedelta_to_us(NETWORK_WINDOW_4H)

    # Pre-extract Polars Series references (O(1) zero-copy handles).
    sys_dep_ts_us = index.system_dep_ts_us
    sys_dep_prev_us = index.system_dep_prev_us
    sys_dep_ts = index.system_dep_prefix["dep_act_utc"]
    sys_dep_prev = index.system_dep_prefix["_prev_ts_utc"]
    sys_dep_bn = index.system_dep_prefix["_bucket_n"]
    sys_dep_n = index.system_dep_prefix["cum_n"]
    sys_dep_del = index.system_dep_prefix["cum_delay"]

    ap_dep_ts_us = index.airport_dep_ts_us
    ap_dep_slices = index.airport_dep_slices
    ap_dep_n = index.airport_dep_prefix["cum_n"]
    ap_dep_del = index.airport_dep_prefix["cum_delay"]
    ap_dep_d15 = index.airport_dep_prefix["cum_del15"]
    ap_dep_s60 = index.airport_dep_prefix["cum_sev60"]

    al_dep_ts_us = index.airline_dep_ts_us
    al_dep_slices = index.airline_dep_slices
    al_dep_n = index.airline_dep_prefix["cum_n"]
    al_dep_del = index.airline_dep_prefix["cum_delay"]

    sd_fk = index.self_dep_lookup["flight_key"]
    sd_orig = index.self_dep_lookup["_self_dep_origin"]
    sd_al = index.self_dep_lookup["_self_dep_airline"]
    sd_ts_us = index.self_dep_ts_us
    sd_del = index.self_dep_lookup["_self_dep_delay"]
    sd_d15 = index.self_dep_lookup["_self_dep_del15"]
    sd_s60 = index.self_dep_lookup["_self_dep_sev60"]
    sd_len = sd_fk.len()

    sys_arr_ts_us = index.system_arr_ts_us
    sys_arr_prev_us = index.system_arr_prev_us
    sys_arr_ts = index.system_arr_prefix["arr_act_utc"]
    sys_arr_prev = index.system_arr_prefix["_prev_ts_utc"]
    sys_arr_bn = index.system_arr_prefix["_bucket_n"]
    sys_arr_n = index.system_arr_prefix["cum_n"]
    sys_arr_s60 = index.system_arr_prefix["cum_sev60"]

    ap_arr_ts_us = index.airport_arr_ts_us
    ap_arr_slices = index.airport_arr_slices
    ap_arr_n = index.airport_arr_prefix["cum_n"]
    ap_arr_del = index.airport_arr_prefix["cum_delay"]
    ap_arr_s60 = index.airport_arr_prefix["cum_sev60"]

    al_arr_ts_us = index.airline_arr_ts_us
    al_arr_slices = index.airline_arr_slices
    al_arr_n = index.airline_arr_prefix["cum_n"]
    al_arr_s60 = index.airline_arr_prefix["cum_sev60"]

    aa_arr_ts_us = index.airline_airport_arr_ts_us
    aa_arr_slices = index.airline_airport_arr_slices
    aa_arr_n = index.airline_airport_arr_prefix["cum_n"]
    aa_arr_del = index.airline_airport_arr_prefix["cum_delay"]
    aa_arr_s60 = index.airline_airport_arr_prefix["cum_sev60"]

    sa_fk = index.self_arr_lookup["flight_key"]
    sa_dest = index.self_arr_lookup["_self_arr_dest"]
    sa_al = index.self_arr_lookup["_self_arr_airline"]
    sa_ad = index.self_arr_lookup["_self_arr_airline_dest"]
    sa_ts_us = index.self_arr_ts_us
    sa_del = index.self_arr_lookup["_self_arr_delay"]
    sa_s60 = index.self_arr_lookup["_self_arr_sev60"]
    sa_len = sa_fk.len()

    def _window_positions(
        ts_series: pl.Series,
        bounds: tuple[int, int] | None,
        hi_us: int,
        lo_us: int,
    ) -> tuple[int | None, int | None]:
        if bounds is None:
            return None, None
        offset, length = bounds
        if length == 0:
            return None, None
        sub = ts_series.slice(offset, length)
        p_hi = _search_sorted_int(sub, hi_us, side="right") - 1
        if p_hi < 0:
            return None, None
        p_lo = _search_sorted_int(sub, lo_us, side="right") - 1
        return offset + p_hi, (offset + p_lo if p_lo >= 0 else None)

    def _diff_int(series: pl.Series, i_hi: int | None, i_lo: int | None) -> int:
        if i_hi is None:
            return 0
        hi_val = int(series[i_hi])
        lo_val = int(series[i_lo]) if i_lo is not None else 0
        return hi_val - lo_val

    def _diff_float(series: pl.Series, i_hi: int | None, i_lo: int | None) -> float:
        if i_hi is None:
            return 0.0
        hi_val = float(series[i_hi])
        lo_val = float(series[i_lo]) if i_lo is not None else 0.0
        return hi_val - lo_val

    def _ratio(num: int, den: int) -> float | None:
        if den <= 0:
            return None
        val = num / den
        return 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)

    def _mean(total: float, den: int) -> float | None:
        return (total / den) if den > 0 else None

    sys_dep_bounds: tuple[int, int] | None = (
        (0, sys_dep_ts_us.len()) if sys_dep_ts_us.len() > 0 else None
    )
    sys_arr_bounds: tuple[int, int] | None = (
        (0, sys_arr_ts_us.len()) if sys_arr_ts_us.len() > 0 else None
    )

    out_cols: dict[str, list[object]] = {
        "flight_key": [],
        "orig_dep_count_2h": [],
        "orig_dep_mean_delay_2h": [],
        "orig_dep_del15_rate_2h": [],
        "orig_dep_sev60_rate_2h": [],
        "orig_dep_mean_delay_4h": [],
        "orig_arr_count_2h": [],
        "orig_arr_mean_delay_2h": [],
        "orig_arr_sev60_rate_2h": [],
        "orig_arr_mean_delay_4h": [],
        "airline_orig_arr_count_3h": [],
        "airline_orig_arr_mean_delay_3h": [],
        "airline_orig_arr_sev60_rate_3h": [],
        "dest_arr_count_2h": [],
        "dest_arr_mean_delay_2h": [],
        "dest_arr_sev60_rate_2h": [],
        "dest_dep_mean_delay_2h": [],
        "airline_dep_mean_delay_2h": [],
        "airline_arr_sev60_rate_3h": [],
        "system_dep_mean_delay_2h": [],
        "system_arr_sev60_rate_2h": [],
        "_max_network_dep_act_utc": [],
        "_max_network_arr_act_utc": [],
    }

    for i in range(len(flight_keys)):
        fk = str(flight_keys[i])
        orig = str(origins[i])
        dest = str(dests[i])
        al = str(airlines[i])
        al_orig = str(airline_orig_keys[i])
        c_us = int(cutoffs_us[i])
        c_m2_us = c_us - w2_us
        c_m3_us = c_us - w3_us
        c_m4_us = c_us - w4_us

        # O(log N) self-exclusion lookups on flight_key.
        sd_hit = False
        sd_o = ""
        sd_a = ""
        sd_t = 0
        sd_d = 0.0
        sd_15 = 0
        sd_60 = 0
        if sd_len > 0:
            s_pos = _search_sorted_int(sd_fk, fk, side="left")
            if s_pos < sd_len and str(sd_fk[s_pos]) == fk:
                sd_hit = True
                sd_o = str(sd_orig[s_pos])
                sd_a = str(sd_al[s_pos])
                sd_t = int(sd_ts_us[s_pos])
                sd_d = float(sd_del[s_pos])
                sd_15 = int(sd_d15[s_pos])
                sd_60 = int(sd_s60[s_pos])

        sa_hit = False
        sa_dst = ""
        sa_a = ""
        sa_ad_key = ""
        sa_t = 0
        sa_d = 0.0
        sa_60 = 0
        if sa_len > 0:
            s_pos = _search_sorted_int(sa_fk, fk, side="left")
            if s_pos < sa_len and str(sa_fk[s_pos]) == fk:
                sa_hit = True
                sa_dst = str(sa_dest[s_pos])
                sa_a = str(sa_al[s_pos])
                sa_ad_key = str(sa_ad[s_pos])
                sa_t = int(sa_ts_us[s_pos])
                sa_d = float(sa_del[s_pos])
                sa_60 = int(sa_s60[s_pos])

        hit_dep_2h = sd_hit and (c_m2_us < sd_t <= c_us)
        hit_dep_4h = sd_hit and (c_m4_us < sd_t <= c_us)
        hit_arr_2h = sa_hit and (c_m2_us < sa_t <= c_us)
        hit_arr_3h = sa_hit and (c_m3_us < sa_t <= c_us)
        hit_arr_4h = sa_hit and (c_m4_us < sa_t <= c_us)

        # Channel A: Origin actual departures (2h & 4h)
        orig_dep_bounds = ap_dep_slices.get(orig)
        od_hi2, od_lo2 = _window_positions(ap_dep_ts_us, orig_dep_bounds, c_us, c_m2_us)
        od_n2 = _diff_int(ap_dep_n, od_hi2, od_lo2)
        od_del2 = _diff_float(ap_dep_del, od_hi2, od_lo2)
        od_d15_2 = _diff_int(ap_dep_d15, od_hi2, od_lo2)
        od_s60_2 = _diff_int(ap_dep_s60, od_hi2, od_lo2)
        if hit_dep_2h and sd_o == orig:
            od_n2 -= 1
            od_del2 -= sd_d
            od_d15_2 -= sd_15
            od_s60_2 -= sd_60

        od_hi4, od_lo4 = _window_positions(ap_dep_ts_us, orig_dep_bounds, c_us, c_m4_us)
        od_n4 = _diff_int(ap_dep_n, od_hi4, od_lo4)
        od_del4 = _diff_float(ap_dep_del, od_hi4, od_lo4)
        if hit_dep_4h and sd_o == orig:
            od_n4 -= 1
            od_del4 -= sd_d

        # Channel B: Origin inbound actual arrivals (2h & 4h)
        orig_arr_bounds = ap_arr_slices.get(orig)
        oa_hi2, oa_lo2 = _window_positions(ap_arr_ts_us, orig_arr_bounds, c_us, c_m2_us)
        oa_n2 = _diff_int(ap_arr_n, oa_hi2, oa_lo2)
        oa_del2 = _diff_float(ap_arr_del, oa_hi2, oa_lo2)
        oa_s60_2 = _diff_int(ap_arr_s60, oa_hi2, oa_lo2)
        if hit_arr_2h and sa_dst == orig:
            oa_n2 -= 1
            oa_del2 -= sa_d
            oa_s60_2 -= sa_60

        oa_hi4, oa_lo4 = _window_positions(ap_arr_ts_us, orig_arr_bounds, c_us, c_m4_us)
        oa_n4 = _diff_int(ap_arr_n, oa_hi4, oa_lo4)
        oa_del4 = _diff_float(ap_arr_del, oa_hi4, oa_lo4)
        if hit_arr_4h and sa_dst == orig:
            oa_n4 -= 1
            oa_del4 -= sa_d

        # Channel C: Same-airline inbound actual arrivals at origin (3h)
        aoa_bounds = aa_arr_slices.get(al_orig)
        aoa_hi3, aoa_lo3 = _window_positions(aa_arr_ts_us, aoa_bounds, c_us, c_m3_us)
        aoa_n3 = _diff_int(aa_arr_n, aoa_hi3, aoa_lo3)
        aoa_del3 = _diff_float(aa_arr_del, aoa_hi3, aoa_lo3)
        aoa_s60_3 = _diff_int(aa_arr_s60, aoa_hi3, aoa_lo3)
        if hit_arr_3h and sa_ad_key == al_orig:
            aoa_n3 -= 1
            aoa_del3 -= sa_d
            aoa_s60_3 -= sa_60

        # Channel D: Destination actual arrivals & departures (2h)
        dest_arr_bounds = ap_arr_slices.get(dest)
        da_hi2, da_lo2 = _window_positions(ap_arr_ts_us, dest_arr_bounds, c_us, c_m2_us)
        da_n2 = _diff_int(ap_arr_n, da_hi2, da_lo2)
        da_del2 = _diff_float(ap_arr_del, da_hi2, da_lo2)
        da_s60_2 = _diff_int(ap_arr_s60, da_hi2, da_lo2)
        if hit_arr_2h and sa_dst == dest:
            da_n2 -= 1
            da_del2 -= sa_d
            da_s60_2 -= sa_60

        dest_dep_bounds = ap_dep_slices.get(dest)
        dd_hi2, dd_lo2 = _window_positions(ap_dep_ts_us, dest_dep_bounds, c_us, c_m2_us)
        dd_n2 = _diff_int(ap_dep_n, dd_hi2, dd_lo2)
        dd_del2 = _diff_float(ap_dep_del, dd_hi2, dd_lo2)
        if hit_dep_2h and sd_o == dest:
            dd_n2 -= 1
            dd_del2 -= sd_d

        # Channel E: Airline-wide & national system-wide cascade
        al_dep_bounds = al_dep_slices.get(al)
        ald_hi2, ald_lo2 = _window_positions(al_dep_ts_us, al_dep_bounds, c_us, c_m2_us)
        ald_n2 = _diff_int(al_dep_n, ald_hi2, ald_lo2)
        ald_del2 = _diff_float(al_dep_del, ald_hi2, ald_lo2)
        if hit_dep_2h and sd_a == al:
            ald_n2 -= 1
            ald_del2 -= sd_d

        al_arr_bounds = al_arr_slices.get(al)
        ala_hi3, ala_lo3 = _window_positions(al_arr_ts_us, al_arr_bounds, c_us, c_m3_us)
        ala_n3 = _diff_int(al_arr_n, ala_hi3, ala_lo3)
        ala_s60_3 = _diff_int(al_arr_s60, ala_hi3, ala_lo3)
        if hit_arr_3h and sa_a == al:
            ala_n3 -= 1
            ala_s60_3 -= sa_60

        sysd_hi2, sysd_lo2 = _window_positions(sys_dep_ts_us, sys_dep_bounds, c_us, c_m2_us)
        sysd_n2 = _diff_int(sys_dep_n, sysd_hi2, sysd_lo2)
        sysd_del2 = _diff_float(sys_dep_del, sysd_hi2, sysd_lo2)
        if hit_dep_2h:
            sysd_n2 -= 1
            sysd_del2 -= sd_d

        sysa_hi2, sysa_lo2 = _window_positions(sys_arr_ts_us, sys_arr_bounds, c_us, c_m2_us)
        sysa_n2 = _diff_int(sys_arr_n, sysa_hi2, sysa_lo2)
        sysa_s60_2 = _diff_int(sys_arr_s60, sysa_hi2, sysa_lo2)
        if hit_arr_2h:
            sysa_n2 -= 1
            sysa_s60_2 -= sa_60

        # Exact max non-self observation timestamps across the 4h lookback horizon
        # using integer epoch-microsecond comparisons (zero float rounding).
        max_dep_dt: datetime | None = None
        if sysd_hi2 is not None:
            matched_dep_us = int(sys_dep_ts_us[sysd_hi2])
            if sd_hit and sd_t == matched_dep_us and int(sys_dep_bn[sysd_hi2]) == 1:
                cand_us_raw = sys_dep_prev_us[sysd_hi2]
                cand_dt = sys_dep_prev[sysd_hi2]
            else:
                cand_us_raw = matched_dep_us
                cand_dt = sys_dep_ts[sysd_hi2]
            if (
                isinstance(cand_us_raw, int)
                and isinstance(cand_dt, datetime)
                and cand_us_raw > c_m4_us
            ):
                max_dep_dt = cand_dt

        max_arr_dt: datetime | None = None
        if sysa_hi2 is not None:
            matched_arr_us = int(sys_arr_ts_us[sysa_hi2])
            if sa_hit and sa_t == matched_arr_us and int(sys_arr_bn[sysa_hi2]) == 1:
                cand_us_raw = sys_arr_prev_us[sysa_hi2]
                cand_dt = sys_arr_prev[sysa_hi2]
            else:
                cand_us_raw = matched_arr_us
                cand_dt = sys_arr_ts[sysa_hi2]
            if (
                isinstance(cand_us_raw, int)
                and isinstance(cand_dt, datetime)
                and cand_us_raw > c_m4_us
            ):
                max_arr_dt = cand_dt

        out_cols["flight_key"].append(fk)
        out_cols["orig_dep_count_2h"].append(od_n2)
        out_cols["orig_dep_mean_delay_2h"].append(_mean(od_del2, od_n2))
        out_cols["orig_dep_del15_rate_2h"].append(_ratio(od_d15_2, od_n2))
        out_cols["orig_dep_sev60_rate_2h"].append(_ratio(od_s60_2, od_n2))
        out_cols["orig_dep_mean_delay_4h"].append(_mean(od_del4, od_n4))
        out_cols["orig_arr_count_2h"].append(oa_n2)
        out_cols["orig_arr_mean_delay_2h"].append(_mean(oa_del2, oa_n2))
        out_cols["orig_arr_sev60_rate_2h"].append(_ratio(oa_s60_2, oa_n2))
        out_cols["orig_arr_mean_delay_4h"].append(_mean(oa_del4, oa_n4))
        out_cols["airline_orig_arr_count_3h"].append(aoa_n3)
        out_cols["airline_orig_arr_mean_delay_3h"].append(_mean(aoa_del3, aoa_n3))
        out_cols["airline_orig_arr_sev60_rate_3h"].append(_ratio(aoa_s60_3, aoa_n3))
        out_cols["dest_arr_count_2h"].append(da_n2)
        out_cols["dest_arr_mean_delay_2h"].append(_mean(da_del2, da_n2))
        out_cols["dest_arr_sev60_rate_2h"].append(_ratio(da_s60_2, da_n2))
        out_cols["dest_dep_mean_delay_2h"].append(_mean(dd_del2, dd_n2))
        out_cols["airline_dep_mean_delay_2h"].append(_mean(ald_del2, ald_n2))
        out_cols["airline_arr_sev60_rate_3h"].append(_ratio(ala_s60_3, ala_n3))
        out_cols["system_dep_mean_delay_2h"].append(_mean(sysd_del2, sysd_n2))
        out_cols["system_arr_sev60_rate_2h"].append(_ratio(sysa_s60_2, sysa_n2))
        out_cols["_max_network_dep_act_utc"].append(max_dep_dt)
        out_cols["_max_network_arr_act_utc"].append(max_arr_dt)

    full_schema: dict[str, pl.DataType] = {**_BASE_OUTPUT_SCHEMA, **_OBS_TS_SCHEMA}
    return pl.DataFrame(out_cols, schema=full_schema)


def _asof_prefix_lookup(
    queries_df: pl.DataFrame,
    prefix_df: pl.DataFrame,
    *,
    left_ts_col: str,
    right_ts_col: str,
    left_by_col: str | None,
    right_by_col: str | None,
    rename_map: Mapping[str, str],
    extra_ts_renames: Mapping[str, str] | None = None,
) -> pl.DataFrame:
    zero_exprs: list[pl.Expr] = []
    fill_exprs: list[pl.Expr] = []
    for src_col, dst_col in rename_map.items():
        dtype = prefix_df.schema[src_col]
        if dtype == pl.Float64:
            zero_exprs.append(pl.lit(0.0, dtype=pl.Float64).alias(dst_col))
            fill_exprs.append(pl.col(src_col).fill_null(0.0).cast(pl.Float64).alias(dst_col))
        else:
            zero_exprs.append(pl.lit(0, dtype=pl.Int64).alias(dst_col))
            fill_exprs.append(pl.col(src_col).fill_null(0).cast(pl.Int64).alias(dst_col))

    if extra_ts_renames:
        for src_col, dst_col in extra_ts_renames.items():
            dtype = prefix_df.schema[src_col]
            zero_exprs.append(pl.lit(None, dtype=dtype).alias(dst_col))
            fill_exprs.append(pl.col(src_col).alias(dst_col))

    if prefix_df.height == 0:
        return queries_df.select(["_row_idx", *zero_exprs])

    if left_by_col is None or right_by_col is None:
        sorted_left = (
            queries_df.select(["_row_idx", left_ts_col]).sort(left_ts_col).set_sorted(left_ts_col)
        )
        joined = sorted_left.join_asof(
            prefix_df,
            left_on=left_ts_col,
            right_on=right_ts_col,
            strategy="backward",
            allow_exact_matches=True,
            check_sortedness=False,
        )
        return joined.select(["_row_idx", *fill_exprs])

    sorted_left = queries_df.select(["_row_idx", left_by_col, left_ts_col]).sort(
        [left_by_col, left_ts_col]
    )
    joined = sorted_left.join_asof(
        prefix_df,
        left_on=left_ts_col,
        right_on=right_ts_col,
        by_left=left_by_col,
        by_right=right_by_col,
        strategy="backward",
        allow_exact_matches=True,
        check_sortedness=False,
    )
    return joined.select(["_row_idx", *fill_exprs])


def _query_network_batch(q: pl.DataFrame, index: NetworkCascadeIndex) -> pl.DataFrame:
    """Vectorized Polars backward ``join_asof`` path for large offline batches."""
    if index.event_count == 0:
        return q.select(
            pl.col("flight_key"),
            pl.lit(0, dtype=pl.Int64).alias("orig_dep_count_2h"),
            pl.lit(None, dtype=pl.Float64).alias("orig_dep_mean_delay_2h"),
            pl.lit(None, dtype=pl.Float64).alias("orig_dep_del15_rate_2h"),
            pl.lit(None, dtype=pl.Float64).alias("orig_dep_sev60_rate_2h"),
            pl.lit(None, dtype=pl.Float64).alias("orig_dep_mean_delay_4h"),
            pl.lit(0, dtype=pl.Int64).alias("orig_arr_count_2h"),
            pl.lit(None, dtype=pl.Float64).alias("orig_arr_mean_delay_2h"),
            pl.lit(None, dtype=pl.Float64).alias("orig_arr_sev60_rate_2h"),
            pl.lit(None, dtype=pl.Float64).alias("orig_arr_mean_delay_4h"),
            pl.lit(0, dtype=pl.Int64).alias("airline_orig_arr_count_3h"),
            pl.lit(None, dtype=pl.Float64).alias("airline_orig_arr_mean_delay_3h"),
            pl.lit(None, dtype=pl.Float64).alias("airline_orig_arr_sev60_rate_3h"),
            pl.lit(0, dtype=pl.Int64).alias("dest_arr_count_2h"),
            pl.lit(None, dtype=pl.Float64).alias("dest_arr_mean_delay_2h"),
            pl.lit(None, dtype=pl.Float64).alias("dest_arr_sev60_rate_2h"),
            pl.lit(None, dtype=pl.Float64).alias("dest_dep_mean_delay_2h"),
            pl.lit(None, dtype=pl.Float64).alias("airline_dep_mean_delay_2h"),
            pl.lit(None, dtype=pl.Float64).alias("airline_arr_sev60_rate_3h"),
            pl.lit(None, dtype=pl.Float64).alias("system_dep_mean_delay_2h"),
            pl.lit(None, dtype=pl.Float64).alias("system_arr_sev60_rate_2h"),
            pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias("_max_network_dep_act_utc"),
            pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias("_max_network_arr_act_utc"),
        )

    # ---- Departure stream prefix lookups ----
    sys_dep_t = _asof_prefix_lookup(
        q,
        index.system_dep_prefix,
        left_ts_col="_cutoff_utc",
        right_ts_col="dep_act_utc",
        left_by_col=None,
        right_by_col=None,
        rename_map={"cum_n": "_sd_n_t", "cum_delay": "_sd_d_t", "_bucket_n": "_sd_bn_t"},
        extra_ts_renames={"dep_act_utc": "_sd_ts_t", "_prev_ts_utc": "_sd_prev_t"},
    )
    sys_dep_2 = _asof_prefix_lookup(
        q,
        index.system_dep_prefix,
        left_ts_col="_cutoff_m2h",
        right_ts_col="dep_act_utc",
        left_by_col=None,
        right_by_col=None,
        rename_map={"cum_n": "_sd_n_2", "cum_delay": "_sd_d_2"},
    )

    orig_dep_t = _asof_prefix_lookup(
        q,
        index.airport_dep_prefix,
        left_ts_col="_cutoff_utc",
        right_ts_col="dep_act_utc",
        left_by_col="_norm_origin",
        right_by_col="_norm_origin",
        rename_map={
            "cum_n": "_od_n_t",
            "cum_delay": "_od_d_t",
            "cum_del15": "_od_15_t",
            "cum_sev60": "_od_60_t",
        },
    )
    orig_dep_2 = _asof_prefix_lookup(
        q,
        index.airport_dep_prefix,
        left_ts_col="_cutoff_m2h",
        right_ts_col="dep_act_utc",
        left_by_col="_norm_origin",
        right_by_col="_norm_origin",
        rename_map={
            "cum_n": "_od_n_2",
            "cum_delay": "_od_d_2",
            "cum_del15": "_od_15_2",
            "cum_sev60": "_od_60_2",
        },
    )
    orig_dep_4 = _asof_prefix_lookup(
        q,
        index.airport_dep_prefix,
        left_ts_col="_cutoff_m4h",
        right_ts_col="dep_act_utc",
        left_by_col="_norm_origin",
        right_by_col="_norm_origin",
        rename_map={"cum_n": "_od_n_4", "cum_delay": "_od_d_4"},
    )

    dest_dep_t = _asof_prefix_lookup(
        q,
        index.airport_dep_prefix,
        left_ts_col="_cutoff_utc",
        right_ts_col="dep_act_utc",
        left_by_col="_norm_dest",
        right_by_col="_norm_origin",
        rename_map={"cum_n": "_dd_n_t", "cum_delay": "_dd_d_t"},
    )
    dest_dep_2 = _asof_prefix_lookup(
        q,
        index.airport_dep_prefix,
        left_ts_col="_cutoff_m2h",
        right_ts_col="dep_act_utc",
        left_by_col="_norm_dest",
        right_by_col="_norm_origin",
        rename_map={"cum_n": "_dd_n_2", "cum_delay": "_dd_d_2"},
    )

    al_dep_t = _asof_prefix_lookup(
        q,
        index.airline_dep_prefix,
        left_ts_col="_cutoff_utc",
        right_ts_col="dep_act_utc",
        left_by_col="_norm_airline",
        right_by_col="_norm_airline",
        rename_map={"cum_n": "_ald_n_t", "cum_delay": "_ald_d_t"},
    )
    al_dep_2 = _asof_prefix_lookup(
        q,
        index.airline_dep_prefix,
        left_ts_col="_cutoff_m2h",
        right_ts_col="dep_act_utc",
        left_by_col="_norm_airline",
        right_by_col="_norm_airline",
        rename_map={"cum_n": "_ald_n_2", "cum_delay": "_ald_d_2"},
    )

    # ---- Arrival stream prefix lookups ----
    sys_arr_t = _asof_prefix_lookup(
        q,
        index.system_arr_prefix,
        left_ts_col="_cutoff_utc",
        right_ts_col="arr_act_utc",
        left_by_col=None,
        right_by_col=None,
        rename_map={"cum_n": "_sa_n_t", "cum_sev60": "_sa_60_t", "_bucket_n": "_sa_bn_t"},
        extra_ts_renames={"arr_act_utc": "_sa_ts_t", "_prev_ts_utc": "_sa_prev_t"},
    )
    sys_arr_2 = _asof_prefix_lookup(
        q,
        index.system_arr_prefix,
        left_ts_col="_cutoff_m2h",
        right_ts_col="arr_act_utc",
        left_by_col=None,
        right_by_col=None,
        rename_map={"cum_n": "_sa_n_2", "cum_sev60": "_sa_60_2"},
    )

    orig_arr_t = _asof_prefix_lookup(
        q,
        index.airport_arr_prefix,
        left_ts_col="_cutoff_utc",
        right_ts_col="arr_act_utc",
        left_by_col="_norm_origin",
        right_by_col="_norm_dest",
        rename_map={"cum_n": "_oa_n_t", "cum_delay": "_oa_d_t", "cum_sev60": "_oa_60_t"},
    )
    orig_arr_2 = _asof_prefix_lookup(
        q,
        index.airport_arr_prefix,
        left_ts_col="_cutoff_m2h",
        right_ts_col="arr_act_utc",
        left_by_col="_norm_origin",
        right_by_col="_norm_dest",
        rename_map={"cum_n": "_oa_n_2", "cum_delay": "_oa_d_2", "cum_sev60": "_oa_60_2"},
    )
    orig_arr_4 = _asof_prefix_lookup(
        q,
        index.airport_arr_prefix,
        left_ts_col="_cutoff_m4h",
        right_ts_col="arr_act_utc",
        left_by_col="_norm_origin",
        right_by_col="_norm_dest",
        rename_map={"cum_n": "_oa_n_4", "cum_delay": "_oa_d_4"},
    )

    aoa_t = _asof_prefix_lookup(
        q,
        index.airline_airport_arr_prefix,
        left_ts_col="_cutoff_utc",
        right_ts_col="arr_act_utc",
        left_by_col="_airline_orig_key",
        right_by_col="_airline_dest_key",
        rename_map={"cum_n": "_aoa_n_t", "cum_delay": "_aoa_d_t", "cum_sev60": "_aoa_60_t"},
    )
    aoa_3 = _asof_prefix_lookup(
        q,
        index.airline_airport_arr_prefix,
        left_ts_col="_cutoff_m3h",
        right_ts_col="arr_act_utc",
        left_by_col="_airline_orig_key",
        right_by_col="_airline_dest_key",
        rename_map={"cum_n": "_aoa_n_3", "cum_delay": "_aoa_d_3", "cum_sev60": "_aoa_60_3"},
    )

    dest_arr_t = _asof_prefix_lookup(
        q,
        index.airport_arr_prefix,
        left_ts_col="_cutoff_utc",
        right_ts_col="arr_act_utc",
        left_by_col="_norm_dest",
        right_by_col="_norm_dest",
        rename_map={"cum_n": "_da_n_t", "cum_delay": "_da_d_t", "cum_sev60": "_da_60_t"},
    )
    dest_arr_2 = _asof_prefix_lookup(
        q,
        index.airport_arr_prefix,
        left_ts_col="_cutoff_m2h",
        right_ts_col="arr_act_utc",
        left_by_col="_norm_dest",
        right_by_col="_norm_dest",
        rename_map={"cum_n": "_da_n_2", "cum_delay": "_da_d_2", "cum_sev60": "_da_60_2"},
    )

    al_arr_t = _asof_prefix_lookup(
        q,
        index.airline_arr_prefix,
        left_ts_col="_cutoff_utc",
        right_ts_col="arr_act_utc",
        left_by_col="_norm_airline",
        right_by_col="_norm_airline",
        rename_map={"cum_n": "_ala_n_t", "cum_sev60": "_ala_60_t"},
    )
    al_arr_3 = _asof_prefix_lookup(
        q,
        index.airline_arr_prefix,
        left_ts_col="_cutoff_m3h",
        right_ts_col="arr_act_utc",
        left_by_col="_norm_airline",
        right_by_col="_norm_airline",
        rename_map={"cum_n": "_ala_n_3", "cum_sev60": "_ala_60_3"},
    )

    combined = q
    for part in (
        sys_dep_t,
        sys_dep_2,
        orig_dep_t,
        orig_dep_2,
        orig_dep_4,
        dest_dep_t,
        dest_dep_2,
        al_dep_t,
        al_dep_2,
        sys_arr_t,
        sys_arr_2,
        orig_arr_t,
        orig_arr_2,
        orig_arr_4,
        aoa_t,
        aoa_3,
        dest_arr_t,
        dest_arr_2,
        al_arr_t,
        al_arr_3,
    ):
        combined = combined.join(part, on="_row_idx", how="left")

    combined = combined.join(index.self_dep_lookup, on="flight_key", how="left").join(
        index.self_arr_lookup,
        on="flight_key",
        how="left",
    )

    # Exact half-open window self-exclusion predicates.
    dep_le = pl.col("_self_dep_ts").is_not_null() & (
        pl.col("_self_dep_ts") <= pl.col("_cutoff_utc")
    )
    hit_dep_2 = dep_le & (pl.col("_self_dep_ts") > pl.col("_cutoff_m2h"))
    hit_dep_4 = dep_le & (pl.col("_self_dep_ts") > pl.col("_cutoff_m4h"))

    arr_le = pl.col("_self_arr_ts").is_not_null() & (
        pl.col("_self_arr_ts") <= pl.col("_cutoff_utc")
    )
    hit_arr_2 = arr_le & (pl.col("_self_arr_ts") > pl.col("_cutoff_m2h"))
    hit_arr_3 = arr_le & (pl.col("_self_arr_ts") > pl.col("_cutoff_m3h"))
    hit_arr_4 = arr_le & (pl.col("_self_arr_ts") > pl.col("_cutoff_m4h"))

    s_ddel = pl.col("_self_dep_delay").fill_null(0.0)
    s_d15 = pl.col("_self_dep_del15").fill_null(0)
    s_d60 = pl.col("_self_dep_sev60").fill_null(0)
    s_adel = pl.col("_self_arr_delay").fill_null(0.0)
    s_a60 = pl.col("_self_arr_sev60").fill_null(0)

    def _sub_i(expr: pl.Expr, cond: pl.Expr, val: pl.Expr | int) -> pl.Expr:
        delta = pl.lit(val, dtype=pl.Int64) if isinstance(val, int) else val
        return expr - pl.when(cond).then(delta).otherwise(pl.lit(0, dtype=pl.Int64))

    def _sub_f(expr: pl.Expr, cond: pl.Expr, val: pl.Expr) -> pl.Expr:
        return expr - pl.when(cond).then(val).otherwise(pl.lit(0.0, dtype=pl.Float64))

    def _mean_expr(sum_col: str, cnt_col: str) -> pl.Expr:
        return (
            pl.when(pl.col(cnt_col) > 0)
            .then(pl.col(sum_col) / pl.col(cnt_col).cast(pl.Float64))
            .otherwise(pl.lit(None, dtype=pl.Float64))
        )

    def _rate_expr(num_col: str, cnt_col: str) -> pl.Expr:
        return (
            pl.when(pl.col(cnt_col) > 0)
            .then(
                (pl.col(num_col).cast(pl.Float64) / pl.col(cnt_col).cast(pl.Float64)).clip(0.0, 1.0)
            )
            .otherwise(pl.lit(None, dtype=pl.Float64))
        )

    same_dep_orig = pl.col("_self_dep_origin") == pl.col("_norm_origin")
    same_dep_dest = pl.col("_self_dep_origin") == pl.col("_norm_dest")
    same_dep_al = pl.col("_self_dep_airline") == pl.col("_norm_airline")
    same_arr_orig = pl.col("_self_arr_dest") == pl.col("_norm_origin")
    same_arr_dest = pl.col("_self_arr_dest") == pl.col("_norm_dest")
    same_arr_al = pl.col("_self_arr_airline") == pl.col("_norm_airline")
    same_arr_aoa = pl.col("_self_arr_airline_dest") == pl.col("_airline_orig_key")

    # Resolve exact non-self maximum timestamps inside (cutoff - 4h, cutoff].
    cand_max_dep = (
        pl.when(
            pl.col("_sd_ts_t").is_not_null()
            & pl.col("_self_dep_ts").is_not_null()
            & (pl.col("_self_dep_ts") == pl.col("_sd_ts_t"))
            & (pl.col("_sd_bn_t") == 1)
        )
        .then(pl.col("_sd_prev_t"))
        .otherwise(pl.col("_sd_ts_t"))
    )
    cand_max_arr = (
        pl.when(
            pl.col("_sa_ts_t").is_not_null()
            & pl.col("_self_arr_ts").is_not_null()
            & (pl.col("_self_arr_ts") == pl.col("_sa_ts_t"))
            & (pl.col("_sa_bn_t") == 1)
        )
        .then(pl.col("_sa_prev_t"))
        .otherwise(pl.col("_sa_ts_t"))
    )

    acc = combined.with_columns(
        # Channel A
        _sub_i(pl.col("_od_n_t") - pl.col("_od_n_2"), hit_dep_2 & same_dep_orig, 1).alias(
            "orig_dep_count_2h"
        ),
        _sub_f(pl.col("_od_d_t") - pl.col("_od_d_2"), hit_dep_2 & same_dep_orig, s_ddel).alias(
            "_od_del2"
        ),
        _sub_i(pl.col("_od_15_t") - pl.col("_od_15_2"), hit_dep_2 & same_dep_orig, s_d15).alias(
            "_od_15_2_adj"
        ),
        _sub_i(pl.col("_od_60_t") - pl.col("_od_60_2"), hit_dep_2 & same_dep_orig, s_d60).alias(
            "_od_60_2_adj"
        ),
        _sub_i(pl.col("_od_n_t") - pl.col("_od_n_4"), hit_dep_4 & same_dep_orig, 1).alias("_od_n4"),
        _sub_f(pl.col("_od_d_t") - pl.col("_od_d_4"), hit_dep_4 & same_dep_orig, s_ddel).alias(
            "_od_del4"
        ),
        # Channel B
        _sub_i(pl.col("_oa_n_t") - pl.col("_oa_n_2"), hit_arr_2 & same_arr_orig, 1).alias(
            "orig_arr_count_2h"
        ),
        _sub_f(pl.col("_oa_d_t") - pl.col("_oa_d_2"), hit_arr_2 & same_arr_orig, s_adel).alias(
            "_oa_del2"
        ),
        _sub_i(pl.col("_oa_60_t") - pl.col("_oa_60_2"), hit_arr_2 & same_arr_orig, s_a60).alias(
            "_oa_60_2_adj"
        ),
        _sub_i(pl.col("_oa_n_t") - pl.col("_oa_n_4"), hit_arr_4 & same_arr_orig, 1).alias("_oa_n4"),
        _sub_f(pl.col("_oa_d_t") - pl.col("_oa_d_4"), hit_arr_4 & same_arr_orig, s_adel).alias(
            "_oa_del4"
        ),
        # Channel C
        _sub_i(pl.col("_aoa_n_t") - pl.col("_aoa_n_3"), hit_arr_3 & same_arr_aoa, 1).alias(
            "airline_orig_arr_count_3h"
        ),
        _sub_f(pl.col("_aoa_d_t") - pl.col("_aoa_d_3"), hit_arr_3 & same_arr_aoa, s_adel).alias(
            "_aoa_del3"
        ),
        _sub_i(pl.col("_aoa_60_t") - pl.col("_aoa_60_3"), hit_arr_3 & same_arr_aoa, s_a60).alias(
            "_aoa_60_3_adj"
        ),
        # Channel D
        _sub_i(pl.col("_da_n_t") - pl.col("_da_n_2"), hit_arr_2 & same_arr_dest, 1).alias(
            "dest_arr_count_2h"
        ),
        _sub_f(pl.col("_da_d_t") - pl.col("_da_d_2"), hit_arr_2 & same_arr_dest, s_adel).alias(
            "_da_del2"
        ),
        _sub_i(pl.col("_da_60_t") - pl.col("_da_60_2"), hit_arr_2 & same_arr_dest, s_a60).alias(
            "_da_60_2_adj"
        ),
        _sub_i(pl.col("_dd_n_t") - pl.col("_dd_n_2"), hit_dep_2 & same_dep_dest, 1).alias("_dd_n2"),
        _sub_f(pl.col("_dd_d_t") - pl.col("_dd_d_2"), hit_dep_2 & same_dep_dest, s_ddel).alias(
            "_dd_del2"
        ),
        # Channel E
        _sub_i(pl.col("_ald_n_t") - pl.col("_ald_n_2"), hit_dep_2 & same_dep_al, 1).alias(
            "_ald_n2"
        ),
        _sub_f(pl.col("_ald_d_t") - pl.col("_ald_d_2"), hit_dep_2 & same_dep_al, s_ddel).alias(
            "_ald_del2"
        ),
        _sub_i(pl.col("_ala_n_t") - pl.col("_ala_n_3"), hit_arr_3 & same_arr_al, 1).alias(
            "_ala_n3"
        ),
        _sub_i(pl.col("_ala_60_t") - pl.col("_ala_60_3"), hit_arr_3 & same_arr_al, s_a60).alias(
            "_ala_60_3_adj"
        ),
        _sub_i(pl.col("_sd_n_t") - pl.col("_sd_n_2"), hit_dep_2, 1).alias("_sysd_n2"),
        _sub_f(pl.col("_sd_d_t") - pl.col("_sd_d_2"), hit_dep_2, s_ddel).alias("_sysd_del2"),
        _sub_i(pl.col("_sa_n_t") - pl.col("_sa_n_2"), hit_arr_2, 1).alias("_sysa_n2"),
        _sub_i(pl.col("_sa_60_t") - pl.col("_sa_60_2"), hit_arr_2, s_a60).alias("_sysa_60_2_adj"),
        # Observation timestamps
        pl.when(cand_max_dep.is_not_null() & (cand_max_dep > pl.col("_cutoff_m4h")))
        .then(cand_max_dep)
        .otherwise(pl.lit(None, dtype=pl.Datetime("us", "UTC")))
        .alias("_max_network_dep_act_utc"),
        pl.when(cand_max_arr.is_not_null() & (cand_max_arr > pl.col("_cutoff_m4h")))
        .then(cand_max_arr)
        .otherwise(pl.lit(None, dtype=pl.Datetime("us", "UTC")))
        .alias("_max_network_arr_act_utc"),
    )

    scored = acc.with_columns(
        _mean_expr("_od_del2", "orig_dep_count_2h").alias("orig_dep_mean_delay_2h"),
        _rate_expr("_od_15_2_adj", "orig_dep_count_2h").alias("orig_dep_del15_rate_2h"),
        _rate_expr("_od_60_2_adj", "orig_dep_count_2h").alias("orig_dep_sev60_rate_2h"),
        _mean_expr("_od_del4", "_od_n4").alias("orig_dep_mean_delay_4h"),
        _mean_expr("_oa_del2", "orig_arr_count_2h").alias("orig_arr_mean_delay_2h"),
        _rate_expr("_oa_60_2_adj", "orig_arr_count_2h").alias("orig_arr_sev60_rate_2h"),
        _mean_expr("_oa_del4", "_oa_n4").alias("orig_arr_mean_delay_4h"),
        _mean_expr("_aoa_del3", "airline_orig_arr_count_3h").alias(
            "airline_orig_arr_mean_delay_3h"
        ),
        _rate_expr("_aoa_60_3_adj", "airline_orig_arr_count_3h").alias(
            "airline_orig_arr_sev60_rate_3h"
        ),
        _mean_expr("_da_del2", "dest_arr_count_2h").alias("dest_arr_mean_delay_2h"),
        _rate_expr("_da_60_2_adj", "dest_arr_count_2h").alias("dest_arr_sev60_rate_2h"),
        _mean_expr("_dd_del2", "_dd_n2").alias("dest_dep_mean_delay_2h"),
        _mean_expr("_ald_del2", "_ald_n2").alias("airline_dep_mean_delay_2h"),
        _rate_expr("_ala_60_3_adj", "_ala_n3").alias("airline_arr_sev60_rate_3h"),
        _mean_expr("_sysd_del2", "_sysd_n2").alias("system_dep_mean_delay_2h"),
        _rate_expr("_sysa_60_2_adj", "_sysa_n2").alias("system_arr_sev60_rate_2h"),
    )

    return scored.sort("_row_idx").select(
        [
            "flight_key",
            *NETWORK_CASCADE_OUTPUT_COLUMNS,
            *NETWORK_OBSERVATION_TIMESTAMP_COLUMNS,
        ]
    )


def validate_network_cascade_features(
    df: pl.DataFrame,
    *,
    expect_flight_key: bool = True,
) -> None:
    """Assert schema parity, zero leaks, finiteness, bounds, and count-null coherence.

    Explicitly rejects internal observation timestamp helper columns
    (:data:`NETWORK_OBSERVATION_TIMESTAMP_COLUMNS`) if passed as model features.
    """
    forbidden_found = tuple(
        sorted(col for col in df.columns if col.lower() in FORBIDDEN_POST_CUTOFF_FEATURE_NAMES)
    )
    if forbidden_found:
        raise PostCutoffFeatureError(forbidden_found)

    helper_found = tuple(col for col in NETWORK_OBSERVATION_TIMESTAMP_COLUMNS if col in df.columns)
    if helper_found:
        raise InvalidSnapshotError(
            "Network observation timestamp helper column(s) cannot be passed as model features: "
            f"{', '.join(helper_found)}."
        )

    expected_cols = (
        ("flight_key", *NETWORK_CASCADE_OUTPUT_COLUMNS)
        if expect_flight_key
        else NETWORK_CASCADE_OUTPUT_COLUMNS
    )
    if tuple(df.columns) != expected_cols:
        raise InvalidSnapshotError(
            f"Network-cascade feature schema mismatch: expected {expected_cols}, "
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
                        f"Network-cascade float feature {col_name!r} contains non-finite "
                        f"value(s): value={val!r}."
                    )
        for count_col in NETWORK_CASCADE_COUNT_COLUMNS:
            cval = row[count_col]
            if cval is None or cval < 0:
                raise InvalidSnapshotError(
                    f"Network-cascade count column {count_col!r} has invalid entries: "
                    f"value={cval!r}."
                )
        for rate_col in NETWORK_CASCADE_RATE_COLUMNS:
            rval = row[rate_col]
            if rval is not None and (rval < 0.0 or rval > 1.0):
                raise InvalidSnapshotError(
                    f"Network-cascade rate column {rate_col!r} has 1 value(s) outside [0.0, 1.0]."
                )
        for count_col, derived_cols in _COUNT_DERIVED_PAIRS:
            cval = row[count_col]
            for derived in derived_cols:
                if cval == 0 and row[derived] is not None:
                    raise InvalidSnapshotError(
                        f"Network feature {derived!r} has 1 non-null value(s) "
                        f"when {count_col!r} == 0."
                    )
                if cval > 0 and row[derived] is None:
                    raise InvalidSnapshotError(
                        f"Network feature {derived!r} has 1 null value(s) when {count_col!r} > 0."
                    )
        return

    for col_name, dtype in df.schema.items():
        if dtype in (pl.Float32, pl.Float64):
            nan_count = int(df[col_name].is_nan().fill_null(False).sum())
            inf_count = int(df[col_name].is_infinite().fill_null(False).sum())
            if nan_count > 0 or inf_count > 0:
                raise InvalidSnapshotError(
                    f"Network-cascade float feature {col_name!r} contains non-finite value(s): "
                    f"nan_count={nan_count}, inf_count={inf_count}."
                )

    for count_col in NETWORK_CASCADE_COUNT_COLUMNS:
        nulls = df[count_col].null_count()
        negatives = df.filter(pl.col(count_col) < 0).height
        if nulls > 0 or negatives > 0:
            raise InvalidSnapshotError(
                f"Network-cascade count column {count_col!r} has invalid entries: "
                f"nulls={nulls}, negatives={negatives}."
            )

    for rate_col in NETWORK_CASCADE_RATE_COLUMNS:
        out_of_bounds = df.filter(
            pl.col(rate_col).is_not_null() & ((pl.col(rate_col) < 0.0) | (pl.col(rate_col) > 1.0))
        ).height
        if out_of_bounds > 0:
            raise InvalidSnapshotError(
                f"Network-cascade rate column {rate_col!r} has {out_of_bounds} "
                "value(s) outside [0.0, 1.0]."
            )

    for count_col, derived_cols in _COUNT_DERIVED_PAIRS:
        zero_rows = df.filter(pl.col(count_col) == 0)
        pos_rows = df.filter(pl.col(count_col) > 0)
        for derived in derived_cols:
            if zero_rows.height > 0:
                non_null_on_zero = zero_rows.height - zero_rows[derived].null_count()
                if non_null_on_zero > 0:
                    raise InvalidSnapshotError(
                        f"Network feature {derived!r} has {non_null_on_zero} non-null value(s) "
                        f"when {count_col!r} == 0."
                    )
            if pos_rows.height > 0:
                null_on_pos = pos_rows[derived].null_count()
                if null_on_pos > 0:
                    raise InvalidSnapshotError(
                        f"Network feature {derived!r} has {null_on_pos} null value(s) "
                        f"when {count_col!r} > 0."
                    )


def query_network_cascade_features(
    targets: pl.DataFrame,
    index: NetworkCascadeIndex,
    *,
    aerodromes_df: pl.DataFrame | None = None,
    include_observation_timestamps: bool = False,
    _execution_path: Literal["auto", "fast", "batch"] = "auto",
) -> pl.DataFrame:
    """Query causal T-2 h network-cascade features strictly from actual timestamps.

    Args:
        targets: Target flight table carrying ``flight_key``, ``airline_icao``,
            ``origin_icao``, ``dest_icao``, and ``dep_sched_utc`` (UTC).
        index: Prebuilt :class:`NetworkCascadeIndex`.
        aerodromes_df: Optional override aerodromes table for canonical ICAO
            resolution (defaults to ``index.code_to_canonical``).
        include_observation_timestamps: When ``True``, appends internal audit
            columns :data:`NETWORK_OBSERVATION_TIMESTAMP_COLUMNS`
            (``_max_network_dep_act_utc``, ``_max_network_arr_act_utc``) for
            constructing :class:`flight_ml.domain.ContextSnapshot` observations.
            These helper columns are rejected by
            :func:`validate_network_cascade_features`.

    Returns:
        DataFrame preserving exact caller row order.
    """
    required_cols = ("flight_key", "airline_icao", "origin_icao", "dest_icao", "dep_sched_utc")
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

    cutoff_us = _timedelta_to_us(CAUSAL_CUTOFF_HORIZON)
    w2_us = _timedelta_to_us(NETWORK_WINDOW_2H)
    w3_us = _timedelta_to_us(NETWORK_WINDOW_3H)
    w4_us = _timedelta_to_us(NETWORK_WINDOW_4H)

    use_fast = _execution_path == "fast" or (
        _execution_path == "auto" and targets.height <= _FAST_PATH_MAX_ROWS
    )

    if use_fast:
        # Avoid Polars replace_strict dict-hashing overhead on 1..64 row serving calls.
        flight_keys = [str(v) for v in targets["flight_key"].cast(pl.String).to_list()]
        airlines = [str(v).strip().upper() for v in targets["airline_icao"].to_list()]
        origins = [
            code_map.get(norm, norm)
            for norm in (str(v).strip().upper() for v in targets["origin_icao"].to_list())
        ]
        dests = [
            code_map.get(norm, norm)
            for norm in (str(v).strip().upper() for v in targets["dest_icao"].to_list())
        ]
        airline_orig_keys = [f"{a}|{o}" for a, o in zip(airlines, origins, strict=True)]
        cutoff_series = targets["dep_sched_utc"].cast(pl.Datetime("us", "UTC")) - timedelta(
            microseconds=cutoff_us
        )
        cutoffs_us = [int(v) for v in cutoff_series.to_physical().to_list()]
        full_result = _query_network_fast(
            flight_keys,
            origins,
            dests,
            airlines,
            airline_orig_keys,
            cutoffs_us,
            index,
        )
    else:
        q = (
            _canonicalize_identities(
                targets.select(list(required_cols)).with_row_index("_row_idx"),
                code_map,
            )
            .with_columns(
                pl.col("flight_key").cast(pl.String).alias("flight_key"),
                pl.concat_str(["_norm_airline", "_norm_origin"], separator="|").alias(
                    "_airline_orig_key"
                ),
                (
                    pl.col("dep_sched_utc").cast(pl.Datetime("us", "UTC"))
                    - pl.duration(microseconds=cutoff_us)
                ).alias("_cutoff_utc"),
            )
            .with_columns(
                (pl.col("_cutoff_utc") - pl.duration(microseconds=w2_us)).alias("_cutoff_m2h"),
                (pl.col("_cutoff_utc") - pl.duration(microseconds=w3_us)).alias("_cutoff_m3h"),
                (pl.col("_cutoff_utc") - pl.duration(microseconds=w4_us)).alias("_cutoff_m4h"),
            )
        )
        cutoff_series = q["_cutoff_utc"]
        full_result = _query_network_batch(q, index)

    # Defensive post-query causal timestamp assertions.
    _assert_causal_network_timestamps(
        cutoff_series,
        full_result["_max_network_dep_act_utc"],
        source_label="network_departure",
    )
    _assert_causal_network_timestamps(
        cutoff_series,
        full_result["_max_network_arr_act_utc"],
        source_label="network_arrival",
    )

    feature_only = full_result.select(["flight_key", *NETWORK_CASCADE_OUTPUT_COLUMNS]).rechunk()
    validate_network_cascade_features(feature_only, expect_flight_key=True)

    if include_observation_timestamps:
        return full_result.select(
            [
                "flight_key",
                *NETWORK_CASCADE_OUTPUT_COLUMNS,
                *NETWORK_OBSERVATION_TIMESTAMP_COLUMNS,
            ]
        ).rechunk()
    return feature_only


def build_network_cascade_features(
    targets: pl.DataFrame,
    *,
    history_clean: pl.DataFrame,
    aerodromes_df: pl.DataFrame | None = None,
    include_observation_timestamps: bool = False,
) -> pl.DataFrame:
    """Convenience wrapper building :class:`NetworkCascadeIndex` and querying ``targets``."""
    index = build_network_cascade_index(history_clean, aerodromes_df=aerodromes_df)
    return query_network_cascade_features(
        targets,
        index,
        aerodromes_df=aerodromes_df,
        include_observation_timestamps=include_observation_timestamps,
    )
