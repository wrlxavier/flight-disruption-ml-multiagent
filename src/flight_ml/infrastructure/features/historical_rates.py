"""Two-stage causal point-in-time historical delay and cancellation rate engine.

Structured around two explicit stages so offline batch pipelines and low-latency
single-flight serving (``M2-02``, ``< 25 ms`` P95 SLO) execute the exact same
point-in-time lookup without recomputing cumulative prefix tables per request:

1. :func:`build_historical_rate_index` — validates unique ``flight_key`` rows,
   canonicalizes route/airline identifiers, collapses simultaneous completion
   timestamp ties via ``group_by([*group_cols, completed_utc])``, and
   precomputes sorted cumulative prefix-sum tables for:
   - Operated clean flight delay completions (``completed_utc = arr_act_utc``),
   - Scheduled cancellation completions
     (``sched_completed_utc = max(dep_sched_utc, arr_sched_utc)``).

2. :func:`query_historical_rates` — evaluates exact point-in-time cumulative and
   rolling ``(t - W, t]`` counts/sums via backward ``join_asof``
   (``allow_exact_matches=True``) at:
   - ``t_delay = dep_sched_utc - 2 h - history_lag``
   - ``t_cancel = dep_sched_utc - 2 h - max(history_lag, min_cancel_buffer)``
     (defaulting ``min_cancel_buffer = 48 h`` so unresolved same-day flights or
     late gate cancellations never leak into ``vra_scheduled`` rates at ``0 d``
     lag),
   applies an exact self-exclusion guard across global, route, and airline
   expanding and rolling accumulators, and computes stationary 30-day counts
   plus Empirical-Bayes smoothed rates/means.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from types import MappingProxyType
from typing import Literal

import polars as pl

from flight_ml.domain import (
    CANCELLATION_RESOLUTION_BUFFER,
    CAUSAL_CUTOFF_HORIZON,
    DELAY_15_THRESHOLD_MIN,
    LIVE_FEED_LAG,
    SEVERE_DELAY_60_THRESHOLD_MIN,
    InvalidTimestampError,
    validate_history_lag,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import build_aerodrome_code_lookup
from flight_ml.infrastructure.features.math_helpers import (
    AIRLINE_7D_SMOOTHING_WEIGHT,
    AIRLINE_SMOOTHING_WEIGHT,
    ROUTE_SMOOTHING_WEIGHT,
    SYSTEM_COLD_START_NEUTRAL_MEAN_DELAY_MIN,
    SYSTEM_COLD_START_NEUTRAL_RATE,
    compute_smoothed_mean_scalar,
    compute_smoothed_rate_scalar,
    validate_smoothing_weight,
)

_FAST_PATH_MAX_ROWS: int = 64
_US_PER_DAY: int = 86_400_000_000
_WINDOW_30D_US: int = 30 * _US_PER_DAY
_WINDOW_7D_US: int = 7 * _US_PER_DAY

HISTORICAL_RATE_OUTPUT_COLUMNS: tuple[str, ...] = (
    "route_clean_count_30d",
    "airline_clean_count_30d",
    "route_sev60_rate_expanding",
    "route_sev60_rate_30d",
    "route_del15_rate_30d",
    "route_mean_arr_delay_30d",
    "airline_sev60_rate_expanding",
    "airline_sev60_rate_30d",
    "airline_sev60_rate_7d",
    "route_cancel_rate_expanding",
    "route_cancel_rate_30d",
    "airline_cancel_rate_expanding",
    "airline_cancel_rate_30d",
)

_EMPTY_HISTORICAL_RATE_SCHEMA: pl.Schema = pl.Schema(
    {
        "flight_key": pl.String,
        "route_clean_count_30d": pl.Int64,
        "airline_clean_count_30d": pl.Int64,
        "route_sev60_rate_expanding": pl.Float64,
        "route_sev60_rate_30d": pl.Float64,
        "route_del15_rate_30d": pl.Float64,
        "route_mean_arr_delay_30d": pl.Float64,
        "airline_sev60_rate_expanding": pl.Float64,
        "airline_sev60_rate_30d": pl.Float64,
        "airline_sev60_rate_7d": pl.Float64,
        "route_cancel_rate_expanding": pl.Float64,
        "route_cancel_rate_30d": pl.Float64,
        "airline_cancel_rate_expanding": pl.Float64,
        "airline_cancel_rate_30d": pl.Float64,
    }
)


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
            "history tables must be deduplicated before building HistoricalRateIndex."
        )


def _build_canonical_code_map(aerodromes_df: pl.DataFrame | None) -> dict[str, str]:
    if aerodromes_df is None:
        return {}
    lookup = build_aerodrome_code_lookup(aerodromes_df)
    return {code: match.canonical_icao for code, match in lookup.items()}


def _canonicalize_route_and_airline(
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
    ).with_columns(
        pl.concat_str(["_norm_origin", "_norm_dest"], separator="-").alias("_route_key"),
    )


def _timedelta_to_us(delta: timedelta) -> int:
    return delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds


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
class HistoricalRateIndex:
    """Immutable pre-aggregated prefix-sum index for batch and low-latency serving."""

    code_to_canonical: Mapping[str, str]
    global_clean_prefix: pl.DataFrame
    global_clean_ts_us: pl.Series
    route_clean_prefix: pl.DataFrame
    route_clean_ts_us: pl.Series
    route_clean_slices: Mapping[str, tuple[int, int]]
    airline_clean_prefix: pl.DataFrame
    airline_clean_ts_us: pl.Series
    airline_clean_slices: Mapping[str, tuple[int, int]]
    self_clean_lookup: pl.DataFrame
    self_clean_ts_us: pl.Series
    global_sched_prefix: pl.DataFrame
    global_sched_ts_us: pl.Series
    route_sched_prefix: pl.DataFrame
    route_sched_ts_us: pl.Series
    route_sched_slices: Mapping[str, tuple[int, int]]
    airline_sched_prefix: pl.DataFrame
    airline_sched_ts_us: pl.Series
    airline_sched_slices: Mapping[str, tuple[int, int]]
    self_sched_lookup: pl.DataFrame
    self_sched_ts_us: pl.Series
    clean_event_count: int
    scheduled_event_count: int


def build_historical_rate_index(
    history_clean: pl.DataFrame,
    history_scheduled: pl.DataFrame,
    *,
    aerodromes_df: pl.DataFrame | None = None,
) -> HistoricalRateIndex:
    """Precompute tie-collapsed cumulative prefix tables for delay and cancellation streams.

    Args:
        history_clean: Sanitized operated flight table (``vra_clean`` schema)
            carrying ``flight_key``, ``airline_icao``, ``origin_icao``,
            ``dest_icao``, ``arr_act_utc``, and ``arr_delay_min``.
        history_scheduled: Sanitized scheduled flight table (``vra_scheduled``
            schema) carrying ``flight_key``, ``airline_icao``, ``origin_icao``,
            ``dest_icao``, ``dep_sched_utc``, ``arr_sched_utc``, and
            ``is_cancelled``.
        aerodromes_df: Optional Brazilian aerodromes table used to resolve
            ``origin_icao``/``dest_icao`` to ``canonical_icao``.

    Returns:
        :class:`HistoricalRateIndex` ready for repeated O(M log N) queries.
    """
    clean_required = (
        "flight_key",
        "airline_icao",
        "origin_icao",
        "dest_icao",
        "arr_act_utc",
        "arr_delay_min",
    )
    missing_clean = [c for c in clean_required if c not in history_clean.columns]
    if missing_clean:
        raise ValueError(f"history_clean is missing required column(s): {', '.join(missing_clean)}")

    sched_required = (
        "flight_key",
        "airline_icao",
        "origin_icao",
        "dest_icao",
        "dep_sched_utc",
        "arr_sched_utc",
        "is_cancelled",
    )
    missing_sched = [c for c in sched_required if c not in history_scheduled.columns]
    if missing_sched:
        raise ValueError(
            f"history_scheduled is missing required column(s): {', '.join(missing_sched)}"
        )

    _assert_unique_non_null_flight_key(history_clean, table_label="history_clean")
    _assert_unique_non_null_flight_key(history_scheduled, table_label="history_scheduled")
    _require_utc_column(history_clean, "arr_act_utc", table_label="history_clean")
    _require_utc_column(history_scheduled, "dep_sched_utc", table_label="history_scheduled")
    _require_utc_column(history_scheduled, "arr_sched_utc", table_label="history_scheduled")

    if history_clean["arr_delay_min"].null_count() > 0:
        raise ValueError("history_clean['arr_delay_min'] must not contain null values.")
    if history_scheduled["is_cancelled"].null_count() > 0:
        raise ValueError("history_scheduled['is_cancelled'] must not contain null values.")

    code_map = _build_canonical_code_map(aerodromes_df)

    # 1. Operated delay completion stream (completed_utc = arr_act_utc).
    clean_events = (
        _canonicalize_route_and_airline(
            history_clean.select(list(clean_required)),
            code_map,
        )
        .with_columns(
            pl.col("flight_key").cast(pl.String).alias("flight_key"),
            pl.col("arr_act_utc").cast(pl.Datetime("us", "UTC")).alias("completed_utc"),
            (pl.col("arr_delay_min").cast(pl.Float64) > float(SEVERE_DELAY_60_THRESHOLD_MIN))
            .cast(pl.Int64)
            .alias("_y_sev60"),
            (pl.col("arr_delay_min").cast(pl.Float64) > float(DELAY_15_THRESHOLD_MIN))
            .cast(pl.Int64)
            .alias("_y_del15"),
            pl.col("arr_delay_min").cast(pl.Float64).alias("_arr_delay_f64"),
        )
        .select(
            [
                "flight_key",
                "_route_key",
                "_norm_airline",
                "completed_utc",
                "_y_sev60",
                "_y_del15",
                "_arr_delay_f64",
            ]
        )
    )

    global_clean_prefix = (
        clean_events.group_by("completed_utc")
        .agg(
            pl.len().cast(pl.Int64).alias("_b_n"),
            pl.col("_y_sev60").sum().cast(pl.Int64).alias("_b_sev60"),
            pl.col("_y_del15").sum().cast(pl.Int64).alias("_b_del15"),
            pl.col("_arr_delay_f64").sum().cast(pl.Float64).alias("_b_delay"),
        )
        .sort("completed_utc")
        .select(
            "completed_utc",
            pl.col("_b_n").cum_sum().alias("cum_n"),
            pl.col("_b_sev60").cum_sum().alias("cum_sev60"),
            pl.col("_b_del15").cum_sum().alias("cum_del15"),
            pl.col("_b_delay").cum_sum().alias("cum_delay"),
        )
        .rechunk()
    )

    route_clean_prefix = (
        clean_events.group_by(["_route_key", "completed_utc"])
        .agg(
            pl.len().cast(pl.Int64).alias("_b_n"),
            pl.col("_y_sev60").sum().cast(pl.Int64).alias("_b_sev60"),
            pl.col("_y_del15").sum().cast(pl.Int64).alias("_b_del15"),
            pl.col("_arr_delay_f64").sum().cast(pl.Float64).alias("_b_delay"),
        )
        .sort(["_route_key", "completed_utc"])
        .select(
            "_route_key",
            "completed_utc",
            pl.col("_b_n").cum_sum().over("_route_key").alias("cum_n"),
            pl.col("_b_sev60").cum_sum().over("_route_key").alias("cum_sev60"),
            pl.col("_b_del15").cum_sum().over("_route_key").alias("cum_del15"),
            pl.col("_b_delay").cum_sum().over("_route_key").alias("cum_delay"),
        )
        .rechunk()
    )

    airline_clean_prefix = (
        clean_events.group_by(["_norm_airline", "completed_utc"])
        .agg(
            pl.len().cast(pl.Int64).alias("_b_n"),
            pl.col("_y_sev60").sum().cast(pl.Int64).alias("_b_sev60"),
        )
        .sort(["_norm_airline", "completed_utc"])
        .select(
            "_norm_airline",
            "completed_utc",
            pl.col("_b_n").cum_sum().over("_norm_airline").alias("cum_n"),
            pl.col("_b_sev60").cum_sum().over("_norm_airline").alias("cum_sev60"),
        )
        .rechunk()
    )

    self_clean_lookup = (
        clean_events.select(
            pl.col("flight_key"),
            pl.col("_route_key").alias("_self_clean_route"),
            pl.col("_norm_airline").alias("_self_clean_airline"),
            pl.col("completed_utc").alias("_self_clean_ts"),
            pl.col("_y_sev60").alias("_self_sev60"),
            pl.col("_y_del15").alias("_self_del15"),
            pl.col("_arr_delay_f64").alias("_self_delay"),
        )
        .sort("flight_key")
        .set_sorted("flight_key")
        .rechunk()
    )

    # 2. Scheduled cancellation completion stream (max(dep_sched_utc, arr_sched_utc)).
    sched_events = (
        _canonicalize_route_and_airline(
            history_scheduled.select(list(sched_required)),
            code_map,
        )
        .with_columns(
            pl.col("flight_key").cast(pl.String).alias("flight_key"),
            pl.max_horizontal(
                pl.col("dep_sched_utc").cast(pl.Datetime("us", "UTC")),
                pl.col("arr_sched_utc").cast(pl.Datetime("us", "UTC")),
            ).alias("sched_completed_utc"),
            pl.col("is_cancelled").cast(pl.Boolean).cast(pl.Int64).alias("_is_cancel_int"),
        )
        .select(
            [
                "flight_key",
                "_route_key",
                "_norm_airline",
                "sched_completed_utc",
                "_is_cancel_int",
            ]
        )
    )

    global_sched_prefix = (
        sched_events.group_by("sched_completed_utc")
        .agg(
            pl.len().cast(pl.Int64).alias("_b_n"),
            pl.col("_is_cancel_int").sum().cast(pl.Int64).alias("_b_cancel"),
        )
        .sort("sched_completed_utc")
        .select(
            "sched_completed_utc",
            pl.col("_b_n").cum_sum().alias("cum_n"),
            pl.col("_b_cancel").cum_sum().alias("cum_cancel"),
        )
        .rechunk()
    )

    route_sched_prefix = (
        sched_events.group_by(["_route_key", "sched_completed_utc"])
        .agg(
            pl.len().cast(pl.Int64).alias("_b_n"),
            pl.col("_is_cancel_int").sum().cast(pl.Int64).alias("_b_cancel"),
        )
        .sort(["_route_key", "sched_completed_utc"])
        .select(
            "_route_key",
            "sched_completed_utc",
            pl.col("_b_n").cum_sum().over("_route_key").alias("cum_n"),
            pl.col("_b_cancel").cum_sum().over("_route_key").alias("cum_cancel"),
        )
        .rechunk()
    )

    airline_sched_prefix = (
        sched_events.group_by(["_norm_airline", "sched_completed_utc"])
        .agg(
            pl.len().cast(pl.Int64).alias("_b_n"),
            pl.col("_is_cancel_int").sum().cast(pl.Int64).alias("_b_cancel"),
        )
        .sort(["_norm_airline", "sched_completed_utc"])
        .select(
            "_norm_airline",
            "sched_completed_utc",
            pl.col("_b_n").cum_sum().over("_norm_airline").alias("cum_n"),
            pl.col("_b_cancel").cum_sum().over("_norm_airline").alias("cum_cancel"),
        )
        .rechunk()
    )

    self_sched_lookup = (
        sched_events.select(
            pl.col("flight_key"),
            pl.col("_route_key").alias("_self_sched_route"),
            pl.col("_norm_airline").alias("_self_sched_airline"),
            pl.col("sched_completed_utc").alias("_self_sched_ts"),
            pl.col("_is_cancel_int").alias("_self_cancel"),
        )
        .sort("flight_key")
        .set_sorted("flight_key")
        .rechunk()
    )

    return HistoricalRateIndex(
        code_to_canonical=MappingProxyType(code_map),
        global_clean_prefix=global_clean_prefix,
        global_clean_ts_us=global_clean_prefix["completed_utc"].to_physical(),
        route_clean_prefix=route_clean_prefix,
        route_clean_ts_us=route_clean_prefix["completed_utc"].to_physical(),
        route_clean_slices=MappingProxyType(
            _compute_group_slices(route_clean_prefix, "_route_key")
        ),
        airline_clean_prefix=airline_clean_prefix,
        airline_clean_ts_us=airline_clean_prefix["completed_utc"].to_physical(),
        airline_clean_slices=MappingProxyType(
            _compute_group_slices(airline_clean_prefix, "_norm_airline")
        ),
        self_clean_lookup=self_clean_lookup,
        self_clean_ts_us=self_clean_lookup["_self_clean_ts"].to_physical(),
        global_sched_prefix=global_sched_prefix,
        global_sched_ts_us=global_sched_prefix["sched_completed_utc"].to_physical(),
        route_sched_prefix=route_sched_prefix,
        route_sched_ts_us=route_sched_prefix["sched_completed_utc"].to_physical(),
        route_sched_slices=MappingProxyType(
            _compute_group_slices(route_sched_prefix, "_route_key")
        ),
        airline_sched_prefix=airline_sched_prefix,
        airline_sched_ts_us=airline_sched_prefix["sched_completed_utc"].to_physical(),
        airline_sched_slices=MappingProxyType(
            _compute_group_slices(airline_sched_prefix, "_norm_airline")
        ),
        self_sched_lookup=self_sched_lookup,
        self_sched_ts_us=self_sched_lookup["_self_sched_ts"].to_physical(),
        clean_event_count=clean_events.height,
        scheduled_event_count=sched_events.height,
    )


def _asof_prefix_lookup(
    queries_df: pl.DataFrame,
    prefix_df: pl.DataFrame,
    *,
    left_ts_col: str,
    right_ts_col: str,
    by_col: str | None,
    rename_map: Mapping[str, str],
) -> pl.DataFrame:
    """Lookup cumulative prefix accumulators at ``left_ts_col`` via backward ``join_asof``."""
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

    if prefix_df.height == 0:
        return queries_df.select(["_row_idx", *zero_exprs])

    if by_col is None:
        sorted_left = queries_df.select(["_row_idx", left_ts_col]).sort(left_ts_col)
        joined = sorted_left.join_asof(
            prefix_df,
            left_on=left_ts_col,
            right_on=right_ts_col,
            strategy="backward",
            allow_exact_matches=True,
            check_sortedness=True,
        )
        return joined.select(["_row_idx", *fill_exprs])

    sorted_left = queries_df.select(["_row_idx", by_col, left_ts_col]).sort([by_col, left_ts_col])
    joined = sorted_left.join_asof(
        prefix_df,
        left_on=left_ts_col,
        right_on=right_ts_col,
        by=by_col,
        strategy="backward",
        allow_exact_matches=True,
        check_sortedness=False,
    )
    return joined.select(["_row_idx", *fill_exprs])


def _rolling_prior_rate_expr(
    win_s_col: str,
    win_n_col: str,
    exp_s_col: str,
    exp_n_col: str,
) -> pl.Expr:
    return (
        pl.when(pl.col(win_n_col) > 0)
        .then(pl.col(win_s_col).cast(pl.Float64) / pl.col(win_n_col).cast(pl.Float64))
        .when(pl.col(exp_n_col) > 0)
        .then(pl.col(exp_s_col).cast(pl.Float64) / pl.col(exp_n_col).cast(pl.Float64))
        .otherwise(pl.lit(SYSTEM_COLD_START_NEUTRAL_RATE, dtype=pl.Float64))
    )


def _expanding_prior_rate_expr(exp_s_col: str, exp_n_col: str) -> pl.Expr:
    return (
        pl.when(pl.col(exp_n_col) > 0)
        .then(pl.col(exp_s_col).cast(pl.Float64) / pl.col(exp_n_col).cast(pl.Float64))
        .otherwise(pl.lit(SYSTEM_COLD_START_NEUTRAL_RATE, dtype=pl.Float64))
    )


def _smoothed_rate_expr(
    grp_s_col: str,
    grp_n_col: str,
    prior_col: str,
    weight: float,
) -> pl.Expr:
    return (
        (pl.col(grp_s_col).cast(pl.Float64) + pl.lit(weight, dtype=pl.Float64) * pl.col(prior_col))
        / (pl.col(grp_n_col).cast(pl.Float64) + pl.lit(weight, dtype=pl.Float64))
    ).clip(0.0, 1.0)


def _query_historical_rates_fast(
    flight_keys: list[str],
    airlines: list[str],
    route_keys: list[str],
    t_delay_us_list: list[int],
    t_cancel_us_list: list[int],
    index: HistoricalRateIndex,
    *,
    m_route: float,
    m_airline: float,
    m_airline_7d: float,
) -> pl.DataFrame:
    """True O(M log N) serving path using search_sorted on pre-sorted prefix slices."""
    gc_ts = index.global_clean_ts_us
    gc_n = index.global_clean_prefix["cum_n"]
    gc_s60 = index.global_clean_prefix["cum_sev60"]
    gc_d15 = index.global_clean_prefix["cum_del15"]
    gc_del = index.global_clean_prefix["cum_delay"]
    gc_bounds: tuple[int, int] | None = (0, gc_ts.len()) if gc_ts.len() > 0 else None

    rc_ts = index.route_clean_ts_us
    rc_slices = index.route_clean_slices
    rc_n = index.route_clean_prefix["cum_n"]
    rc_s60 = index.route_clean_prefix["cum_sev60"]
    rc_d15 = index.route_clean_prefix["cum_del15"]
    rc_del = index.route_clean_prefix["cum_delay"]

    ac_ts = index.airline_clean_ts_us
    ac_slices = index.airline_clean_slices
    ac_n = index.airline_clean_prefix["cum_n"]
    ac_s60 = index.airline_clean_prefix["cum_sev60"]

    sc_fk = index.self_clean_lookup["flight_key"]
    sc_route = index.self_clean_lookup["_self_clean_route"]
    sc_airline = index.self_clean_lookup["_self_clean_airline"]
    sc_ts_us = index.self_clean_ts_us
    sc_s60 = index.self_clean_lookup["_self_sev60"]
    sc_d15 = index.self_clean_lookup["_self_del15"]
    sc_del = index.self_clean_lookup["_self_delay"]
    sc_len = sc_fk.len()

    gs_ts = index.global_sched_ts_us
    gs_n = index.global_sched_prefix["cum_n"]
    gs_can = index.global_sched_prefix["cum_cancel"]
    gs_bounds: tuple[int, int] | None = (0, gs_ts.len()) if gs_ts.len() > 0 else None

    rs_ts = index.route_sched_ts_us
    rs_slices = index.route_sched_slices
    rs_n = index.route_sched_prefix["cum_n"]
    rs_can = index.route_sched_prefix["cum_cancel"]

    as_ts = index.airline_sched_ts_us
    as_slices = index.airline_sched_slices
    as_n = index.airline_sched_prefix["cum_n"]
    as_can = index.airline_sched_prefix["cum_cancel"]

    ss_fk = index.self_sched_lookup["flight_key"]
    ss_route = index.self_sched_lookup["_self_sched_route"]
    ss_airline = index.self_sched_lookup["_self_sched_airline"]
    ss_ts_us = index.self_sched_ts_us
    ss_can = index.self_sched_lookup["_self_cancel"]
    ss_len = ss_fk.len()

    def _pos_at(
        ts_series: pl.Series,
        bounds: tuple[int, int] | None,
        cutoff_us: int,
    ) -> int | None:
        if bounds is None:
            return None
        offset, length = bounds
        if length == 0:
            return None
        sub = ts_series.slice(offset, length)
        p = _search_sorted_int(sub, cutoff_us, side="right") - 1
        return (offset + p) if p >= 0 else None

    def _at_int(series: pl.Series, idx_pos: int | None) -> int:
        return int(series[idx_pos]) if idx_pos is not None else 0

    def _at_float(series: pl.Series, idx_pos: int | None) -> float:
        return float(series[idx_pos]) if idx_pos is not None else 0.0

    out_rc_30: list[int] = []
    out_ac_30: list[int] = []
    out_rs60_exp: list[float] = []
    out_rs60_30: list[float] = []
    out_rd15_30: list[float] = []
    out_rmean_30: list[float] = []
    out_as60_exp: list[float] = []
    out_as60_30: list[float] = []
    out_as60_7: list[float] = []
    out_rcan_exp: list[float] = []
    out_rcan_30: list[float] = []
    out_acan_exp: list[float] = []
    out_acan_30: list[float] = []

    for i in range(len(flight_keys)):
        fk = flight_keys[i]
        al = airlines[i]
        rk = route_keys[i]
        td = t_delay_us_list[i]
        td_30 = td - _WINDOW_30D_US
        td_7 = td - _WINDOW_7D_US
        tc = t_cancel_us_list[i]
        tc_30 = tc - _WINDOW_30D_US

        # Clean stream prefix lookups
        i_gc_t = _pos_at(gc_ts, gc_bounds, td)
        i_gc_30 = _pos_at(gc_ts, gc_bounds, td_30) if i_gc_t is not None else None
        i_gc_7 = _pos_at(gc_ts, gc_bounds, td_7) if i_gc_t is not None else None

        rc_b = rc_slices.get(rk)
        i_rc_t = _pos_at(rc_ts, rc_b, td)
        i_rc_30 = _pos_at(rc_ts, rc_b, td_30) if i_rc_t is not None else None

        ac_b = ac_slices.get(al)
        i_ac_t = _pos_at(ac_ts, ac_b, td)
        i_ac_30 = _pos_at(ac_ts, ac_b, td_30) if i_ac_t is not None else None
        i_ac_7 = _pos_at(ac_ts, ac_b, td_7) if i_ac_t is not None else None

        gn_exp = _at_int(gc_n, i_gc_t)
        gs60_exp = _at_int(gc_s60, i_gc_t)
        gd15_exp = _at_int(gc_d15, i_gc_t)
        gdel_exp = _at_float(gc_del, i_gc_t)

        gn_w30 = gn_exp - _at_int(gc_n, i_gc_30)
        gs60_w30 = gs60_exp - _at_int(gc_s60, i_gc_30)
        gd15_w30 = gd15_exp - _at_int(gc_d15, i_gc_30)
        gdel_w30 = gdel_exp - _at_float(gc_del, i_gc_30)

        gn_w7 = gn_exp - _at_int(gc_n, i_gc_7)
        gs60_w7 = gs60_exp - _at_int(gc_s60, i_gc_7)

        rn_exp = _at_int(rc_n, i_rc_t)
        rs60_exp = _at_int(rc_s60, i_rc_t)
        rn_w30 = rn_exp - _at_int(rc_n, i_rc_30)
        rs60_w30 = rs60_exp - _at_int(rc_s60, i_rc_30)
        rd15_w30 = _at_int(rc_d15, i_rc_t) - _at_int(rc_d15, i_rc_30)
        rdel_w30 = _at_float(rc_del, i_rc_t) - _at_float(rc_del, i_rc_30)

        an_exp = _at_int(ac_n, i_ac_t)
        as60_exp = _at_int(ac_s60, i_ac_t)
        an_w30 = an_exp - _at_int(ac_n, i_ac_30)
        as60_w30 = as60_exp - _at_int(ac_s60, i_ac_30)
        an_w7 = an_exp - _at_int(ac_n, i_ac_7)
        as60_w7 = as60_exp - _at_int(ac_s60, i_ac_7)

        # Clean stream self-exclusion
        if sc_len > 0:
            p_sc = _search_sorted_int(sc_fk, fk, side="left")
            if p_sc < sc_len and str(sc_fk[p_sc]) == fk:
                sts = int(sc_ts_us[p_sc])
                if sts <= td:
                    s_s60 = int(sc_s60[p_sc])
                    s_d15 = int(sc_d15[p_sc])
                    s_del = float(sc_del[p_sc])
                    in_30 = sts > td_30
                    in_7 = sts > td_7
                    same_r = str(sc_route[p_sc]) == rk
                    same_a = str(sc_airline[p_sc]) == al

                    gn_exp -= 1
                    gs60_exp -= s_s60
                    gd15_exp -= s_d15
                    gdel_exp -= s_del
                    if in_30:
                        gn_w30 -= 1
                        gs60_w30 -= s_s60
                        gd15_w30 -= s_d15
                        gdel_w30 -= s_del
                    if in_7:
                        gn_w7 -= 1
                        gs60_w7 -= s_s60
                    if same_r:
                        rn_exp -= 1
                        rs60_exp -= s_s60
                        if in_30:
                            rn_w30 -= 1
                            rs60_w30 -= s_s60
                            rd15_w30 -= s_d15
                            rdel_w30 -= s_del
                    if same_a:
                        an_exp -= 1
                        as60_exp -= s_s60
                        if in_30:
                            an_w30 -= 1
                            as60_w30 -= s_s60
                        if in_7:
                            an_w7 -= 1
                            as60_w7 -= s_s60

        # Scheduled cancellation stream prefix lookups
        i_gs_t = _pos_at(gs_ts, gs_bounds, tc)
        i_gs_30 = _pos_at(gs_ts, gs_bounds, tc_30) if i_gs_t is not None else None

        rs_b = rs_slices.get(rk)
        i_rs_t = _pos_at(rs_ts, rs_b, tc)
        i_rs_30 = _pos_at(rs_ts, rs_b, tc_30) if i_rs_t is not None else None

        as_b = as_slices.get(al)
        i_as_t = _pos_at(as_ts, as_b, tc)
        i_as_30 = _pos_at(as_ts, as_b, tc_30) if i_as_t is not None else None

        gsn_exp = _at_int(gs_n, i_gs_t)
        gsc_exp = _at_int(gs_can, i_gs_t)
        gsn_w30 = gsn_exp - _at_int(gs_n, i_gs_30)
        gsc_w30 = gsc_exp - _at_int(gs_can, i_gs_30)

        rsn_exp = _at_int(rs_n, i_rs_t)
        rsc_exp = _at_int(rs_can, i_rs_t)
        rsn_w30 = rsn_exp - _at_int(rs_n, i_rs_30)
        rsc_w30 = rsc_exp - _at_int(rs_can, i_rs_30)

        asn_exp = _at_int(as_n, i_as_t)
        asc_exp = _at_int(as_can, i_as_t)
        asn_w30 = asn_exp - _at_int(as_n, i_as_30)
        asc_w30 = asc_exp - _at_int(as_can, i_as_30)

        # Scheduled stream self-exclusion
        if ss_len > 0:
            p_ss = _search_sorted_int(ss_fk, fk, side="left")
            if p_ss < ss_len and str(ss_fk[p_ss]) == fk:
                ssts = int(ss_ts_us[p_ss])
                if ssts <= tc:
                    s_can = int(ss_can[p_ss])
                    in_s30 = ssts > tc_30
                    same_sr = str(ss_route[p_ss]) == rk
                    same_sa = str(ss_airline[p_ss]) == al

                    gsn_exp -= 1
                    gsc_exp -= s_can
                    if in_s30:
                        gsn_w30 -= 1
                        gsc_w30 -= s_can
                    if same_sr:
                        rsn_exp -= 1
                        rsc_exp -= s_can
                        if in_s30:
                            rsn_w30 -= 1
                            rsc_w30 -= s_can
                    if same_sa:
                        asn_exp -= 1
                        asc_exp -= s_can
                        if in_s30:
                            asn_w30 -= 1
                            asc_w30 -= s_can

        out_rc_30.append(rn_w30)
        out_ac_30.append(an_w30)
        out_rs60_exp.append(
            compute_smoothed_rate_scalar(
                group_successes=rs60_exp,
                group_trials=rn_exp,
                window_global_successes=gs60_exp,
                window_global_trials=gn_exp,
                smoothing_weight=m_route,
            )
        )
        out_rs60_30.append(
            compute_smoothed_rate_scalar(
                group_successes=rs60_w30,
                group_trials=rn_w30,
                window_global_successes=gs60_w30,
                window_global_trials=gn_w30,
                expanding_global_successes=gs60_exp,
                expanding_global_trials=gn_exp,
                smoothing_weight=m_route,
            )
        )
        out_rd15_30.append(
            compute_smoothed_rate_scalar(
                group_successes=rd15_w30,
                group_trials=rn_w30,
                window_global_successes=gd15_w30,
                window_global_trials=gn_w30,
                expanding_global_successes=gd15_exp,
                expanding_global_trials=gn_exp,
                smoothing_weight=m_route,
            )
        )
        out_rmean_30.append(
            compute_smoothed_mean_scalar(
                group_sum=rdel_w30,
                group_count=rn_w30,
                window_global_sum=gdel_w30,
                window_global_count=gn_w30,
                expanding_global_sum=gdel_exp,
                expanding_global_count=gn_exp,
                smoothing_weight=m_route,
            )
        )
        out_as60_exp.append(
            compute_smoothed_rate_scalar(
                group_successes=as60_exp,
                group_trials=an_exp,
                window_global_successes=gs60_exp,
                window_global_trials=gn_exp,
                smoothing_weight=m_airline,
            )
        )
        out_as60_30.append(
            compute_smoothed_rate_scalar(
                group_successes=as60_w30,
                group_trials=an_w30,
                window_global_successes=gs60_w30,
                window_global_trials=gn_w30,
                expanding_global_successes=gs60_exp,
                expanding_global_trials=gn_exp,
                smoothing_weight=m_airline,
            )
        )
        out_as60_7.append(
            compute_smoothed_rate_scalar(
                group_successes=as60_w7,
                group_trials=an_w7,
                window_global_successes=gs60_w7,
                window_global_trials=gn_w7,
                expanding_global_successes=gs60_exp,
                expanding_global_trials=gn_exp,
                smoothing_weight=m_airline_7d,
            )
        )
        out_rcan_exp.append(
            compute_smoothed_rate_scalar(
                group_successes=rsc_exp,
                group_trials=rsn_exp,
                window_global_successes=gsc_exp,
                window_global_trials=gsn_exp,
                smoothing_weight=m_route,
            )
        )
        out_rcan_30.append(
            compute_smoothed_rate_scalar(
                group_successes=rsc_w30,
                group_trials=rsn_w30,
                window_global_successes=gsc_w30,
                window_global_trials=gsn_w30,
                expanding_global_successes=gsc_exp,
                expanding_global_trials=gsn_exp,
                smoothing_weight=m_route,
            )
        )
        out_acan_exp.append(
            compute_smoothed_rate_scalar(
                group_successes=asc_exp,
                group_trials=asn_exp,
                window_global_successes=gsc_exp,
                window_global_trials=gsn_exp,
                smoothing_weight=m_airline,
            )
        )
        out_acan_30.append(
            compute_smoothed_rate_scalar(
                group_successes=asc_w30,
                group_trials=asn_w30,
                window_global_successes=gsc_w30,
                window_global_trials=gsn_w30,
                expanding_global_successes=gsc_exp,
                expanding_global_trials=gsn_exp,
                smoothing_weight=m_airline,
            )
        )

    return pl.DataFrame(
        {
            "flight_key": flight_keys,
            "route_clean_count_30d": out_rc_30,
            "airline_clean_count_30d": out_ac_30,
            "route_sev60_rate_expanding": out_rs60_exp,
            "route_sev60_rate_30d": out_rs60_30,
            "route_del15_rate_30d": out_rd15_30,
            "route_mean_arr_delay_30d": out_rmean_30,
            "airline_sev60_rate_expanding": out_as60_exp,
            "airline_sev60_rate_30d": out_as60_30,
            "airline_sev60_rate_7d": out_as60_7,
            "route_cancel_rate_expanding": out_rcan_exp,
            "route_cancel_rate_30d": out_rcan_30,
            "airline_cancel_rate_expanding": out_acan_exp,
            "airline_cancel_rate_30d": out_acan_30,
        },
        schema=_EMPTY_HISTORICAL_RATE_SCHEMA,
    )


def query_historical_rates(
    targets: pl.DataFrame,
    index: HistoricalRateIndex,
    *,
    history_lag: timedelta = LIVE_FEED_LAG,
    min_cancel_buffer: timedelta = CANCELLATION_RESOLUTION_BUFFER,
    aerodromes_df: pl.DataFrame | None = None,
    route_smoothing_weight: float = ROUTE_SMOOTHING_WEIGHT,
    airline_smoothing_weight: float = AIRLINE_SMOOTHING_WEIGHT,
    airline_7d_smoothing_weight: float = AIRLINE_7D_SMOOTHING_WEIGHT,
    _execution_path: Literal["auto", "fast", "batch"] = "auto",
) -> pl.DataFrame:
    """Query causal historical delay and cancellation features against ``index``.

    Executes identically in full-batch and 1-row serving modes while preserving
    exact caller row ordering.
    """
    validated_lag = validate_history_lag(history_lag, field_name="history_lag")
    validated_cancel_buf = validate_history_lag(
        min_cancel_buffer,
        field_name="min_cancel_buffer",
    )
    m_route = validate_smoothing_weight(
        route_smoothing_weight,
        field_name="route_smoothing_weight",
    )
    m_airline = validate_smoothing_weight(
        airline_smoothing_weight,
        field_name="airline_smoothing_weight",
    )
    m_airline_7d = validate_smoothing_weight(
        airline_7d_smoothing_weight,
        field_name="airline_7d_smoothing_weight",
    )

    required_cols = ("flight_key", "airline_icao", "origin_icao", "dest_icao", "dep_sched_utc")
    missing_cols = [c for c in required_cols if c not in targets.columns]
    if missing_cols:
        raise ValueError(f"targets is missing required column(s): {', '.join(missing_cols)}")

    _require_utc_column(targets, "dep_sched_utc", table_label="targets")

    if targets.height == 0:
        return pl.DataFrame(schema=_EMPTY_HISTORICAL_RATE_SCHEMA)

    code_map: Mapping[str, str] = (
        _build_canonical_code_map(aerodromes_df)
        if aerodromes_df is not None
        else index.code_to_canonical
    )

    delay_total_offset = CAUSAL_CUTOFF_HORIZON + validated_lag
    cancel_effective_lag = (
        validated_lag if validated_lag >= validated_cancel_buf else validated_cancel_buf
    )
    cancel_total_offset = CAUSAL_CUTOFF_HORIZON + cancel_effective_lag

    delay_offset_us = _timedelta_to_us(delay_total_offset)
    cancel_offset_us = _timedelta_to_us(cancel_total_offset)

    use_fast = _execution_path == "fast" or (
        _execution_path == "auto" and targets.height <= _FAST_PATH_MAX_ROWS
    )
    if use_fast:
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
        route_keys = [f"{o}-{d}" for o, d in zip(origins, dests, strict=True)]
        dep_us_list = [
            int(v)
            for v in targets["dep_sched_utc"].cast(pl.Datetime("us", "UTC")).to_physical().to_list()
        ]
        t_delay_us_list = [d - delay_offset_us for d in dep_us_list]
        t_cancel_us_list = [d - cancel_offset_us for d in dep_us_list]
        return _query_historical_rates_fast(
            flight_keys,
            airlines,
            route_keys,
            t_delay_us_list,
            t_cancel_us_list,
            index,
            m_route=m_route,
            m_airline=m_airline,
            m_airline_7d=m_airline_7d,
        )

    q = (
        _canonicalize_route_and_airline(
            targets.select(list(required_cols)).with_row_index("_row_idx"),
            code_map,
        )
        .with_columns(
            pl.col("flight_key").cast(pl.String).alias("flight_key"),
            (
                pl.col("dep_sched_utc").cast(pl.Datetime("us", "UTC"))
                - pl.duration(microseconds=delay_offset_us)
            ).alias("_t_delay"),
            (
                pl.col("dep_sched_utc").cast(pl.Datetime("us", "UTC"))
                - pl.duration(microseconds=cancel_offset_us)
            ).alias("_t_cancel"),
        )
        .with_columns(
            (pl.col("_t_delay") - pl.duration(days=30)).alias("_t_delay_m30d"),
            (pl.col("_t_delay") - pl.duration(days=7)).alias("_t_delay_m7d"),
            (pl.col("_t_cancel") - pl.duration(days=30)).alias("_t_cancel_m30d"),
        )
    )

    # ------------------------------------------------------------------
    # Clean delay prefix lookups at t_delay, t_delay - 30d, t_delay - 7d
    # ------------------------------------------------------------------
    g_clean_t = _asof_prefix_lookup(
        q,
        index.global_clean_prefix,
        left_ts_col="_t_delay",
        right_ts_col="completed_utc",
        by_col=None,
        rename_map={
            "cum_n": "_gn_t",
            "cum_sev60": "_gs60_t",
            "cum_del15": "_gd15_t",
            "cum_delay": "_gdel_t",
        },
    )
    g_clean_30 = _asof_prefix_lookup(
        q,
        index.global_clean_prefix,
        left_ts_col="_t_delay_m30d",
        right_ts_col="completed_utc",
        by_col=None,
        rename_map={
            "cum_n": "_gn_30",
            "cum_sev60": "_gs60_30",
            "cum_del15": "_gd15_30",
            "cum_delay": "_gdel_30",
        },
    )
    g_clean_7 = _asof_prefix_lookup(
        q,
        index.global_clean_prefix,
        left_ts_col="_t_delay_m7d",
        right_ts_col="completed_utc",
        by_col=None,
        rename_map={
            "cum_n": "_gn_7",
            "cum_sev60": "_gs60_7",
        },
    )

    r_clean_t = _asof_prefix_lookup(
        q,
        index.route_clean_prefix,
        left_ts_col="_t_delay",
        right_ts_col="completed_utc",
        by_col="_route_key",
        rename_map={
            "cum_n": "_rn_t",
            "cum_sev60": "_rs60_t",
            "cum_del15": "_rd15_t",
            "cum_delay": "_rdel_t",
        },
    )
    r_clean_30 = _asof_prefix_lookup(
        q,
        index.route_clean_prefix,
        left_ts_col="_t_delay_m30d",
        right_ts_col="completed_utc",
        by_col="_route_key",
        rename_map={
            "cum_n": "_rn_30",
            "cum_sev60": "_rs60_30",
            "cum_del15": "_rd15_30",
            "cum_delay": "_rdel_30",
        },
    )

    a_clean_t = _asof_prefix_lookup(
        q,
        index.airline_clean_prefix,
        left_ts_col="_t_delay",
        right_ts_col="completed_utc",
        by_col="_norm_airline",
        rename_map={"cum_n": "_an_t", "cum_sev60": "_as60_t"},
    )
    a_clean_30 = _asof_prefix_lookup(
        q,
        index.airline_clean_prefix,
        left_ts_col="_t_delay_m30d",
        right_ts_col="completed_utc",
        by_col="_norm_airline",
        rename_map={"cum_n": "_an_30", "cum_sev60": "_as60_30"},
    )
    a_clean_7 = _asof_prefix_lookup(
        q,
        index.airline_clean_prefix,
        left_ts_col="_t_delay_m7d",
        right_ts_col="completed_utc",
        by_col="_norm_airline",
        rename_map={"cum_n": "_an_7", "cum_sev60": "_as60_7"},
    )

    # ------------------------------------------------------------------
    # Scheduled cancellation prefix lookups at t_cancel, t_cancel - 30d
    # ------------------------------------------------------------------
    g_sched_t = _asof_prefix_lookup(
        q,
        index.global_sched_prefix,
        left_ts_col="_t_cancel",
        right_ts_col="sched_completed_utc",
        by_col=None,
        rename_map={"cum_n": "_gsn_t", "cum_cancel": "_gsc_t"},
    )
    g_sched_30 = _asof_prefix_lookup(
        q,
        index.global_sched_prefix,
        left_ts_col="_t_cancel_m30d",
        right_ts_col="sched_completed_utc",
        by_col=None,
        rename_map={"cum_n": "_gsn_30", "cum_cancel": "_gsc_30"},
    )

    r_sched_t = _asof_prefix_lookup(
        q,
        index.route_sched_prefix,
        left_ts_col="_t_cancel",
        right_ts_col="sched_completed_utc",
        by_col="_route_key",
        rename_map={"cum_n": "_rsn_t", "cum_cancel": "_rsc_t"},
    )
    r_sched_30 = _asof_prefix_lookup(
        q,
        index.route_sched_prefix,
        left_ts_col="_t_cancel_m30d",
        right_ts_col="sched_completed_utc",
        by_col="_route_key",
        rename_map={"cum_n": "_rsn_30", "cum_cancel": "_rsc_30"},
    )

    a_sched_t = _asof_prefix_lookup(
        q,
        index.airline_sched_prefix,
        left_ts_col="_t_cancel",
        right_ts_col="sched_completed_utc",
        by_col="_norm_airline",
        rename_map={"cum_n": "_asn_t", "cum_cancel": "_asc_t"},
    )
    a_sched_30 = _asof_prefix_lookup(
        q,
        index.airline_sched_prefix,
        left_ts_col="_t_cancel_m30d",
        right_ts_col="sched_completed_utc",
        by_col="_norm_airline",
        rename_map={"cum_n": "_asn_30", "cum_cancel": "_asc_30"},
    )

    # Combine prefix lookups + self-exclusion lookups on _row_idx / flight_key.
    combined = q
    for part in (
        g_clean_t,
        g_clean_30,
        g_clean_7,
        r_clean_t,
        r_clean_30,
        a_clean_t,
        a_clean_30,
        a_clean_7,
        g_sched_t,
        g_sched_30,
        r_sched_t,
        r_sched_30,
        a_sched_t,
        a_sched_30,
    ):
        combined = combined.join(part, on="_row_idx", how="left")

    combined = combined.join(index.self_clean_lookup, on="flight_key", how="left").join(
        index.self_sched_lookup,
        on="flight_key",
        how="left",
    )

    # Exact self-exclusion predicates (global + route-matched + airline-matched).
    hit_c_exp = pl.col("_self_clean_ts").is_not_null() & (
        pl.col("_self_clean_ts") <= pl.col("_t_delay")
    )
    hit_c_30 = hit_c_exp & (pl.col("_self_clean_ts") > pl.col("_t_delay_m30d"))
    hit_c_7 = hit_c_exp & (pl.col("_self_clean_ts") > pl.col("_t_delay_m7d"))
    same_c_route = hit_c_exp & (pl.col("_self_clean_route") == pl.col("_route_key"))
    same_c_airline = hit_c_exp & (pl.col("_self_clean_airline") == pl.col("_norm_airline"))

    sc_s60 = pl.col("_self_sev60").fill_null(0)
    sc_d15 = pl.col("_self_del15").fill_null(0)
    sc_del = pl.col("_self_delay").fill_null(0.0)

    hit_s_exp = pl.col("_self_sched_ts").is_not_null() & (
        pl.col("_self_sched_ts") <= pl.col("_t_cancel")
    )
    hit_s_30 = hit_s_exp & (pl.col("_self_sched_ts") > pl.col("_t_cancel_m30d"))
    same_s_route = hit_s_exp & (pl.col("_self_sched_route") == pl.col("_route_key"))
    same_s_airline = hit_s_exp & (pl.col("_self_sched_airline") == pl.col("_norm_airline"))
    ss_can = pl.col("_self_cancel").fill_null(0)

    def _sub_int(expr: pl.Expr, cond: pl.Expr, val: pl.Expr | int) -> pl.Expr:
        delta = pl.lit(val, dtype=pl.Int64) if isinstance(val, int) else val
        return expr - pl.when(cond).then(delta).otherwise(pl.lit(0, dtype=pl.Int64))

    def _sub_float(expr: pl.Expr, cond: pl.Expr, val: pl.Expr) -> pl.Expr:
        return expr - pl.when(cond).then(val).otherwise(pl.lit(0.0, dtype=pl.Float64))

    acc = combined.with_columns(
        # Global clean expanding & rolling (30d, 7d)
        _sub_int(pl.col("_gn_t"), hit_c_exp, 1).alias("_gn_exp"),
        _sub_int(pl.col("_gs60_t"), hit_c_exp, sc_s60).alias("_gs60_exp"),
        _sub_int(pl.col("_gd15_t"), hit_c_exp, sc_d15).alias("_gd15_exp"),
        _sub_float(pl.col("_gdel_t"), hit_c_exp, sc_del).alias("_gdel_exp"),
        _sub_int(pl.col("_gn_t") - pl.col("_gn_30"), hit_c_30, 1).alias("_gn_w30"),
        _sub_int(pl.col("_gs60_t") - pl.col("_gs60_30"), hit_c_30, sc_s60).alias("_gs60_w30"),
        _sub_int(pl.col("_gd15_t") - pl.col("_gd15_30"), hit_c_30, sc_d15).alias("_gd15_w30"),
        _sub_float(pl.col("_gdel_t") - pl.col("_gdel_30"), hit_c_30, sc_del).alias("_gdel_w30"),
        _sub_int(pl.col("_gn_t") - pl.col("_gn_7"), hit_c_7, 1).alias("_gn_w7"),
        _sub_int(pl.col("_gs60_t") - pl.col("_gs60_7"), hit_c_7, sc_s60).alias("_gs60_w7"),
        # Route clean expanding & 30d
        _sub_int(pl.col("_rn_t"), same_c_route, 1).alias("_rn_exp"),
        _sub_int(pl.col("_rs60_t"), same_c_route, sc_s60).alias("_rs60_exp"),
        _sub_int(pl.col("_rn_t") - pl.col("_rn_30"), same_c_route & hit_c_30, 1).alias(
            "route_clean_count_30d"
        ),
        _sub_int(pl.col("_rs60_t") - pl.col("_rs60_30"), same_c_route & hit_c_30, sc_s60).alias(
            "_rs60_w30"
        ),
        _sub_int(pl.col("_rd15_t") - pl.col("_rd15_30"), same_c_route & hit_c_30, sc_d15).alias(
            "_rd15_w30"
        ),
        _sub_float(pl.col("_rdel_t") - pl.col("_rdel_30"), same_c_route & hit_c_30, sc_del).alias(
            "_rdel_w30"
        ),
        # Airline clean expanding, 30d, 7d
        _sub_int(pl.col("_an_t"), same_c_airline, 1).alias("_an_exp"),
        _sub_int(pl.col("_as60_t"), same_c_airline, sc_s60).alias("_as60_exp"),
        _sub_int(pl.col("_an_t") - pl.col("_an_30"), same_c_airline & hit_c_30, 1).alias(
            "airline_clean_count_30d"
        ),
        _sub_int(pl.col("_as60_t") - pl.col("_as60_30"), same_c_airline & hit_c_30, sc_s60).alias(
            "_as60_w30"
        ),
        _sub_int(pl.col("_an_t") - pl.col("_an_7"), same_c_airline & hit_c_7, 1).alias("_an_w7"),
        _sub_int(pl.col("_as60_t") - pl.col("_as60_7"), same_c_airline & hit_c_7, sc_s60).alias(
            "_as60_w7"
        ),
        # Global, route & airline scheduled cancellation expanding & 30d
        _sub_int(pl.col("_gsn_t"), hit_s_exp, 1).alias("_gsn_exp"),
        _sub_int(pl.col("_gsc_t"), hit_s_exp, ss_can).alias("_gsc_exp"),
        _sub_int(pl.col("_gsn_t") - pl.col("_gsn_30"), hit_s_30, 1).alias("_gsn_w30"),
        _sub_int(pl.col("_gsc_t") - pl.col("_gsc_30"), hit_s_30, ss_can).alias("_gsc_w30"),
        _sub_int(pl.col("_rsn_t"), same_s_route, 1).alias("_rsn_exp"),
        _sub_int(pl.col("_rsc_t"), same_s_route, ss_can).alias("_rsc_exp"),
        _sub_int(pl.col("_rsn_t") - pl.col("_rsn_30"), same_s_route & hit_s_30, 1).alias(
            "_rsn_w30"
        ),
        _sub_int(pl.col("_rsc_t") - pl.col("_rsc_30"), same_s_route & hit_s_30, ss_can).alias(
            "_rsc_w30"
        ),
        _sub_int(pl.col("_asn_t"), same_s_airline, 1).alias("_asn_exp"),
        _sub_int(pl.col("_asc_t"), same_s_airline, ss_can).alias("_asc_exp"),
        _sub_int(pl.col("_asn_t") - pl.col("_asn_30"), same_s_airline & hit_s_30, 1).alias(
            "_asn_w30"
        ),
        _sub_int(pl.col("_asc_t") - pl.col("_asc_30"), same_s_airline & hit_s_30, ss_can).alias(
            "_asc_w30"
        ),
    )

    priors = acc.with_columns(
        _expanding_prior_rate_expr("_gs60_exp", "_gn_exp").alias("_p_s60_exp"),
        _rolling_prior_rate_expr("_gs60_w30", "_gn_w30", "_gs60_exp", "_gn_exp").alias(
            "_p_s60_w30"
        ),
        _rolling_prior_rate_expr("_gs60_w7", "_gn_w7", "_gs60_exp", "_gn_exp").alias("_p_s60_w7"),
        _rolling_prior_rate_expr("_gd15_w30", "_gn_w30", "_gd15_exp", "_gn_exp").alias(
            "_p_d15_w30"
        ),
        (
            pl.when(pl.col("_gn_w30") > 0)
            .then(pl.col("_gdel_w30") / pl.col("_gn_w30").cast(pl.Float64))
            .when(pl.col("_gn_exp") > 0)
            .then(pl.col("_gdel_exp") / pl.col("_gn_exp").cast(pl.Float64))
            .otherwise(pl.lit(SYSTEM_COLD_START_NEUTRAL_MEAN_DELAY_MIN, dtype=pl.Float64))
        ).alias("_p_del_mean_w30"),
        _expanding_prior_rate_expr("_gsc_exp", "_gsn_exp").alias("_p_can_exp"),
        _rolling_prior_rate_expr("_gsc_w30", "_gsn_w30", "_gsc_exp", "_gsn_exp").alias(
            "_p_can_w30"
        ),
    )

    scored = priors.with_columns(
        _smoothed_rate_expr("_rs60_exp", "_rn_exp", "_p_s60_exp", m_route).alias(
            "route_sev60_rate_expanding"
        ),
        _smoothed_rate_expr("_rs60_w30", "route_clean_count_30d", "_p_s60_w30", m_route).alias(
            "route_sev60_rate_30d"
        ),
        _smoothed_rate_expr("_rd15_w30", "route_clean_count_30d", "_p_d15_w30", m_route).alias(
            "route_del15_rate_30d"
        ),
        # Unclamped signed Float64 minutes (can be negative for early-arriving routes).
        (
            (pl.col("_rdel_w30") + pl.lit(m_route, dtype=pl.Float64) * pl.col("_p_del_mean_w30"))
            / (pl.col("route_clean_count_30d").cast(pl.Float64) + pl.lit(m_route, dtype=pl.Float64))
        )
        .cast(pl.Float64)
        .alias("route_mean_arr_delay_30d"),
        _smoothed_rate_expr("_as60_exp", "_an_exp", "_p_s60_exp", m_airline).alias(
            "airline_sev60_rate_expanding"
        ),
        _smoothed_rate_expr("_as60_w30", "airline_clean_count_30d", "_p_s60_w30", m_airline).alias(
            "airline_sev60_rate_30d"
        ),
        _smoothed_rate_expr("_as60_w7", "_an_w7", "_p_s60_w7", m_airline_7d).alias(
            "airline_sev60_rate_7d"
        ),
        _smoothed_rate_expr("_rsc_exp", "_rsn_exp", "_p_can_exp", m_route).alias(
            "route_cancel_rate_expanding"
        ),
        _smoothed_rate_expr("_rsc_w30", "_rsn_w30", "_p_can_w30", m_route).alias(
            "route_cancel_rate_30d"
        ),
        _smoothed_rate_expr("_asc_exp", "_asn_exp", "_p_can_exp", m_airline).alias(
            "airline_cancel_rate_expanding"
        ),
        _smoothed_rate_expr("_asc_w30", "_asn_w30", "_p_can_w30", m_airline).alias(
            "airline_cancel_rate_30d"
        ),
    )

    return scored.sort("_row_idx").select(["flight_key", *HISTORICAL_RATE_OUTPUT_COLUMNS]).rechunk()


def build_historical_rate_features(
    targets: pl.DataFrame,
    *,
    history_clean: pl.DataFrame,
    history_scheduled: pl.DataFrame,
    aerodromes_df: pl.DataFrame | None = None,
    history_lag: timedelta = LIVE_FEED_LAG,
    min_cancel_buffer: timedelta = CANCELLATION_RESOLUTION_BUFFER,
) -> pl.DataFrame:
    """Convenience wrapper building ``HistoricalRateIndex`` and querying ``targets``."""
    index = build_historical_rate_index(
        history_clean,
        history_scheduled,
        aerodromes_df=aerodromes_df,
    )
    return query_historical_rates(
        targets,
        index,
        history_lag=history_lag,
        min_cancel_buffer=min_cancel_buffer,
        aerodromes_df=aerodromes_df,
    )
