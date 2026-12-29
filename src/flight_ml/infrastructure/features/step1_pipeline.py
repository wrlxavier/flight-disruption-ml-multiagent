"""Frozen 38-feature Step 1 causal matrix assembler and post-cutoff assertions.

Locks the canonical Step 1 feature catalog (:data:`STEP1_FEATURE_COLUMNS`,
``4`` categorical + ``34`` numeric = ``38`` columns) and explicitly designates
:data:`SNAPSHOT_HISTORICAL_CANCELLATION_RATE_COLUMN` (``"route_cancel_rate_30d"``)
as the causal route cancellation rate populating
:attr:`flight_ml.domain.ContextSnapshot.historical_cancellation_rate` (consumed
by ``POST /v1/predict/tactical`` in ``M2-04`` and FastMCP tool
``predict_tactical_disruption`` in ``M3-05``).
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from flight_ml.domain import (
    CANCELLATION_RESOLUTION_BUFFER,
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    LIVE_FEED_LAG,
    InvalidSnapshotError,
    PostCutoffFeatureError,
)
from flight_ml.infrastructure.features.historical_rates import (
    HISTORICAL_RATE_OUTPUT_COLUMNS,
    HistoricalRateIndex,
    query_historical_rates,
)
from flight_ml.infrastructure.features.schedule_calendar import (
    SCHEDULE_CALENDAR_OUTPUT_COLUMNS,
    build_schedule_and_calendar_features,
)

STEP1_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "airline_icao",
    "origin_icao",
    "dest_icao",
    "equipment_model",
)

STEP1_NUMERIC_FEATURES: tuple[str, ...] = (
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
    *HISTORICAL_RATE_OUTPUT_COLUMNS,
)

STEP1_FEATURE_COLUMNS: tuple[str, ...] = (
    *STEP1_CATEGORICAL_FEATURES,
    *STEP1_NUMERIC_FEATURES,
)

STEP1_PROBABILITY_RATE_COLUMNS: tuple[str, ...] = (
    "route_sev60_rate_expanding",
    "route_sev60_rate_30d",
    "route_del15_rate_30d",
    "airline_sev60_rate_expanding",
    "airline_sev60_rate_30d",
    "airline_sev60_rate_7d",
    "route_cancel_rate_expanding",
    "route_cancel_rate_30d",
    "airline_cancel_rate_expanding",
    "airline_cancel_rate_30d",
)

STEP1_STATIONARY_COUNT_COLUMNS: tuple[str, ...] = (
    "route_clean_count_30d",
    "airline_clean_count_30d",
)

# Canonical column designated to populate ContextSnapshot.historical_cancellation_rate.
SNAPSHOT_HISTORICAL_CANCELLATION_RATE_COLUMN: str = "route_cancel_rate_30d"


def validate_step1_feature_matrix(
    df: pl.DataFrame,
    *,
    expect_flight_key: bool = True,
) -> None:
    """Assert schema parity, zero post-cutoff leaks, zero NaN/inf, and rate bounds."""
    forbidden_found = tuple(
        sorted(col for col in df.columns if col.lower() in FORBIDDEN_POST_CUTOFF_FEATURE_NAMES)
    )
    if forbidden_found:
        raise PostCutoffFeatureError(forbidden_found)

    expected_cols = (
        ("flight_key", *STEP1_FEATURE_COLUMNS) if expect_flight_key else STEP1_FEATURE_COLUMNS
    )
    if tuple(df.columns) != expected_cols:
        raise InvalidSnapshotError(
            f"Step 1 feature schema mismatch: expected {expected_cols}, got {tuple(df.columns)}."
        )

    if df.height == 0:
        return

    for col_name, dtype in df.schema.items():
        if dtype in (pl.Float32, pl.Float64):
            nan_count = int(df[col_name].is_nan().fill_null(False).sum())
            inf_count = int(df[col_name].is_infinite().fill_null(False).sum())
            if nan_count > 0 or inf_count > 0:
                raise InvalidSnapshotError(
                    f"Step 1 float feature {col_name!r} contains non-finite value(s): "
                    f"nan_count={nan_count}, inf_count={inf_count}."
                )

    for rate_col in STEP1_PROBABILITY_RATE_COLUMNS:
        nulls = df[rate_col].null_count()
        if nulls > 0:
            raise InvalidSnapshotError(
                f"Historical probability rate column {rate_col!r} contains {nulls} null(s)."
            )
        out_of_bounds = df.filter((pl.col(rate_col) < 0.0) | (pl.col(rate_col) > 1.0)).height
        if out_of_bounds > 0:
            raise InvalidSnapshotError(
                f"Historical probability rate column {rate_col!r} has {out_of_bounds} "
                "value(s) outside [0.0, 1.0]."
            )

    for count_col in STEP1_STATIONARY_COUNT_COLUMNS:
        nulls = df[count_col].null_count()
        negatives = df.filter(pl.col(count_col) < 0).height
        if nulls > 0 or negatives > 0:
            raise InvalidSnapshotError(
                f"Stationary rolling count column {count_col!r} has invalid entries: "
                f"nulls={nulls}, negatives={negatives}."
            )


def assemble_step1_features(
    targets_df: pl.DataFrame,
    *,
    index: HistoricalRateIndex,
    aerodromes_df: pl.DataFrame,
    holidays_df: pl.DataFrame,
    history_lag: timedelta = LIVE_FEED_LAG,
    min_cancel_buffer: timedelta = CANCELLATION_RESOLUTION_BUFFER,
    include_flight_key: bool = True,
) -> pl.DataFrame:
    """Assemble and validate the frozen 38-column Step 1 causal feature matrix."""
    sched_cal_df = build_schedule_and_calendar_features(
        targets_df,
        aerodromes_df=aerodromes_df,
        holidays_df=holidays_df,
    )
    hist_df = query_historical_rates(
        targets_df,
        index,
        history_lag=history_lag,
        min_cancel_buffer=min_cancel_buffer,
        aerodromes_df=aerodromes_df,
    )

    if sched_cal_df.height != hist_df.height:
        raise InvalidSnapshotError(
            f"Row count mismatch between schedule/calendar ({sched_cal_df.height}) "
            f"and historical-rate ({hist_df.height}) outputs."
        )
    if sched_cal_df.height > 0 and not sched_cal_df["flight_key"].equals(hist_df["flight_key"]):
        raise InvalidSnapshotError(
            "Row ordering mismatch on 'flight_key' between schedule/calendar and historical rates."
        )

    assert tuple(SCHEDULE_CALENDAR_OUTPUT_COLUMNS) + tuple(HISTORICAL_RATE_OUTPUT_COLUMNS) == (
        STEP1_FEATURE_COLUMNS
    )

    merged = pl.concat(
        [
            sched_cal_df.select(["flight_key", *SCHEDULE_CALENDAR_OUTPUT_COLUMNS]),
            hist_df.select(list(HISTORICAL_RATE_OUTPUT_COLUMNS)),
        ],
        how="horizontal",
    )
    selected = (
        merged.select(["flight_key", *STEP1_FEATURE_COLUMNS])
        if include_flight_key
        else merged.select(list(STEP1_FEATURE_COLUMNS))
    ).rechunk()

    validate_step1_feature_matrix(selected, expect_flight_key=include_flight_key)
    return selected
