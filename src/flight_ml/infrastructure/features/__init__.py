"""Causal point-in-time feature builders for the ML engine."""

from __future__ import annotations

from flight_ml.infrastructure.features.historical_rates import (
    HISTORICAL_RATE_OUTPUT_COLUMNS,
    HistoricalRateIndex,
    build_historical_rate_features,
    build_historical_rate_index,
    query_historical_rates,
)
from flight_ml.infrastructure.features.math_helpers import (
    AIRLINE_7D_SMOOTHING_WEIGHT,
    AIRLINE_SMOOTHING_WEIGHT,
    EARTH_MEAN_RADIUS_KM,
    MAX_HOLIDAY_DISTANCE_DAYS,
    MIN_VALID_ROUTE_DISTANCE_KM,
    ROUTE_SMOOTHING_WEIGHT,
    SYSTEM_COLD_START_NEUTRAL_MEAN_DELAY_MIN,
    SYSTEM_COLD_START_NEUTRAL_RATE,
    compute_smoothed_mean_scalar,
    compute_smoothed_rate_scalar,
    haversine_distance_km,
    resolve_causal_global_prior_mean,
    resolve_causal_global_prior_rate,
    validate_smoothing_weight,
)
from flight_ml.infrastructure.features.schedule_calendar import (
    SCHEDULE_CALENDAR_OUTPUT_COLUMNS,
    UNKNOWN_EQUIPMENT_TOKEN,
    build_schedule_and_calendar_features,
)
from flight_ml.infrastructure.features.step1_pipeline import (
    SNAPSHOT_HISTORICAL_CANCELLATION_RATE_COLUMN,
    STEP1_CATEGORICAL_FEATURES,
    STEP1_FEATURE_COLUMNS,
    STEP1_NUMERIC_FEATURES,
    STEP1_PROBABILITY_RATE_COLUMNS,
    STEP1_STATIONARY_COUNT_COLUMNS,
    assemble_step1_features,
    validate_step1_feature_matrix,
)

__all__ = [
    "AIRLINE_7D_SMOOTHING_WEIGHT",
    "AIRLINE_SMOOTHING_WEIGHT",
    "EARTH_MEAN_RADIUS_KM",
    "HISTORICAL_RATE_OUTPUT_COLUMNS",
    "MAX_HOLIDAY_DISTANCE_DAYS",
    "MIN_VALID_ROUTE_DISTANCE_KM",
    "ROUTE_SMOOTHING_WEIGHT",
    "SCHEDULE_CALENDAR_OUTPUT_COLUMNS",
    "SNAPSHOT_HISTORICAL_CANCELLATION_RATE_COLUMN",
    "STEP1_CATEGORICAL_FEATURES",
    "STEP1_FEATURE_COLUMNS",
    "STEP1_NUMERIC_FEATURES",
    "STEP1_PROBABILITY_RATE_COLUMNS",
    "STEP1_STATIONARY_COUNT_COLUMNS",
    "SYSTEM_COLD_START_NEUTRAL_MEAN_DELAY_MIN",
    "SYSTEM_COLD_START_NEUTRAL_RATE",
    "UNKNOWN_EQUIPMENT_TOKEN",
    "HistoricalRateIndex",
    "assemble_step1_features",
    "build_historical_rate_features",
    "build_historical_rate_index",
    "build_schedule_and_calendar_features",
    "compute_smoothed_mean_scalar",
    "compute_smoothed_rate_scalar",
    "haversine_distance_km",
    "query_historical_rates",
    "resolve_causal_global_prior_mean",
    "resolve_causal_global_prior_rate",
    "validate_smoothing_weight",
    "validate_step1_feature_matrix",
]
