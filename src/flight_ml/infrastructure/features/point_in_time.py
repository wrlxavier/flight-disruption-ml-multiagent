"""Unified point-in-time causal feature engine for both offline training and online serving.

Provides **one** canonical entry function (:func:`build_point_in_time_features`)
backed by immutable pre-built indexes (:class:`PointInTimeFeatureIndex`) so
offline training/validation matrix generation (``make features``, ``M1-08``,
``M1-09``, ``M1-14``) and single-flight online serving (``M2-02``) execute the
exact same causal T-2 h logic and validate every output against
:data:`flight_ml.domain.FEATURE_REGISTRY_V1`.

Key anti-leakage & parity guarantees:
1. **Structural input quarantine:** on entry, target frames are projected
   strictly to pre-cutoff schedule columns (``flight_key``, ``airline_icao``,
   ``origin_icao``, ``dest_icao``, ``dep_sched_utc``, ``arr_sched_utc``, and
   optional ``dur_sched_min``, ``equipment_model``, ``seat_count``,
   ``codeshare``), preventing target or outcome columns from ever propagating.
2. **Defense-in-depth matrix validation (:func:`validate_feature_matrix`):**
   enforces forbidden post-cutoff/target/helper rejection
   (:class:`PostCutoffFeatureError`), exact registry column & dtype parity,
   non-nullability, finiteness (zero ``NaN``/``±inf``), hard mathematical/
   physical value bounds, and cross-column coherence — with a pure-Python
   scalar fast path for ``height == 1`` preserving the ``< 25 ms`` P95 SLO.
3. **End-to-end ``ContextSnapshot`` wiring (:func:`build_context_snapshot`):**
   delegates 100% of feature calculation to the exact same internal core with
   ``include_observation_timestamps=True``, attaches concrete
   :class:`TimestampedObservation` objects exercising ``M1-03``'s
   ``observed_at_utc <= cutoff_utc`` invariant, and strips all ``_``-prefixed
   helper columns before populating ``ContextSnapshot.features``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

import polars as pl

from flight_ml.domain import (
    CANCELLATION_RESOLUTION_BUFFER,
    FEATURE_REGISTRY_V1,
    FLIGHT_KEY_COLUMN,
    LIVE_FEED_LAG,
    METAR_ASOF_TOLERANCE,
    ContextSnapshot,
    FeatureDtype,
    FeatureRegistry,
    FeatureStep,
    FeatureValue,
    InvalidSnapshotError,
    ObservationSource,
    ScheduledFlight,
    TimestampedObservation,
    compute_effective_cancellation_cutoff_utc,
    compute_effective_history_cutoff_utc,
    validate_history_lag,
    validate_metar_tolerance,
)
from flight_ml.infrastructure.features.historical_rates import (
    HISTORICAL_RATE_OUTPUT_COLUMNS,
    HistoricalRateIndex,
    build_historical_rate_index,
    query_historical_rates,
)
from flight_ml.infrastructure.features.network_cascade import (
    NETWORK_CASCADE_OUTPUT_COLUMNS,
    NetworkCascadeIndex,
    build_network_cascade_index,
    query_network_cascade_features,
)
from flight_ml.infrastructure.features.schedule_calendar import (
    SCHEDULE_CALENDAR_OUTPUT_COLUMNS,
    ScheduleCalendarIndex,
    build_schedule_calendar_index,
    query_schedule_and_calendar_features,
)
from flight_ml.infrastructure.features.weather_metar import (
    SNAPSHOT_METAR_MISSING_COLUMN,
    WEATHER_DEST_INDICATOR_COLUMNS,
    WEATHER_DEST_MISSING_COLUMN,
    WEATHER_DEST_VALUE_COLUMNS,
    WEATHER_METAR_OUTPUT_COLUMNS,
    WEATHER_ORIGIN_INDICATOR_COLUMNS,
    WEATHER_ORIGIN_MISSING_COLUMN,
    WEATHER_ORIGIN_VALUE_COLUMNS,
    WeatherMetarIndex,
    build_weather_metar_index,
    query_weather_metar_features,
)

_REQUIRED_TARGET_SCHEDULE_COLUMNS: tuple[str, ...] = (
    FLIGHT_KEY_COLUMN,
    "airline_icao",
    "origin_icao",
    "dest_icao",
    "dep_sched_utc",
    "arr_sched_utc",
)

_OPTIONAL_TARGET_SCHEDULE_COLUMNS: tuple[str, ...] = (
    "dur_sched_min",
    "equipment_model",
    "seat_count",
    "codeshare",
)

_FEATURE_DTYPE_TO_POLARS: dict[FeatureDtype, pl.DataType] = {
    FeatureDtype.STRING: pl.String(),
    FeatureDtype.INT8: pl.Int8(),
    FeatureDtype.INT16: pl.Int16(),
    FeatureDtype.INT64: pl.Int64(),
    FeatureDtype.FLOAT64: pl.Float64(),
}

_NETWORK_COUNT_DERIVED_PAIRS: tuple[tuple[str, tuple[str, ...]], ...] = (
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

_SCHEDULE_FLIGHT_SCHEMA: dict[str, pl.DataType] = {
    FLIGHT_KEY_COLUMN: pl.String(),
    "airline_icao": pl.String(),
    "origin_icao": pl.String(),
    "dest_icao": pl.String(),
    "dep_sched_utc": pl.Datetime("us", "UTC"),
    "arr_sched_utc": pl.Datetime("us", "UTC"),
    "dur_sched_min": pl.Float64(),
    "equipment_model": pl.String(),
    "seat_count": pl.Float64(),
    "codeshare": pl.String(),
}


@dataclass(frozen=True)
class PointInTimeFeatureIndex:
    """Immutable pre-indexed point-in-time context shared by offline batch and online serving."""

    registry: FeatureRegistry
    schedule_calendar: ScheduleCalendarIndex
    historical_rates: HistoricalRateIndex
    network_cascade: NetworkCascadeIndex
    weather_metar: WeatherMetarIndex


def build_point_in_time_feature_index(
    *,
    history_clean: pl.DataFrame,
    history_scheduled: pl.DataFrame,
    metar_df: pl.DataFrame,
    aerodromes_df: pl.DataFrame,
    holidays_df: pl.DataFrame,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
) -> PointInTimeFeatureIndex:
    """Build all four immutable point-in-time feature indexes once per process."""
    sched_cal_idx = build_schedule_calendar_index(aerodromes_df, holidays_df)
    hist_idx = build_historical_rate_index(
        history_clean,
        history_scheduled,
        aerodromes_df=aerodromes_df,
    )
    net_idx = build_network_cascade_index(history_clean, aerodromes_df=aerodromes_df)
    wx_idx = build_weather_metar_index(metar_df, aerodromes_df=aerodromes_df)
    return PointInTimeFeatureIndex(
        registry=registry,
        schedule_calendar=sched_cal_idx,
        historical_rates=hist_idx,
        network_cascade=net_idx,
        weather_metar=wx_idx,
    )


def _scheduled_flights_to_dataframe(flights: Sequence[ScheduledFlight]) -> pl.DataFrame:
    if not flights:
        return pl.DataFrame(schema=_SCHEDULE_FLIGHT_SCHEMA)
    return pl.DataFrame(
        {
            FLIGHT_KEY_COLUMN: [f.flight_key.value for f in flights],
            "airline_icao": [f.airline_icao for f in flights],
            "origin_icao": [f.origin_icao for f in flights],
            "dest_icao": [f.dest_icao for f in flights],
            "dep_sched_utc": [f.dep_sched_utc for f in flights],
            "arr_sched_utc": [f.arr_sched_utc for f in flights],
            "dur_sched_min": [f.scheduled_duration_minutes for f in flights],
            "equipment_model": [f.equipment_model for f in flights],
            "seat_count": [
                float(f.seat_count) if f.seat_count is not None else None for f in flights
            ],
            "codeshare": [f.codeshare for f in flights],
        },
        schema=_SCHEDULE_FLIGHT_SCHEMA,
    )


def _coerce_and_quarantine_targets(
    targets: pl.DataFrame | ScheduledFlight | Sequence[ScheduledFlight],
) -> pl.DataFrame:
    """Convert target input to a Polars DataFrame carrying strictly pre-cutoff columns only.

    Structurally drops any post-cutoff outcome, target, status, or auxiliary
    columns present on caller DataFrames (such as ``vra_clean``) before any
    feature builder executes.
    """
    if isinstance(targets, ScheduledFlight):
        return _scheduled_flights_to_dataframe((targets,))

    if isinstance(targets, pl.DataFrame):
        missing = [c for c in _REQUIRED_TARGET_SCHEDULE_COLUMNS if c not in targets.columns]
        if missing:
            raise ValueError(
                f"targets DataFrame is missing required pre-cutoff column(s): {', '.join(missing)}"
            )
        projected = [
            *_REQUIRED_TARGET_SCHEDULE_COLUMNS,
            *(c for c in _OPTIONAL_TARGET_SCHEDULE_COLUMNS if c in targets.columns),
        ]
        return targets.select(projected)

    raw_targets: object = targets
    if isinstance(raw_targets, Sequence) and not isinstance(raw_targets, (str, bytes)):
        flights_list: list[ScheduledFlight] = []
        for idx, item in enumerate(raw_targets):
            if not isinstance(item, ScheduledFlight):
                raise TypeError(
                    f"targets[{idx}] must be a ScheduledFlight; got {type(item).__name__}."
                )
            flights_list.append(item)
        return _scheduled_flights_to_dataframe(flights_list)

    raise TypeError(
        "targets must be a Polars DataFrame, ScheduledFlight, or Sequence[ScheduledFlight]; "
        f"got {type(targets).__name__}."
    )


def _validate_single_row_feature_matrix(
    df: pl.DataFrame,
    *,
    registry: FeatureRegistry,
    step: FeatureStep,
    has_flight_key: bool,
) -> None:
    """Pure-Python scalar fast path for ``height == 1`` avoiding Polars filter overhead."""
    row = df.row(0, named=True)
    if has_flight_key:
        fk = row[FLIGHT_KEY_COLUMN]
        if not isinstance(fk, str) or not fk.strip():
            raise InvalidSnapshotError(
                f"Feature matrix '{FLIGHT_KEY_COLUMN}' must be a non-empty string; got {fk!r}."
            )

    specs = registry.specs_for_step(step)
    for spec in specs:
        val = row[spec.name]
        if val is None:
            if not spec.nullable:
                raise InvalidSnapshotError(
                    f"Non-nullable feature {spec.name!r} is null on single-row matrix."
                )
            continue

        if spec.dtype is FeatureDtype.FLOAT64:
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
                raise InvalidSnapshotError(
                    f"Float feature {spec.name!r} contains non-finite value {val!r}."
                )
            num_val = float(val)
        elif spec.dtype in (FeatureDtype.INT8, FeatureDtype.INT16, FeatureDtype.INT64):
            if isinstance(val, bool) or not isinstance(val, int):
                raise InvalidSnapshotError(
                    f"Integer feature {spec.name!r} contains non-integer value {val!r}."
                )
            num_val = float(val)
        else:
            if not isinstance(val, str) or not val.strip():
                raise InvalidSnapshotError(
                    f"Categorical/string feature {spec.name!r} must be a non-empty string; "
                    f"got {val!r}."
                )
            continue

        if spec.is_binary_flag and val not in (0, 1):
            raise InvalidSnapshotError(
                f"Binary flag feature {spec.name!r} must be in {{0, 1}}; got {val!r}."
            )
        if spec.min_value is not None and num_val < spec.min_value:
            raise InvalidSnapshotError(
                f"Feature {spec.name!r} value {num_val!r} violates min_value={spec.min_value!r}."
            )
        if spec.max_value is not None and num_val > spec.max_value:
            raise InvalidSnapshotError(
                f"Feature {spec.name!r} value {num_val!r} violates max_value={spec.max_value!r}."
            )

    if step in (FeatureStep.STEP_2_NETWORK_CASCADE, FeatureStep.STEP_3_WEATHER_METAR):
        for count_col, derived_cols in _NETWORK_COUNT_DERIVED_PAIRS:
            cval = row[count_col]
            for derived in derived_cols:
                if cval == 0 and row[derived] is not None:
                    raise InvalidSnapshotError(
                        f"Network feature {derived!r} is non-null when {count_col!r} == 0."
                    )
                if cval > 0 and row[derived] is None:
                    raise InvalidSnapshotError(
                        f"Network feature {derived!r} is null when {count_col!r} > 0."
                    )

    if step is FeatureStep.STEP_3_WEATHER_METAR:
        expected_comp = (
            1
            if (row[WEATHER_ORIGIN_MISSING_COLUMN] == 1 or row[WEATHER_DEST_MISSING_COLUMN] == 1)
            else 0
        )
        if row[SNAPSHOT_METAR_MISSING_COLUMN] != expected_comp:
            raise InvalidSnapshotError(
                f"Composite '{SNAPSHOT_METAR_MISSING_COLUMN}' disagrees with "
                f"'{WEATHER_ORIGIN_MISSING_COLUMN} | {WEATHER_DEST_MISSING_COLUMN}'."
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
                            f"Weather feature {vc!r} is non-null while {miss_col!r} == 1."
                        )
            else:
                for ic in ind_cols:
                    if row[ic] not in (0, 1):
                        raise InvalidSnapshotError(
                            f"Matched weather indicator {ic!r} must be in {{0, 1}} "
                            f"when {miss_col!r} == 0; got {row[ic]!r}."
                        )


def validate_feature_matrix(
    df: pl.DataFrame,
    *,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    step: FeatureStep = FeatureStep.STEP_3_WEATHER_METAR,
    allow_flight_key: bool = True,
) -> None:
    """Validate a causal feature matrix strictly against ``registry``.

    Enforces:
    1. Zero target, outcome, post-cutoff, or ``_``-prefixed columns
       (:class:`PostCutoffFeatureError`).
    2. Exact registry column set, ordering, and Polars dtypes.
    3. Zero ``NaN`` / ``±inf``, non-nullability, hard mathematical/physical
       bounds, and network/METAR cross-column coherence.
    """
    registry.validate_column_names(df.columns, step=step, allow_flight_key=allow_flight_key)

    has_flight_key = FLIGHT_KEY_COLUMN in df.columns
    if has_flight_key and df.schema[FLIGHT_KEY_COLUMN] != pl.String:
        raise InvalidSnapshotError(
            f"Column '{FLIGHT_KEY_COLUMN}' must have dtype String; "
            f"got {df.schema[FLIGHT_KEY_COLUMN]!r}."
        )

    specs = registry.specs_for_step(step)
    for spec in specs:
        expected_dtype = _FEATURE_DTYPE_TO_POLARS[spec.dtype]
        actual_dtype = df.schema[spec.name]
        if actual_dtype != expected_dtype:
            raise InvalidSnapshotError(
                f"Feature {spec.name!r} dtype mismatch: expected {expected_dtype!r}, "
                f"got {actual_dtype!r}."
            )

    if df.height == 0:
        return

    if df.height == 1:
        _validate_single_row_feature_matrix(
            df,
            registry=registry,
            step=step,
            has_flight_key=has_flight_key,
        )
        return

    # Single-pass vectorized Polars validation for multi-row batch matrices.
    check_exprs: list[pl.Expr] = []
    check_messages: dict[str, str] = {}

    if has_flight_key:
        check_exprs.append(
            (
                pl.col(FLIGHT_KEY_COLUMN).is_null()
                | (pl.col(FLIGHT_KEY_COLUMN).str.strip_chars() == "")
            )
            .sum()
            .alias("__bad_fk")
        )
        check_messages["__bad_fk"] = f"Column '{FLIGHT_KEY_COLUMN}' contains null or empty values."

    for spec in specs:
        col = pl.col(spec.name)
        if not spec.nullable:
            key = f"__null_{spec.name}"
            check_exprs.append(col.is_null().sum().alias(key))
            check_messages[key] = f"Non-nullable feature {spec.name!r} contains null value(s)."

        if spec.dtype is FeatureDtype.FLOAT64:
            key_nf = f"__nonfinite_{spec.name}"
            check_exprs.append(
                (col.is_nan().fill_null(False) | col.is_infinite().fill_null(False))
                .sum()
                .alias(key_nf)
            )
            check_messages[key_nf] = f"Float feature {spec.name!r} contains NaN or ±inf value(s)."

        if spec.is_binary_flag:
            key_bin = f"__binary_{spec.name}"
            check_exprs.append((col.is_not_null() & (~col.is_in([0, 1]))).sum().alias(key_bin))
            check_messages[key_bin] = (
                f"Binary flag feature {spec.name!r} has value(s) outside {{0, 1}}."
            )

        if spec.min_value is not None:
            key_min = f"__min_{spec.name}"
            check_exprs.append(
                (col.is_not_null() & (col.cast(pl.Float64) < spec.min_value)).sum().alias(key_min)
            )
            check_messages[key_min] = (
                f"Feature {spec.name!r} has value(s) below min_value={spec.min_value!r}."
            )

        if spec.max_value is not None:
            key_max = f"__max_{spec.name}"
            check_exprs.append(
                (col.is_not_null() & (col.cast(pl.Float64) > spec.max_value)).sum().alias(key_max)
            )
            check_messages[key_max] = (
                f"Feature {spec.name!r} has value(s) above max_value={spec.max_value!r}."
            )

    if step in (FeatureStep.STEP_2_NETWORK_CASCADE, FeatureStep.STEP_3_WEATHER_METAR):
        for count_col, derived_cols in _NETWORK_COUNT_DERIVED_PAIRS:
            for derived in derived_cols:
                k_z = f"__net_zero_{count_col}_{derived}"
                check_exprs.append(
                    ((pl.col(count_col) == 0) & pl.col(derived).is_not_null()).sum().alias(k_z)
                )
                check_messages[k_z] = (
                    f"Network feature {derived!r} is non-null on row(s) where {count_col!r} == 0."
                )
                k_p = f"__net_pos_{count_col}_{derived}"
                check_exprs.append(
                    ((pl.col(count_col) > 0) & pl.col(derived).is_null()).sum().alias(k_p)
                )
                check_messages[k_p] = (
                    f"Network feature {derived!r} is null on row(s) where {count_col!r} > 0."
                )

    if step is FeatureStep.STEP_3_WEATHER_METAR:
        check_exprs.append(
            (
                pl.col(SNAPSHOT_METAR_MISSING_COLUMN)
                != (
                    (pl.col(WEATHER_ORIGIN_MISSING_COLUMN) == 1)
                    | (pl.col(WEATHER_DEST_MISSING_COLUMN) == 1)
                ).cast(pl.Int8)
            )
            .sum()
            .alias("__wx_comp_mismatch")
        )
        check_messages["__wx_comp_mismatch"] = (
            f"Composite '{SNAPSHOT_METAR_MISSING_COLUMN}' disagrees with "
            f"'{WEATHER_ORIGIN_MISSING_COLUMN} | {WEATHER_DEST_MISSING_COLUMN}'."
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
            for vc in val_cols:
                k_miss = f"__wx_miss_{miss_col}_{vc}"
                check_exprs.append(
                    ((pl.col(miss_col) == 1) & pl.col(vc).is_not_null()).sum().alias(k_miss)
                )
                check_messages[k_miss] = (
                    f"Weather feature {vc!r} has non-null value(s) while {miss_col!r} == 1."
                )
            for ic in ind_cols:
                k_ind = f"__wx_ind_{miss_col}_{ic}"
                check_exprs.append(
                    ((pl.col(miss_col) == 0) & (pl.col(ic).is_null() | (~pl.col(ic).is_in([0, 1]))))
                    .sum()
                    .alias(k_ind)
                )
                check_messages[k_ind] = (
                    f"Matched weather indicator {ic!r} must be in {{0, 1}} when {miss_col!r} == 0."
                )

    summary = df.select(check_exprs).row(0, named=True)
    for key, msg in check_messages.items():
        bad_count = int(summary[key])
        if bad_count > 0:
            raise InvalidSnapshotError(f"{msg} (violating_rows={bad_count})")


def _compute_point_in_time_core(
    targets: pl.DataFrame | ScheduledFlight | Sequence[ScheduledFlight],
    *,
    index: PointInTimeFeatureIndex,
    step: FeatureStep = FeatureStep.STEP_3_WEATHER_METAR,
    history_lag: timedelta = LIVE_FEED_LAG,
    min_cancel_buffer: timedelta = CANCELLATION_RESOLUTION_BUFFER,
    metar_tolerance: timedelta = METAR_ASOF_TOLERANCE,
    include_flight_key: bool = True,
    include_observation_timestamps: bool = False,
    _execution_path: Literal["auto", "fast", "batch"] = "auto",
) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """Single shared core computation backing both training matrices and online snapshots."""
    validated_lag = validate_history_lag(history_lag, field_name="history_lag")
    validated_cancel_buf = validate_history_lag(
        min_cancel_buffer,
        field_name="min_cancel_buffer",
    )
    validated_metar_tol = validate_metar_tolerance(metar_tolerance, field_name="metar_tolerance")

    safe_targets = _coerce_and_quarantine_targets(targets)

    # Step 1: Schedule, route, airport, calendar/holiday + causal historical rates.
    sched_cal_df = query_schedule_and_calendar_features(
        safe_targets,
        index.schedule_calendar,
        _execution_path=_execution_path,
    )
    hist_df = query_historical_rates(
        safe_targets,
        index.historical_rates,
        history_lag=validated_lag,
        min_cancel_buffer=validated_cancel_buf,
        _execution_path=_execution_path,
    )

    if sched_cal_df.height != hist_df.height:
        raise InvalidSnapshotError(
            f"Row count mismatch between schedule/calendar ({sched_cal_df.height}) "
            f"and historical-rate ({hist_df.height}) features."
        )
    if sched_cal_df.height > 1 and not sched_cal_df[FLIGHT_KEY_COLUMN].equals(
        hist_df[FLIGHT_KEY_COLUMN]
    ):
        raise InvalidSnapshotError(
            "Row ordering mismatch on 'flight_key' between schedule/calendar and historical rates."
        )

    parts: list[pl.DataFrame] = [
        sched_cal_df.select([FLIGHT_KEY_COLUMN, *SCHEDULE_CALENDAR_OUTPUT_COLUMNS]),
        hist_df.select(list(HISTORICAL_RATE_OUTPUT_COLUMNS)),
    ]
    audit_parts: list[pl.DataFrame] = []

    # Step 2: Real-time T-2 h network-cascade state (strictly actual timestamps).
    if step in (FeatureStep.STEP_2_NETWORK_CASCADE, FeatureStep.STEP_3_WEATHER_METAR):
        net_df = query_network_cascade_features(
            safe_targets,
            index.network_cascade,
            include_observation_timestamps=include_observation_timestamps,
            _execution_path=_execution_path,
        )
        if net_df.height != sched_cal_df.height:
            raise InvalidSnapshotError(
                f"Row count mismatch between Step 1 ({sched_cal_df.height}) "
                f"and network-cascade ({net_df.height}) features."
            )
        if sched_cal_df.height > 1 and not sched_cal_df[FLIGHT_KEY_COLUMN].equals(
            net_df[FLIGHT_KEY_COLUMN]
        ):
            raise InvalidSnapshotError(
                "Row ordering mismatch on 'flight_key' between Step 1 and network-cascade."
            )
        parts.append(net_df.select(list(NETWORK_CASCADE_OUTPUT_COLUMNS)))
        if include_observation_timestamps:
            audit_parts.append(
                net_df.select(["_max_network_dep_act_utc", "_max_network_arr_act_utc"])
            )

    # Step 3: Backward as-of T-2 h METAR weather (origin + destination + composite).
    if step is FeatureStep.STEP_3_WEATHER_METAR:
        wx_df = query_weather_metar_features(
            safe_targets,
            index.weather_metar,
            tolerance=validated_metar_tol,
            include_observation_timestamps=include_observation_timestamps,
            _execution_path=_execution_path,
        )
        if wx_df.height != sched_cal_df.height:
            raise InvalidSnapshotError(
                f"Row count mismatch between Step 1 ({sched_cal_df.height}) "
                f"and METAR weather ({wx_df.height}) features."
            )
        if sched_cal_df.height > 1 and not sched_cal_df[FLIGHT_KEY_COLUMN].equals(
            wx_df[FLIGHT_KEY_COLUMN]
        ):
            raise InvalidSnapshotError(
                "Row ordering mismatch on 'flight_key' between Step 1 and METAR weather."
            )
        parts.append(wx_df.select(list(WEATHER_METAR_OUTPUT_COLUMNS)))
        if include_observation_timestamps:
            audit_parts.append(wx_df.select(["_origin_metar_valid_utc", "_dest_metar_valid_utc"]))

    expected_cols = index.registry.columns_for_step(step)
    selected_cols = (
        [FLIGHT_KEY_COLUMN, *expected_cols] if include_flight_key else list(expected_cols)
    )
    merged = pl.concat(parts, how="horizontal").select(selected_cols)
    if merged.height > 1:
        merged = merged.rechunk()

    validate_feature_matrix(
        merged,
        registry=index.registry,
        step=step,
        allow_flight_key=include_flight_key,
    )

    audit_df = pl.concat(audit_parts, how="horizontal") if audit_parts else None
    return merged, audit_df


def build_point_in_time_features(
    targets: pl.DataFrame | ScheduledFlight | Sequence[ScheduledFlight],
    *,
    index: PointInTimeFeatureIndex,
    step: FeatureStep = FeatureStep.STEP_3_WEATHER_METAR,
    history_lag: timedelta = LIVE_FEED_LAG,
    min_cancel_buffer: timedelta = CANCELLATION_RESOLUTION_BUFFER,
    metar_tolerance: timedelta = METAR_ASOF_TOLERANCE,
    include_flight_key: bool = True,
    _execution_path: Literal["auto", "fast", "batch"] = "auto",
) -> pl.DataFrame:
    """Single canonical point-in-time entry function for both training and serving.

    Builds and validates the causal T-2 h feature matrix strictly matching
    ``index.registry`` for ablation ``step`` (default: all 77 Step 3 features).
    Target, outcome, post-cutoff, and ``_``-prefixed helper columns can never
    appear in the returned DataFrame.
    """
    matrix, _ = _compute_point_in_time_core(
        targets,
        index=index,
        step=step,
        history_lag=history_lag,
        min_cancel_buffer=min_cancel_buffer,
        metar_tolerance=metar_tolerance,
        include_flight_key=include_flight_key,
        include_observation_timestamps=False,
        _execution_path=_execution_path,
    )
    return matrix


def build_context_snapshot(
    flight: ScheduledFlight,
    *,
    index: PointInTimeFeatureIndex,
    step: FeatureStep = FeatureStep.STEP_3_WEATHER_METAR,
    history_lag: timedelta = LIVE_FEED_LAG,
    min_cancel_buffer: timedelta = CANCELLATION_RESOLUTION_BUFFER,
    metar_tolerance: timedelta = METAR_ASOF_TOLERANCE,
    _execution_path: Literal["auto", "fast", "batch"] = "auto",
) -> ContextSnapshot:
    """Build a domain-validated :class:`ContextSnapshot` via the unified point-in-time core.

    Executes the exact same point-in-time feature computation as
    :func:`build_point_in_time_features`, attaches every causal
    :class:`TimestampedObservation` (exercising ``M1-03``'s
    ``observed_at_utc <= cutoff_utc`` invariant end-to-end), strips all
    ``_``-prefixed helper columns, and stamps ``feature_registry_version``.
    """
    if not isinstance(flight, ScheduledFlight):
        raise InvalidSnapshotError(
            f"flight must be a ScheduledFlight; got {type(flight).__name__}."
        )

    matrix, audit_df = _compute_point_in_time_core(
        flight,
        index=index,
        step=step,
        history_lag=history_lag,
        min_cancel_buffer=min_cancel_buffer,
        metar_tolerance=metar_tolerance,
        include_flight_key=False,
        include_observation_timestamps=True,
        _execution_path=_execution_path,
    )

    row = matrix.row(0, named=True)
    feature_cols = index.registry.columns_for_step(step)
    features: dict[str, FeatureValue] = {col: row[col] for col in feature_cols}

    # Build authoritative pre-cutoff TimestampedObservation provenance list.
    observations: list[TimestampedObservation] = [
        TimestampedObservation(
            source=ObservationSource.SCHEDULE,
            observed_at_utc=flight.cutoff_utc,
            identifier=flight.flight_key.value,
        ),
        TimestampedObservation(
            source=ObservationSource.HISTORICAL_STATS,
            observed_at_utc=compute_effective_history_cutoff_utc(
                flight.dep_sched_utc,
                history_lag=history_lag,
            ),
            identifier="operated_delay_history",
        ),
        TimestampedObservation(
            source=ObservationSource.HISTORICAL_STATS,
            observed_at_utc=compute_effective_cancellation_cutoff_utc(
                flight.dep_sched_utc,
                history_lag=history_lag,
                min_resolution_buffer=min_cancel_buffer,
            ),
            identifier="scheduled_cancellation_history_48h",
        ),
    ]

    if audit_df is not None and audit_df.height == 1:
        audit_row = audit_df.row(0, named=True)
        net_dep_ts = audit_row.get("_max_network_dep_act_utc")
        if isinstance(net_dep_ts, datetime):
            observations.append(
                TimestampedObservation(
                    source=ObservationSource.NETWORK_DEPARTURE,
                    observed_at_utc=net_dep_ts.astimezone(UTC),
                    identifier="network_cascade_dep",
                )
            )
        net_arr_ts = audit_row.get("_max_network_arr_act_utc")
        if isinstance(net_arr_ts, datetime):
            observations.append(
                TimestampedObservation(
                    source=ObservationSource.NETWORK_ARRIVAL,
                    observed_at_utc=net_arr_ts.astimezone(UTC),
                    identifier="network_cascade_arr",
                )
            )
        orig_metar_ts = audit_row.get("_origin_metar_valid_utc")
        if isinstance(orig_metar_ts, datetime):
            observations.append(
                TimestampedObservation(
                    source=ObservationSource.ORIGIN_METAR,
                    observed_at_utc=orig_metar_ts.astimezone(UTC),
                    identifier=str(features["origin_icao"]),
                )
            )
        dest_metar_ts = audit_row.get("_dest_metar_valid_utc")
        if isinstance(dest_metar_ts, datetime):
            observations.append(
                TimestampedObservation(
                    source=ObservationSource.DEST_METAR,
                    observed_at_utc=dest_metar_ts.astimezone(UTC),
                    identifier=str(features["dest_icao"]),
                )
            )

    metar_col = index.registry.snapshot_metar_missing_column
    metar_missing = bool(features[metar_col]) if metar_col in features else True
    cancel_col = index.registry.snapshot_historical_cancellation_rate_column
    raw_cancel = features.get(cancel_col)
    hist_cancel_rate = float(raw_cancel) if isinstance(raw_cancel, (int, float)) else None

    return ContextSnapshot.at_cutoff(
        flight=flight,
        observations=tuple(observations),
        features=features,
        metar_missing=metar_missing,
        historical_cancellation_rate=hist_cancel_rate,
        feature_registry_version=index.registry.version,
    )
