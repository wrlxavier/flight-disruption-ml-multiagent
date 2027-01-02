"""Polars temporal split materialization, dual-condition purges, and holdout firewall.

Implements:
1. Strict scheduled-departure partitioning (:func:`assign_split_partition`)
   using ``dep_sched_utc`` only — never monthly file names or ``reference_date``.
2. Dual-condition causal training purge (:func:`materialize_purged_training_window`):
   - 48-hour scheduled-departure purge (``dep_sched_utc < eval_start_utc - 48h``)
   - Arrival-completion cutoff purge (``arr_act_utc <= eval_start_utc - 2h``),
     catching extreme-delay flights (up to ``+2,880`` min + block duration)
   - Unambiguous BRT-aligned invariant assertion
     (:func:`assert_zero_training_arrival_leakage`) rejecting nulls, out-of-window
     departures, and any post-cutoff or post-boundary arrivals.
3. Development split container (:class:`DevelopmentSplits` /
   :func:`load_development_splits`) physically excluding ``< 2023`` and
   ``>= 2026`` rows up front and exposing all 12 expanding-window 2025
   rolling-origin folds plus the 2025/2026 purged pre-holdout calibration split.
4. Lightweight ``sys._getframe()`` call-stack-enforced holdout loader
   (:func:`load_holdout_split`), gated by the application-layer
   :func:`verify_holdout_access` policy with dependency-injected authorized
   entry points.
5. Metadata-only split diagnostics (:func:`summarize_temporal_splits` and
   :func:`summarize_temporal_splits_from_parquet` using minimal column
   projection so 2026 delay/target columns are never loaded into memory).
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Any

import polars as pl

from flight_ml.application.holdout_firewall import (
    DEFAULT_SCANNED_MODULE_PREFIXES,
    AuthorizedHoldoutEntrypoint,
    CallFrameInfo,
    verify_holdout_access,
)
from flight_ml.domain import (
    HOLDOUT_END_UTC,
    HOLDOUT_START_UTC,
    INITIAL_TRAIN_END_UTC,
    REFERENCE_HOLDOUT_2026_COUNT,
    REFERENCE_INITIAL_TRAIN_APPROX_COUNT,
    REFERENCE_VALIDATION_2025_COUNT,
    TRAIN_START_UTC,
    VALIDATION_START_UTC,
    HoldoutAccessPurpose,
    InvalidSplitBoundaryError,
    InvalidTimestampError,
    PurgeWindowSpec,
    RollingOriginFoldSpec,
    SplitLeakageError,
    SplitPartition,
    build_2025_2026_boundary_purge_spec,
    build_2025_rolling_origin_fold_specs,
    build_initial_train_purge_spec,
    ensure_utc_datetime,
)

TEMPORAL_SPLIT_REPORT_FILENAME = "temporal_split_report.json"

_HOLDOUT_ENTRYPOINTS_MODULE = "flight_ml.infrastructure.data.holdout_entrypoints"

# Concrete infrastructure registry injected into application.verify_holdout_access.
AUTHORIZED_HOLDOUT_ENTRYPOINTS: tuple[AuthorizedHoldoutEntrypoint, ...] = (
    AuthorizedHoldoutEntrypoint(
        module_name=_HOLDOUT_ENTRYPOINTS_MODULE,
        function_name="load_holdout_for_final_evaluation",
        purpose=HoldoutAccessPurpose.FINAL_EVALUATION,
    ),
    AuthorizedHoldoutEntrypoint(
        module_name=_HOLDOUT_ENTRYPOINTS_MODULE,
        function_name="load_holdout_for_replay",
        purpose=HoldoutAccessPurpose.OPERATIONAL_REPLAY,
    ),
    AuthorizedHoldoutEntrypoint(
        module_name=_HOLDOUT_ENTRYPOINTS_MODULE,
        function_name="build_replay_point_in_time_feature_index",
        purpose=HoldoutAccessPurpose.OPERATIONAL_REPLAY,
    ),
)

_UTC_2025_NEW_YEAR_MIDNIGHT = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)


def _utc_lit(timestamp_utc: datetime) -> pl.Expr:
    normalized = ensure_utc_datetime(timestamp_utc, field_name="timestamp_utc")
    return pl.lit(normalized, dtype=pl.Datetime("us", "UTC"))


def _require_utc_datetime_column(df: pl.DataFrame, col_name: str) -> None:
    if col_name not in df.columns:
        raise InvalidTimestampError(f"Expected required UTC timestamp column {col_name!r}.")
    dtype = df.schema[col_name]
    if not isinstance(dtype, pl.Datetime) or dtype.time_zone != "UTC":
        raise InvalidTimestampError(
            f"Column {col_name!r} must have dtype Datetime(_, 'UTC'); got {dtype!r}."
        )


def _format_optional_utc(value: datetime | None) -> str | None:
    if value is None:
        return None
    return ensure_utc_datetime(value).isoformat()


def capture_active_call_stack(*, skip_frames: int = 1) -> tuple[CallFrameInfo, ...]:
    """Walk active Python stack frames via ``sys._getframe`` with zero disk I/O."""
    frames: list[CallFrameInfo] = []
    frame: FrameType | None = sys._getframe(skip_frames)
    while frame is not None:
        raw_mod = frame.f_globals.get("__name__", "")
        mod_name = raw_mod if isinstance(raw_mod, str) else str(raw_mod)
        code = frame.f_code
        frames.append(
            CallFrameInfo(
                module_name=mod_name,
                function_name=code.co_name,
                qualname=code.co_qualname,
                filename=code.co_filename,
            )
        )
        frame = frame.f_back
    return tuple(frames)


def assign_split_partition(
    df: pl.DataFrame,
    *,
    partition_col: str = "split_partition",
) -> pl.DataFrame:
    """Assign every row to its :class:`SplitPartition` strictly by ``dep_sched_utc``.

    Never reads monthly file names, ``source_file``, ``reference_date``, or
    post-cutoff outcomes.

    Important:
        ``SplitPartition.INITIAL_TRAIN`` reflects scheduled-departure
        partitioning (``[2023-01-01 00:00 BRT, 2024-12-30 00:00 BRT)``) only.
        It does **not** replace :func:`materialize_initial_training_split` or
        :func:`materialize_purged_training_window`, which additionally enforce
        arrival-tail purging on ``arr_act_utc``.
    """
    _require_utc_datetime_column(df, "dep_sched_utc")
    null_count = df["dep_sched_utc"].null_count()
    if null_count > 0:
        raise InvalidTimestampError(
            f"Cannot assign split partitions: 'dep_sched_utc' contains {null_count} null value(s)."
        )

    dep = pl.col("dep_sched_utc")
    expr = (
        pl.when(dep < _utc_lit(TRAIN_START_UTC))
        .then(pl.lit(SplitPartition.OUT_OF_SCOPE_PRE_2023.value))
        .when(dep < _utc_lit(INITIAL_TRAIN_END_UTC))
        .then(pl.lit(SplitPartition.INITIAL_TRAIN.value))
        .when(dep < _utc_lit(VALIDATION_START_UTC))
        .then(pl.lit(SplitPartition.PURGED_2024_2025.value))
        .when(dep < _utc_lit(HOLDOUT_START_UTC))
        .then(pl.lit(SplitPartition.VALIDATION.value))
        .when(dep < _utc_lit(HOLDOUT_END_UTC))
        .then(pl.lit(SplitPartition.HOLDOUT.value))
        .otherwise(pl.lit(SplitPartition.OUT_OF_SCOPE_POST_HOLDOUT.value))
        .alias(partition_col)
    )
    return df.with_columns(expr)


def assert_zero_training_arrival_leakage(
    train_df: pl.DataFrame,
    *,
    purge_spec: PurgeWindowSpec,
    window_start_utc: datetime = TRAIN_START_UTC,
    label: str = "training",
) -> None:
    """Assert that a training DataFrame obeys all departure and arrival-cutoff bounds.

    Checks enforced unambiguously against the BRT-aligned ``purge_spec``:
    1. Zero null values in ``dep_sched_utc`` and ``arr_act_utc``.
    2. Every ``dep_sched_utc`` falls inside
       ``[window_start_utc, purge_spec.departure_cutoff_utc)``.
    3. Every ``arr_act_utc`` satisfies
       ``arr_act_utc <= purge_spec.arrival_completion_cutoff_utc``
       (``eval_start_utc - 2 h``) and ``arr_act_utc < purge_spec.eval_start_utc``.

    Raises:
        InvalidTimestampError: If timestamp columns are missing or not UTC.
        InvalidSplitBoundaryError: If ``window_start_utc`` is invalid.
        SplitLeakageError: If any null, out-of-window departure, or post-cutoff
            arrival row is present.
    """
    start_utc = ensure_utc_datetime(window_start_utc, field_name="window_start_utc")
    if start_utc >= purge_spec.departure_cutoff_utc:
        raise InvalidSplitBoundaryError(
            f"window_start_utc ({start_utc.isoformat()}) must precede "
            f"purge_spec.departure_cutoff_utc ({purge_spec.departure_cutoff_utc.isoformat()})."
        )

    _require_utc_datetime_column(train_df, "dep_sched_utc")
    _require_utc_datetime_column(train_df, "arr_act_utc")

    dep_nulls = train_df["dep_sched_utc"].null_count()
    arr_nulls = train_df["arr_act_utc"].null_count()
    if dep_nulls > 0 or arr_nulls > 0:
        raise SplitLeakageError(
            f"Training split {label!r} contains null timestamp(s): "
            f"dep_sched_utc_nulls={dep_nulls}, arr_act_utc_nulls={arr_nulls}."
        )

    if train_df.height == 0:
        return

    before_start = train_df.filter(pl.col("dep_sched_utc") < _utc_lit(start_utc)).height
    if before_start > 0:
        min_dep = train_df["dep_sched_utc"].min()
        raise SplitLeakageError(
            f"Training split {label!r} contains {before_start} row(s) with dep_sched_utc "
            f"earlier than window_start_utc ({start_utc.isoformat()}); min={min_dep!r}."
        )

    after_dep_cutoff = train_df.filter(
        pl.col("dep_sched_utc") >= _utc_lit(purge_spec.departure_cutoff_utc)
    ).height
    if after_dep_cutoff > 0:
        max_dep = train_df["dep_sched_utc"].max()
        raise SplitLeakageError(
            f"Training split {label!r} contains {after_dep_cutoff} unpurged row(s) with "
            f"dep_sched_utc >= departure_cutoff_utc "
            f"({purge_spec.departure_cutoff_utc.isoformat()}); max={max_dep!r}."
        )

    post_eval_arrivals = train_df.filter(
        pl.col("arr_act_utc") >= _utc_lit(purge_spec.eval_start_utc)
    ).height
    post_cutoff_arrivals = train_df.filter(
        pl.col("arr_act_utc") > _utc_lit(purge_spec.arrival_completion_cutoff_utc)
    ).height
    if post_eval_arrivals > 0 or post_cutoff_arrivals > 0:
        max_arr = train_df["arr_act_utc"].max()
        raise SplitLeakageError(
            f"Training split {label!r} leaked post-boundary arrival outcome(s): "
            f"{post_cutoff_arrivals} row(s) exceed arrival_completion_cutoff_utc "
            f"({purge_spec.arrival_completion_cutoff_utc.isoformat()}), including "
            f"{post_eval_arrivals} row(s) arriving >= eval_start_utc "
            f"({purge_spec.eval_start_utc.isoformat()}); max_arr_act_utc={max_arr!r}."
        )


@dataclass(frozen=True)
class PurgedSplitMaterialization:
    """Materialized training and purged DataFrames for one causal boundary."""

    label: str
    window_start_utc: datetime
    purge_spec: PurgeWindowSpec
    train_df: pl.DataFrame
    purged_df: pl.DataFrame
    purged_by_departure_count: int
    purged_by_arrival_tail_count: int
    max_train_arr_act_utc: datetime | None

    @property
    def train_count(self) -> int:
        """Number of causally eligible training rows."""
        return self.train_df.height

    @property
    def purged_total_count(self) -> int:
        """Total rows excluded by either departure window or arrival-tail cutoff."""
        return self.purged_df.height


@dataclass(frozen=True)
class RollingOriginFoldData:
    """Materialized training, purged, and validation tables for one 2025 fold."""

    fold_spec: RollingOriginFoldSpec
    train_materialization: PurgedSplitMaterialization
    val_df: pl.DataFrame

    @property
    def fold_index(self) -> int:
        return self.fold_spec.fold_index

    @property
    def fold_label(self) -> str:
        return self.fold_spec.fold_label

    @property
    def train_df(self) -> pl.DataFrame:
        return self.train_materialization.train_df

    @property
    def purged_df(self) -> pl.DataFrame:
        return self.train_materialization.purged_df


def materialize_purged_training_window(
    clean_df: pl.DataFrame,
    *,
    purge_spec: PurgeWindowSpec,
    window_start_utc: datetime = TRAIN_START_UTC,
    label: str = "training",
) -> PurgedSplitMaterialization:
    """Materialize a dual-condition purged training window and verify zero arrival leakage."""
    start_utc = ensure_utc_datetime(window_start_utc, field_name="window_start_utc")
    if start_utc >= purge_spec.departure_cutoff_utc:
        raise InvalidSplitBoundaryError(
            f"window_start_utc ({start_utc.isoformat()}) must precede "
            f"purge_spec.departure_cutoff_utc ({purge_spec.departure_cutoff_utc.isoformat()})."
        )
    if purge_spec.eval_start_utc > HOLDOUT_START_UTC:
        raise InvalidSplitBoundaryError(
            f"Training window eval_start_utc ({purge_spec.eval_start_utc.isoformat()}) "
            f"must never exceed HOLDOUT_START_UTC ({HOLDOUT_START_UTC.isoformat()})."
        )

    _require_utc_datetime_column(clean_df, "dep_sched_utc")
    _require_utc_datetime_column(clean_df, "arr_act_utc")

    if clean_df["dep_sched_utc"].null_count() > 0 or clean_df["arr_act_utc"].null_count() > 0:
        raise SplitLeakageError(
            f"Cannot materialize training split {label!r}: input contains null "
            "dep_sched_utc or arr_act_utc timestamps."
        )

    # Restrict strictly to [window_start_utc, purge_spec.eval_start_utc).
    candidate_df = clean_df.filter(
        (pl.col("dep_sched_utc") >= _utc_lit(start_utc))
        & (pl.col("dep_sched_utc") < _utc_lit(purge_spec.eval_start_utc))
    )

    dep_cutoff_expr = _utc_lit(purge_spec.departure_cutoff_utc)
    arr_cutoff_expr = _utc_lit(purge_spec.arrival_completion_cutoff_utc)

    is_dep_ok = pl.col("dep_sched_utc") < dep_cutoff_expr
    is_arr_ok = pl.col("arr_act_utc") <= arr_cutoff_expr

    train_df = candidate_df.filter(is_dep_ok & is_arr_ok)
    purged_by_dep_df = candidate_df.filter(~is_dep_ok)
    purged_by_arr_tail_df = candidate_df.filter(is_dep_ok & (~is_arr_ok))
    purged_df = candidate_df.filter((~is_dep_ok) | (~is_arr_ok))

    assert_zero_training_arrival_leakage(
        train_df,
        purge_spec=purge_spec,
        window_start_utc=start_utc,
        label=label,
    )

    max_arr_raw = train_df["arr_act_utc"].max() if train_df.height > 0 else None
    max_arr = ensure_utc_datetime(max_arr_raw) if isinstance(max_arr_raw, datetime) else None

    return PurgedSplitMaterialization(
        label=label,
        window_start_utc=start_utc,
        purge_spec=purge_spec,
        train_df=train_df,
        purged_df=purged_df,
        purged_by_departure_count=purged_by_dep_df.height,
        purged_by_arrival_tail_count=purged_by_arr_tail_df.height,
        max_train_arr_act_utc=max_arr,
    )


def materialize_initial_training_split(clean_df: pl.DataFrame) -> PurgedSplitMaterialization:
    """Materialize the 2023-01-01 to 2024-12-29 BRT training split with 48 h + arrival purge."""
    return materialize_purged_training_window(
        clean_df,
        purge_spec=build_initial_train_purge_spec(),
        window_start_utc=TRAIN_START_UTC,
        label="initial_train_2023_2024",
    )


def materialize_pre_holdout_purged_split(
    clean_df: pl.DataFrame,
    *,
    window_start_utc: datetime = TRAIN_START_UTC,
    label: str = "pre_holdout_purged",
) -> PurgedSplitMaterialization:
    """Materialize a 2025/2026 boundary-purged split safe for holdout-deployed fitting.

    Pass ``window_start_utc=VALIDATION_START_UTC`` to obtain the purged 2025-only
    population for post-hoc calibration fitting (``M1-10`` / ``M1-12``), or leave
    ``window_start_utc=TRAIN_START_UTC`` for the full 2023-2025 pre-holdout pool.
    """
    return materialize_purged_training_window(
        clean_df,
        purge_spec=build_2025_2026_boundary_purge_spec(),
        window_start_utc=window_start_utc,
        label=label,
    )


def materialize_rolling_origin_fold(
    clean_df: pl.DataFrame,
    fold_spec: RollingOriginFoldSpec,
) -> RollingOriginFoldData:
    """Materialize one expanding-window 2025 rolling-origin fold.

    Physically excludes ``dep_sched_utc >= HOLDOUT_START_UTC`` before building
    either training or validation partitions, and assigns ``val_df`` strictly by
    ``dep_sched_utc in [val_start_utc, val_end_utc)`` (never filtering test
    membership by post-cutoff outcomes).
    """
    _require_utc_datetime_column(clean_df, "dep_sched_utc")
    _require_utc_datetime_column(clean_df, "arr_act_utc")

    dev_only = clean_df.filter(
        (pl.col("dep_sched_utc") >= _utc_lit(TRAIN_START_UTC))
        & (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_START_UTC))
    )
    train_mat = materialize_purged_training_window(
        dev_only,
        purge_spec=fold_spec.purge_spec,
        window_start_utc=fold_spec.train_start_utc,
        label=f"fold_{fold_spec.fold_index:02d}_{fold_spec.fold_label}",
    )
    val_df = dev_only.filter(
        (pl.col("dep_sched_utc") >= _utc_lit(fold_spec.val_start_utc))
        & (pl.col("dep_sched_utc") < _utc_lit(fold_spec.val_end_utc))
    )
    return RollingOriginFoldData(
        fold_spec=fold_spec,
        train_materialization=train_mat,
        val_df=val_df,
    )


def iter_rolling_origin_folds(
    clean_df: pl.DataFrame,
    *,
    fold_specs: Sequence[RollingOriginFoldSpec] | None = None,
) -> Iterator[RollingOriginFoldData]:
    """Yield all 12 expanding-window 2025 rolling-origin folds with zero 2026 rows."""
    _require_utc_datetime_column(clean_df, "dep_sched_utc")
    _require_utc_datetime_column(clean_df, "arr_act_utc")

    specs = tuple(fold_specs) if fold_specs is not None else build_2025_rolling_origin_fold_specs()
    dev_only = clean_df.filter(
        (pl.col("dep_sched_utc") >= _utc_lit(TRAIN_START_UTC))
        & (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_START_UTC))
    )
    for spec in specs:
        yield materialize_rolling_origin_fold(dev_only, spec)


@dataclass(frozen=True)
class DevelopmentSplits:
    """Holdout-free development dataset container consumable directly by M1-08+.

    Physically excludes all rows outside ``[TRAIN_START_UTC, HOLDOUT_START_UTC)``
    so training, feature-selection, rolling-origin validation, ablation, and
    calibration code never hold 2026 holdout rows in memory.
    """

    development_df: pl.DataFrame
    initial_train: PurgedSplitMaterialization
    validation_2025_df: pl.DataFrame
    calibration_2025_purged: PurgedSplitMaterialization
    pre_holdout_2023_2025_purged: PurgedSplitMaterialization
    fold_specs: tuple[RollingOriginFoldSpec, ...]

    @property
    def initial_train_df(self) -> pl.DataFrame:
        return self.initial_train.train_df

    @property
    def purged_2024_2025_df(self) -> pl.DataFrame:
        return self.initial_train.purged_df

    def iter_rolling_origin_folds(self) -> Iterator[RollingOriginFoldData]:
        """Iterate over all 12 expanding-window 2025 folds from ``development_df``."""
        return iter_rolling_origin_folds(self.development_df, fold_specs=self.fold_specs)

    def materialize_rolling_origin_fold(self, fold_index: int) -> RollingOriginFoldData:
        """Materialize a specific 1-indexed 2025 rolling-origin fold (``1..12``)."""
        for spec in self.fold_specs:
            if spec.fold_index == fold_index:
                return materialize_rolling_origin_fold(self.development_df, spec)
        raise InvalidSplitBoundaryError(
            f"Unknown rolling-origin fold_index={fold_index}; expected 1..{len(self.fold_specs)}."
        )


def load_development_splits(clean_source: pl.DataFrame | Path) -> DevelopmentSplits:
    """Load 2023-2025 development splits while physically excluding pre-2023 and 2026+ rows."""
    if isinstance(clean_source, Path):
        if not clean_source.is_file():
            raise FileNotFoundError(f"Clean VRA Parquet file not found: {clean_source}")
        dev_df = (
            pl.scan_parquet(clean_source)
            .filter(
                (pl.col("dep_sched_utc") >= _utc_lit(TRAIN_START_UTC))
                & (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_START_UTC))
            )
            .collect()
        )
    else:
        _require_utc_datetime_column(clean_source, "dep_sched_utc")
        _require_utc_datetime_column(clean_source, "arr_act_utc")
        if clean_source["dep_sched_utc"].null_count() > 0:
            raise SplitLeakageError("Input DataFrame contains null 'dep_sched_utc' values.")
        dev_df = clean_source.filter(
            (pl.col("dep_sched_utc") >= _utc_lit(TRAIN_START_UTC))
            & (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_START_UTC))
        )

    _require_utc_datetime_column(dev_df, "dep_sched_utc")
    _require_utc_datetime_column(dev_df, "arr_act_utc")

    initial_train = materialize_initial_training_split(dev_df)
    validation_2025_df = dev_df.filter(
        (pl.col("dep_sched_utc") >= _utc_lit(VALIDATION_START_UTC))
        & (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_START_UTC))
    )
    calibration_2025_purged = materialize_pre_holdout_purged_split(
        dev_df,
        window_start_utc=VALIDATION_START_UTC,
        label="calibration_2025_purged_2025_2026",
    )
    pre_holdout_2023_2025_purged = materialize_pre_holdout_purged_split(
        dev_df,
        window_start_utc=TRAIN_START_UTC,
        label="pre_holdout_2023_2025_purged_2025_2026",
    )

    return DevelopmentSplits(
        development_df=dev_df,
        initial_train=initial_train,
        validation_2025_df=validation_2025_df,
        calibration_2025_purged=calibration_2025_purged,
        pre_holdout_2023_2025_purged=pre_holdout_2023_2025_purged,
        fold_specs=build_2025_rolling_origin_fold_specs(),
    )


def load_holdout_split(
    source: pl.DataFrame | Path,
    *,
    purpose: HoldoutAccessPurpose,
    projected_columns: Sequence[str] | None = None,
    extra_scanned_module_prefixes: Sequence[str] = (),
) -> pl.DataFrame:
    """Firewalled loader for the Jan-Oct/2026 blind holdout window.

    Raises :class:`HoldoutFirewallError` unless invoked from a registered final
    evaluation or operational replay entry point with zero training, fitting,
    calibration, tuning, or ablation callers anywhere on the active call stack.
    """
    # skip_frames=2 skips capture_active_call_stack and load_holdout_split so
    # call_stack[0] is the immediate caller of load_holdout_split.
    call_stack = capture_active_call_stack(skip_frames=2)
    scanned_prefixes = (*DEFAULT_SCANNED_MODULE_PREFIXES, *extra_scanned_module_prefixes)
    verify_holdout_access(
        purpose=purpose,
        call_stack=call_stack,
        authorized_entrypoints=AUTHORIZED_HOLDOUT_ENTRYPOINTS,
        scanned_module_prefixes=scanned_prefixes,
    )

    if isinstance(source, Path):
        if not source.is_file():
            raise FileNotFoundError(f"Holdout source Parquet file not found: {source}")
        lf = pl.scan_parquet(source)
        schema = lf.collect_schema()
        if "dep_sched_utc" not in schema.names():
            raise InvalidTimestampError(
                f"Holdout source {source} is missing required column 'dep_sched_utc'."
            )
        dep_dtype = schema["dep_sched_utc"]
        if not isinstance(dep_dtype, pl.Datetime) or dep_dtype.time_zone != "UTC":
            raise InvalidTimestampError(
                f"Column 'dep_sched_utc' in {source} must be Datetime(_, 'UTC'); got {dep_dtype!r}."
            )
        if projected_columns is not None:
            lf = lf.select(list(projected_columns))
        null_check = (
            pl.scan_parquet(source)
            .select(pl.col("dep_sched_utc").null_count().alias("n"))
            .collect()["n"][0]
        )
        if int(null_check) > 0:
            raise InvalidTimestampError(
                f"Holdout source {source} contains {int(null_check)} null 'dep_sched_utc' row(s)."
            )
        return lf.filter(
            (pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_START_UTC))
            & (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_END_UTC))
        ).collect()

    _require_utc_datetime_column(source, "dep_sched_utc")
    null_count = source["dep_sched_utc"].null_count()
    if null_count > 0:
        raise InvalidTimestampError(
            f"Holdout source DataFrame contains {null_count} null 'dep_sched_utc' row(s)."
        )
    filtered = source.filter(
        (pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_START_UTC))
        & (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_END_UTC))
    )
    if projected_columns is not None:
        return filtered.select(list(projected_columns))
    return filtered


@dataclass(frozen=True)
class FoldSplitSummary:
    """Metadata-only diagnostic summary for one rolling-origin validation fold."""

    fold_index: int
    fold_label: str
    train_start_utc: str
    departure_cutoff_utc: str
    arrival_completion_cutoff_utc: str
    val_start_utc: str
    val_end_utc: str
    train_count: int
    purged_by_departure_count: int
    purged_by_arrival_tail_count: int
    purged_total_count: int
    validation_count: int
    max_train_arr_act_utc: str | None
    post_cutoff_arrival_leak_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "arrival_completion_cutoff_utc": self.arrival_completion_cutoff_utc,
            "departure_cutoff_utc": self.departure_cutoff_utc,
            "fold_index": self.fold_index,
            "fold_label": self.fold_label,
            "max_train_arr_act_utc": self.max_train_arr_act_utc,
            "post_cutoff_arrival_leak_count": self.post_cutoff_arrival_leak_count,
            "purged_by_arrival_tail_count": self.purged_by_arrival_tail_count,
            "purged_by_departure_count": self.purged_by_departure_count,
            "purged_total_count": self.purged_total_count,
            "train_count": self.train_count,
            "train_start_utc": self.train_start_utc,
            "val_end_utc": self.val_end_utc,
            "val_start_utc": self.val_start_utc,
            "validation_count": self.validation_count,
        }


@dataclass(frozen=True)
class BoundaryPurgeSummary:
    """Metadata-only diagnostic summary for a purged boundary window."""

    label: str
    window_start_utc: str
    departure_cutoff_utc: str
    arrival_completion_cutoff_utc: str
    eval_start_utc: str
    train_count: int
    purged_by_departure_count: int
    purged_by_arrival_tail_count: int
    purged_total_count: int
    purged_rows_arriving_after_cutoff_count: int
    purged_rows_arriving_at_or_after_eval_start_count: int
    max_train_arr_act_utc: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "arrival_completion_cutoff_utc": self.arrival_completion_cutoff_utc,
            "departure_cutoff_utc": self.departure_cutoff_utc,
            "eval_start_utc": self.eval_start_utc,
            "label": self.label,
            "max_train_arr_act_utc": self.max_train_arr_act_utc,
            "purged_by_arrival_tail_count": self.purged_by_arrival_tail_count,
            "purged_by_departure_count": self.purged_by_departure_count,
            "purged_rows_arriving_after_cutoff_count": (
                self.purged_rows_arriving_after_cutoff_count
            ),
            "purged_rows_arriving_at_or_after_eval_start_count": (
                self.purged_rows_arriving_at_or_after_eval_start_count
            ),
            "purged_total_count": self.purged_total_count,
            "train_count": self.train_count,
            "window_start_utc": self.window_start_utc,
        }


@dataclass(frozen=True)
class TemporalSplitReport:
    """Metadata-only split, purge, and reference comparison report (zero DataFrames)."""

    total_clean_rows: int
    out_of_scope_pre_2023_count: int
    initial_train_count: int
    purged_2024_2025_by_departure_count: int
    purged_2024_2025_by_arrival_tail_count: int
    purged_2024_2025_total_count: int
    validation_2025_count: int
    holdout_2026_count: int
    out_of_scope_post_holdout_count: int
    reference_initial_train_approx_count: int
    initial_train_delta_vs_approx: int
    reference_validation_2025_count: int
    validation_2025_delta: int
    reference_holdout_2026_count: int
    holdout_2026_delta: int
    initial_train_max_arr_act_utc: str | None
    initial_train_arrivals_at_or_after_2025_brt_count: int
    initial_train_arrivals_after_2025_cutoff_count: int
    initial_train_arrivals_at_or_after_2025_utc_midnight_info: int
    boundary_2024_2025_purge: BoundaryPurgeSummary
    boundary_2025_2026_pre_holdout_purge: BoundaryPurgeSummary
    boundary_2025_2026_calibration_only_purge: BoundaryPurgeSummary
    rolling_origin_folds: tuple[FoldSplitSummary, ...]
    scheduled_partition_counts: dict[str, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "boundary_2024_2025_purge": self.boundary_2024_2025_purge.to_dict(),
            "boundary_2025_2026_calibration_only_purge": (
                self.boundary_2025_2026_calibration_only_purge.to_dict()
            ),
            "boundary_2025_2026_pre_holdout_purge": (
                self.boundary_2025_2026_pre_holdout_purge.to_dict()
            ),
            "holdout_2026_count": self.holdout_2026_count,
            "holdout_2026_delta": self.holdout_2026_delta,
            "initial_train_arrivals_after_2025_cutoff_count": (
                self.initial_train_arrivals_after_2025_cutoff_count
            ),
            "initial_train_arrivals_at_or_after_2025_brt_count": (
                self.initial_train_arrivals_at_or_after_2025_brt_count
            ),
            "initial_train_arrivals_at_or_after_2025_utc_midnight_info": (
                self.initial_train_arrivals_at_or_after_2025_utc_midnight_info
            ),
            "initial_train_count": self.initial_train_count,
            "initial_train_delta_vs_approx": self.initial_train_delta_vs_approx,
            "initial_train_max_arr_act_utc": self.initial_train_max_arr_act_utc,
            "out_of_scope_post_holdout_count": self.out_of_scope_post_holdout_count,
            "out_of_scope_pre_2023_count": self.out_of_scope_pre_2023_count,
            "purged_2024_2025_by_arrival_tail_count": (self.purged_2024_2025_by_arrival_tail_count),
            "purged_2024_2025_by_departure_count": self.purged_2024_2025_by_departure_count,
            "purged_2024_2025_total_count": self.purged_2024_2025_total_count,
            "reference_holdout_2026_count": self.reference_holdout_2026_count,
            "reference_initial_train_approx_count": self.reference_initial_train_approx_count,
            "reference_validation_2025_count": self.reference_validation_2025_count,
            "rolling_origin_folds": [fold.to_dict() for fold in self.rolling_origin_folds],
            "scheduled_partition_counts": self.scheduled_partition_counts,
            "total_clean_rows": self.total_clean_rows,
            "validation_2025_count": self.validation_2025_count,
            "validation_2025_delta": self.validation_2025_delta,
        }

    def format_text(self) -> str:
        lines: list[str] = [
            "=== Temporal Splits, 48h + Arrival-Cutoff Purge & Holdout Report (BRT) ===",
            f"Total clean rows inspected: {self.total_clean_rows:,}",
            "",
            "--- Top-Level Clean Split Counts vs. SCOPE.md References ---",
            (
                f"  Initial Train (2023-01-01..2024-12-29 BRT): {self.initial_train_count:>10,}  "
                f"(ref ~{self.reference_initial_train_approx_count:,} | "
                f"delta={self.initial_train_delta_vs_approx:+,})"
            ),
            (
                "  2024/2025 Boundary Purged:                  "
                f"{self.purged_2024_2025_total_count:>10,}  "
                f"(dep_48h={self.purged_2024_2025_by_departure_count:,}, "
                f"arr_tail={self.purged_2024_2025_by_arrival_tail_count:,})"
            ),
            (
                f"  Validation (Jan-Dec/2025 BRT, 12 folds):    {self.validation_2025_count:>10,}  "
                f"(ref  {self.reference_validation_2025_count:,} | "
                f"delta={self.validation_2025_delta:+,})"
            ),
            (
                f"  Blind Holdout (Jan-Oct/2026 BRT):           {self.holdout_2026_count:>10,}  "
                f"(ref  {self.reference_holdout_2026_count:,} | "
                f"delta={self.holdout_2026_delta:+,})"
            ),
            (
                f"  Out-of-scope (<2023 / >=2026-11-01 BRT):    "
                f"{self.out_of_scope_pre_2023_count:>4,} / "
                f"{self.out_of_scope_post_holdout_count:<5,}"
            ),
            "",
            "--- Initial Training Arrival Anti-Leakage Diagnostics ---",
            f"  max(arr_act_utc) in Initial Train:          {self.initial_train_max_arr_act_utc}",
            (
                "  Arrivals > 2024-12-31 22:00 BRT (cutoff):   "
                f"{self.initial_train_arrivals_after_2025_cutoff_count}"
            ),
            (
                "  Arrivals >= 2025-01-01 00:00 BRT:           "
                f"{self.initial_train_arrivals_at_or_after_2025_brt_count}"
            ),
            (
                "  Arrivals >= 2025-01-01 00:00 UTC (info):    "
                f"{self.initial_train_arrivals_at_or_after_2025_utc_midnight_info}"
            ),
            "",
            "--- 2025 Rolling-Origin Expanding Folds (Folds 01..12) ---",
        ]
        for fold in self.rolling_origin_folds:
            lines.append(
                f"  Fold {fold.fold_index:02d} ({fold.fold_label}): "
                f"train={fold.train_count:>9,} | "
                f"purged={fold.purged_total_count:>5,} "
                f"(dep={fold.purged_by_departure_count:>5,}, "
                f"arr_tail={fold.purged_by_arrival_tail_count:>2,}) | "
                f"val={fold.validation_count:>6,} | "
                f"max_arr={fold.max_train_arr_act_utc}"
            )
        p2526 = self.boundary_2025_2026_pre_holdout_purge
        c2526 = self.boundary_2025_2026_calibration_only_purge
        lines.extend(
            [
                "",
                "--- 2025/2026 Boundary Purge (Pre-Holdout & Calibration Fit Safety) ---",
                (
                    f"  2023-2025 Purged Pre-Holdout Fit: train={p2526.train_count:,} | "
                    f"purged={p2526.purged_total_count:,} "
                    f"(dep={p2526.purged_by_departure_count:,}, "
                    f"arr_tail={p2526.purged_by_arrival_tail_count:,} | "
                    f"cross_2026_brt={p2526.purged_rows_arriving_at_or_after_eval_start_count:,}, "
                    f"cross_cutoff={p2526.purged_rows_arriving_after_cutoff_count:,})"
                ),
                (
                    f"  2025-Only Purged Calibration Fit: train={c2526.train_count:,} | "
                    f"purged={c2526.purged_total_count:,} | "
                    f"max_arr={c2526.max_train_arr_act_utc}"
                ),
            ]
        )
        if self.scheduled_partition_counts is not None:
            lines.extend(
                [
                    "",
                    "--- Scheduled Population (vra_scheduled, incl. CANCELADO) ---",
                    "  "
                    + " | ".join(f"{k}={v:,}" for k, v in self.scheduled_partition_counts.items()),
                ]
            )
        return "\n".join(lines)


def _summarize_boundary_purge(mat: PurgedSplitMaterialization) -> BoundaryPurgeSummary:
    spec = mat.purge_spec
    purged_after_cutoff = (
        mat.purged_df.filter(
            pl.col("arr_act_utc") > _utc_lit(spec.arrival_completion_cutoff_utc)
        ).height
        if mat.purged_df.height > 0
        else 0
    )
    purged_at_or_after_eval = (
        mat.purged_df.filter(pl.col("arr_act_utc") >= _utc_lit(spec.eval_start_utc)).height
        if mat.purged_df.height > 0
        else 0
    )
    return BoundaryPurgeSummary(
        label=mat.label,
        window_start_utc=mat.window_start_utc.isoformat(),
        departure_cutoff_utc=spec.departure_cutoff_utc.isoformat(),
        arrival_completion_cutoff_utc=spec.arrival_completion_cutoff_utc.isoformat(),
        eval_start_utc=spec.eval_start_utc.isoformat(),
        train_count=mat.train_count,
        purged_by_departure_count=mat.purged_by_departure_count,
        purged_by_arrival_tail_count=mat.purged_by_arrival_tail_count,
        purged_total_count=mat.purged_total_count,
        purged_rows_arriving_after_cutoff_count=purged_after_cutoff,
        purged_rows_arriving_at_or_after_eval_start_count=purged_at_or_after_eval,
        max_train_arr_act_utc=_format_optional_utc(mat.max_train_arr_act_utc),
    )


def summarize_temporal_splits(
    clean_df: pl.DataFrame,
    *,
    scheduled_df: pl.DataFrame | None = None,
) -> TemporalSplitReport:
    """Verify split/purge invariants and return metadata-only aggregate counts.

    Inspects only ``dep_sched_utc`` and ``arr_act_utc`` on ``clean_df`` (and
    ``dep_sched_utc`` on ``scheduled_df`` when provided). Never returns row-level
    DataFrames and never reads 2026 target or delay columns.
    """
    _require_utc_datetime_column(clean_df, "dep_sched_utc")
    _require_utc_datetime_column(clean_df, "arr_act_utc")

    projected_clean = clean_df.select(["dep_sched_utc", "arr_act_utc"])
    partitioned = assign_split_partition(projected_clean)

    def _count_part(df: pl.DataFrame, part: SplitPartition) -> int:
        return int(df.filter(pl.col("split_partition") == part.value).height)

    pre_2023_count = _count_part(partitioned, SplitPartition.OUT_OF_SCOPE_PRE_2023)
    val_2025_count = _count_part(partitioned, SplitPartition.VALIDATION)
    holdout_2026_count = _count_part(partitioned, SplitPartition.HOLDOUT)
    post_holdout_count = _count_part(partitioned, SplitPartition.OUT_OF_SCOPE_POST_HOLDOUT)

    dev_splits = load_development_splits(projected_clean)
    init_mat = dev_splits.initial_train

    init_arr_ge_brt = init_mat.train_df.filter(
        pl.col("arr_act_utc") >= _utc_lit(VALIDATION_START_UTC)
    ).height
    init_arr_gt_cutoff = init_mat.train_df.filter(
        pl.col("arr_act_utc") > _utc_lit(init_mat.purge_spec.arrival_completion_cutoff_utc)
    ).height
    init_arr_ge_utc_midnight_info = init_mat.train_df.filter(
        pl.col("arr_act_utc") >= _utc_lit(_UTC_2025_NEW_YEAR_MIDNIGHT)
    ).height

    fold_summaries: list[FoldSplitSummary] = []
    for fold_data in dev_splits.iter_rolling_origin_folds():
        f_spec = fold_data.fold_spec
        t_mat = fold_data.train_materialization
        leak_cnt = t_mat.train_df.filter(
            pl.col("arr_act_utc") > _utc_lit(f_spec.purge_spec.arrival_completion_cutoff_utc)
        ).height
        fold_summaries.append(
            FoldSplitSummary(
                fold_index=f_spec.fold_index,
                fold_label=f_spec.fold_label,
                train_start_utc=f_spec.train_start_utc.isoformat(),
                departure_cutoff_utc=f_spec.purge_spec.departure_cutoff_utc.isoformat(),
                arrival_completion_cutoff_utc=(
                    f_spec.purge_spec.arrival_completion_cutoff_utc.isoformat()
                ),
                val_start_utc=f_spec.val_start_utc.isoformat(),
                val_end_utc=f_spec.val_end_utc.isoformat(),
                train_count=t_mat.train_count,
                purged_by_departure_count=t_mat.purged_by_departure_count,
                purged_by_arrival_tail_count=t_mat.purged_by_arrival_tail_count,
                purged_total_count=t_mat.purged_total_count,
                validation_count=fold_data.val_df.height,
                max_train_arr_act_utc=_format_optional_utc(t_mat.max_train_arr_act_utc),
                post_cutoff_arrival_leak_count=leak_cnt,
            )
        )

    sched_counts: dict[str, int] | None = None
    if scheduled_df is not None:
        _require_utc_datetime_column(scheduled_df, "dep_sched_utc")
        sched_part = assign_split_partition(scheduled_df.select(["dep_sched_utc"]))
        sched_counts = {part.value: _count_part(sched_part, part) for part in SplitPartition}

    return TemporalSplitReport(
        total_clean_rows=projected_clean.height,
        out_of_scope_pre_2023_count=pre_2023_count,
        initial_train_count=init_mat.train_count,
        purged_2024_2025_by_departure_count=init_mat.purged_by_departure_count,
        purged_2024_2025_by_arrival_tail_count=init_mat.purged_by_arrival_tail_count,
        purged_2024_2025_total_count=init_mat.purged_total_count,
        validation_2025_count=val_2025_count,
        holdout_2026_count=holdout_2026_count,
        out_of_scope_post_holdout_count=post_holdout_count,
        reference_initial_train_approx_count=REFERENCE_INITIAL_TRAIN_APPROX_COUNT,
        initial_train_delta_vs_approx=(init_mat.train_count - REFERENCE_INITIAL_TRAIN_APPROX_COUNT),
        reference_validation_2025_count=REFERENCE_VALIDATION_2025_COUNT,
        validation_2025_delta=val_2025_count - REFERENCE_VALIDATION_2025_COUNT,
        reference_holdout_2026_count=REFERENCE_HOLDOUT_2026_COUNT,
        holdout_2026_delta=holdout_2026_count - REFERENCE_HOLDOUT_2026_COUNT,
        initial_train_max_arr_act_utc=_format_optional_utc(init_mat.max_train_arr_act_utc),
        initial_train_arrivals_at_or_after_2025_brt_count=init_arr_ge_brt,
        initial_train_arrivals_after_2025_cutoff_count=init_arr_gt_cutoff,
        initial_train_arrivals_at_or_after_2025_utc_midnight_info=init_arr_ge_utc_midnight_info,
        boundary_2024_2025_purge=_summarize_boundary_purge(init_mat),
        boundary_2025_2026_pre_holdout_purge=_summarize_boundary_purge(
            dev_splits.pre_holdout_2023_2025_purged
        ),
        boundary_2025_2026_calibration_only_purge=_summarize_boundary_purge(
            dev_splits.calibration_2025_purged
        ),
        rolling_origin_folds=tuple(fold_summaries),
        scheduled_partition_counts=sched_counts,
    )


def summarize_temporal_splits_from_parquet(
    clean_parquet_path: Path,
    *,
    scheduled_parquet_path: Path | None = None,
    output_json_path: Path | None = None,
) -> TemporalSplitReport:
    """Summarize splits from Parquet using minimal column projection.

    Projects only ``["dep_sched_utc", "arr_act_utc"]`` from ``vra_clean.parquet``
    (and ``["dep_sched_utc"]`` from ``vra_scheduled.parquet``) via
    ``pl.scan_parquet`` so 2026 delay and target columns are never loaded into
    memory.
    """
    if not clean_parquet_path.is_file():
        raise FileNotFoundError(f"Clean VRA Parquet file not found: {clean_parquet_path}")

    clean_projected = (
        pl.scan_parquet(clean_parquet_path).select(["dep_sched_utc", "arr_act_utc"]).collect()
    )
    sched_projected: pl.DataFrame | None = None
    if scheduled_parquet_path is not None and scheduled_parquet_path.is_file():
        sched_projected = (
            pl.scan_parquet(scheduled_parquet_path).select(["dep_sched_utc"]).collect()
        )

    report = summarize_temporal_splits(clean_projected, scheduled_df=sched_projected)
    if output_json_path is not None:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"
        tmp_path = output_json_path.with_name(f"{output_json_path.name}.tmp")
        tmp_path.write_text(serialized, encoding="utf-8")
        os.replace(tmp_path, output_json_path)
    return report
