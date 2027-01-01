"""Authorized entry points for reading the Jan-Oct/2026 blind holdout split.

These three functions are the **only** callers registered in
:data:`flight_ml.infrastructure.data.splits.AUTHORIZED_HOLDOUT_ENTRYPOINTS`:

1. :func:`load_holdout_for_final_evaluation` — for one-shot blind holdout
   scoring (``M1-14``) and frozen evaluation scenario selection (``M3-02``).
   Requires an explicit ``confirm_final_evaluation=True`` confirmation and emits
   a warning-level structured JSON audit log.
2. :func:`load_holdout_for_replay` — for the operational 2026 crisis replay
   service (``M2-02`` / ``M2-05`` / ``M2-06``). Compatible with both
   ``vra_scheduled.parquet`` and ``vra_clean.parquet``, projecting and stripping
   all post-cutoff outcome and target columns
   (:data:`FORBIDDEN_POST_CUTOFF_FEATURE_NAMES`) so replay target batches and
   backup searches never observe hindsight outcomes.
3. :func:`build_replay_point_in_time_feature_index` — dedicated,
   firewall-audited point-in-time telemetry reader scoped strictly to
   constructing an immutable :class:`PointInTimeFeatureIndex` for authorized
   2026 replay serving (``M2-02``). Encapsulates historical 2023-2026 movement
   and 48 h-buffered cancellation telemetry strictly inside
   :class:`PointInTimeFeatureIndex` (never returning raw 2026 outcome
   DataFrames, never calling :func:`load_holdout_for_final_evaluation`, and
   never leaving the replay feature index truncated at ``2025-12-31``).

Note:
    Even when called through these entry points, :func:`load_holdout_split`
    walks the full active Python call stack via ``sys._getframe()`` and raises
    :class:`HoldoutFirewallError` if any training, fitting, calibration,
    hyperparameter-tuning, rolling-origin, or ablation frame is an ancestor.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from common.logging import StructuredLogger
from flight_ml.domain import (
    FEATURE_REGISTRY_V1,
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    HOLDOUT_END_UTC,
    HOLDOUT_START_UTC,
    TRAIN_START_UTC,
    FeatureRegistry,
    HoldoutAccessPurpose,
    HoldoutFirewallError,
    InvalidTimestampError,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import (
    AERODROMES_BR_FILENAME,
    HOLIDAYS_BR_FILENAME,
    METAR_BR_FILENAME,
)
from flight_ml.infrastructure.data.splits import load_holdout_split
from flight_ml.infrastructure.data.vra_sanitizer import (
    VRA_CLEAN_FILENAME,
    VRA_SCHEDULED_FILENAME,
)
from flight_ml.infrastructure.features.point_in_time import (
    PointInTimeFeatureIndex,
    build_point_in_time_feature_index,
)

_FIREWALL_AUDIT_LOGGER = StructuredLogger(
    logging.getLogger("flight_disruption.ml_engine.holdout_firewall"),
    service="ml-engine",
)

# Minimal telemetry columns required strictly to construct PointInTimeFeatureIndex
# for authorized 2026 operational replay serving (never exposed to API/use cases).
REPLAY_CLEAN_TELEMETRY_COLUMNS: tuple[str, ...] = (
    "flight_key",
    "airline_icao",
    "origin_icao",
    "dest_icao",
    "dep_sched_utc",
    "dep_act_utc",
    "arr_act_utc",
    "dep_delay_min",
    "arr_delay_min",
)

REPLAY_SCHEDULED_TELEMETRY_COLUMNS: tuple[str, ...] = (
    "flight_key",
    "airline_icao",
    "origin_icao",
    "dest_icao",
    "dep_sched_utc",
    "arr_sched_utc",
    "is_cancelled",
)


def _safe_pre_cutoff_columns(column_names: Sequence[str]) -> list[str]:
    """Filter out all post-cutoff outcome, cancellation, status, and target columns."""
    return [col for col in column_names if col.lower() not in FORBIDDEN_POST_CUTOFF_FEATURE_NAMES]


def _load_dev_telemetry_window(
    source: pl.DataFrame | Path,
    *,
    required_columns: tuple[str, ...],
    table_label: str,
) -> pl.DataFrame:
    """Read ``[TRAIN_START_UTC, HOLDOUT_START_UTC)`` telemetry rows with minimal projection."""
    utc_train_start = pl.lit(TRAIN_START_UTC, dtype=pl.Datetime("us", "UTC"))
    utc_holdout_start = pl.lit(HOLDOUT_START_UTC, dtype=pl.Datetime("us", "UTC"))

    if isinstance(source, Path):
        if not source.is_file():
            raise FileNotFoundError(f"{table_label} Parquet file not found: {source}")
        lf = pl.scan_parquet(source)
        schema = lf.collect_schema()
        missing = [c for c in required_columns if c not in schema.names()]
        if missing:
            raise ValueError(
                f"{table_label} at {source} is missing required column(s): {', '.join(missing)}"
            )
        dep_dtype = schema["dep_sched_utc"]
        if not isinstance(dep_dtype, pl.Datetime) or dep_dtype.time_zone != "UTC":
            raise InvalidTimestampError(
                f"Column 'dep_sched_utc' in {source} must be Datetime(_, 'UTC'); got {dep_dtype!r}."
            )
        return (
            lf.select(list(required_columns))
            .filter(
                (pl.col("dep_sched_utc") >= utc_train_start)
                & (pl.col("dep_sched_utc") < utc_holdout_start)
            )
            .collect()
        )

    missing = [c for c in required_columns if c not in source.columns]
    if missing:
        raise ValueError(
            f"{table_label} DataFrame is missing required column(s): {', '.join(missing)}"
        )
    dep_dtype = source.schema["dep_sched_utc"]
    if not isinstance(dep_dtype, pl.Datetime) or dep_dtype.time_zone != "UTC":
        raise InvalidTimestampError(
            f"Column 'dep_sched_utc' in {table_label} must be Datetime(_, 'UTC'); "
            f"got {dep_dtype!r}."
        )
    return source.select(list(required_columns)).filter(
        (pl.col("dep_sched_utc") >= utc_train_start) & (pl.col("dep_sched_utc") < utc_holdout_start)
    )


def _load_replay_metar_window(metar_source: pl.DataFrame | Path) -> pl.DataFrame:
    """Load METAR observations strictly below ``HOLDOUT_END_UTC``."""
    utc_holdout_end = pl.lit(HOLDOUT_END_UTC, dtype=pl.Datetime("us", "UTC"))
    if isinstance(metar_source, Path):
        if not metar_source.is_file():
            raise FileNotFoundError(f"METAR Parquet file not found: {metar_source}")
        lf = pl.scan_parquet(metar_source)
        schema = lf.collect_schema()
        if "valid_utc" not in schema.names():
            raise InvalidTimestampError(
                f"METAR source {metar_source} is missing required column 'valid_utc'."
            )
        return lf.filter(pl.col("valid_utc") < utc_holdout_end).collect()

    if "valid_utc" not in metar_source.columns:
        raise InvalidTimestampError("METAR DataFrame is missing required column 'valid_utc'.")
    return metar_source.filter(pl.col("valid_utc") < utc_holdout_end)


def _load_static_reference(source: pl.DataFrame | Path, *, table_label: str) -> pl.DataFrame:
    if isinstance(source, Path):
        if not source.is_file():
            raise FileNotFoundError(f"{table_label} Parquet file not found: {source}")
        return pl.read_parquet(source)
    return source


def load_holdout_for_final_evaluation(
    clean_source: pl.DataFrame | Path,
    *,
    confirm_final_evaluation: bool = False,
    extra_scanned_module_prefixes: Sequence[str] = (),
) -> pl.DataFrame:
    """Authorized final-evaluation entry point for reading the 2026 blind holdout.

    Args:
        clean_source: Path to ``vra_clean.parquet`` or an in-memory clean VRA
            DataFrame.
        confirm_final_evaluation: Must be explicitly set to ``True`` to make
            reading holdout outcomes a deliberate, visible act.
        extra_scanned_module_prefixes: Optional extra top-level module prefixes
            scanned for forbidden training callers (used in dynamic-module tests).

    Returns:
        Polars DataFrame filtered strictly to ``[2026-01-01 00:00 BRT,
        2026-11-01 00:00 BRT)``.

    Raises:
        HoldoutFirewallError: If ``confirm_final_evaluation`` is not ``True`` or
            if any training/calibration/tuning/ablation frame is on the stack.
    """
    if not isinstance(confirm_final_evaluation, bool) or not confirm_final_evaluation:
        raise HoldoutFirewallError(
            "Final holdout evaluation requires explicit confirmation "
            "(confirm_final_evaluation=True)."
        )

    holdout_df = load_holdout_split(
        clean_source,
        purpose=HoldoutAccessPurpose.FINAL_EVALUATION,
        extra_scanned_module_prefixes=extra_scanned_module_prefixes,
    )
    source_kind = str(clean_source) if isinstance(clean_source, Path) else "in_memory_dataframe"
    _FIREWALL_AUDIT_LOGGER.warning(
        "holdout_final_evaluation_accessed",
        purpose=HoldoutAccessPurpose.FINAL_EVALUATION.value,
        row_count=holdout_df.height,
        source=source_kind,
    )
    return holdout_df


def load_holdout_for_replay(
    source: pl.DataFrame | Path,
    *,
    extra_scanned_module_prefixes: Sequence[str] = (),
) -> pl.DataFrame:
    """Authorized operational-replay entry point for the 2026 blind holdout.

    Works identically on ``vra_scheduled.parquet`` (recommended for ``M2-05`` so
    later-cancelled flights remain in the scheduled population without hindsight
    filtering) and ``vra_clean.parquet``, stripping every post-cutoff outcome,
    cancellation, status, justification, and target column before returning.
    """
    projected_cols: list[str] | None = None
    if isinstance(source, Path) and source.is_file():
        schema_names = pl.scan_parquet(source).collect_schema().names()
        projected_cols = _safe_pre_cutoff_columns(schema_names)

    holdout_df = load_holdout_split(
        source,
        purpose=HoldoutAccessPurpose.OPERATIONAL_REPLAY,
        projected_columns=projected_cols,
        extra_scanned_module_prefixes=extra_scanned_module_prefixes,
    )

    cols_to_drop = [
        col for col in holdout_df.columns if col.lower() in FORBIDDEN_POST_CUTOFF_FEATURE_NAMES
    ]
    if cols_to_drop:
        holdout_df = holdout_df.drop(cols_to_drop)

    source_kind = str(source) if isinstance(source, Path) else "in_memory_dataframe"
    _FIREWALL_AUDIT_LOGGER.info(
        "holdout_replay_accessed",
        purpose=HoldoutAccessPurpose.OPERATIONAL_REPLAY.value,
        row_count=holdout_df.height,
        columns=list(holdout_df.columns),
        source=source_kind,
    )
    return holdout_df


def build_replay_point_in_time_feature_index(
    *,
    clean_source: pl.DataFrame | Path,
    scheduled_source: pl.DataFrame | Path,
    metar_source: pl.DataFrame | Path,
    aerodromes_source: pl.DataFrame | Path,
    holidays_source: pl.DataFrame | Path,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    extra_scanned_module_prefixes: Sequence[str] = (),
) -> PointInTimeFeatureIndex:
    """Firewall-audited point-in-time telemetry reader for 2026 operational replay serving.

    Scoped strictly to constructing an immutable :class:`PointInTimeFeatureIndex`
    covering ``[2023-01-01 00:00 BRT, 2026-11-01 00:00 BRT)`` so 2026 crisis-day
    replays compute causal T-2 h network-cascade and historical-rate features
    from real completed 2026 movement telemetry (never truncated at ``2025-12-31``).

    Firewall guarantees:
    - Never exposes raw 2026 outcome DataFrames to callers (returns only
      :class:`PointInTimeFeatureIndex`, whose queries strictly enforce
      ``observed_at_utc <= cutoff_utc`` and exact ``flight_key`` self-exclusion).
    - Never calls :func:`load_holdout_for_final_evaluation`.
    - Enforces the full-stack ``sys._getframe()`` holdout firewall via
      :func:`load_holdout_split` (blocking any training, calibration, tuning,
      rolling-origin, or ablation ancestor).
    - Excludes post-Oct/2026 records (``>= HOLDOUT_END_UTC``) from all empirical
      streams while retaining full static ``aerodromes_br`` and ``holidays_br``.
    """
    dev_clean = _load_dev_telemetry_window(
        clean_source,
        required_columns=REPLAY_CLEAN_TELEMETRY_COLUMNS,
        table_label="vra_clean",
    )
    dev_sched = _load_dev_telemetry_window(
        scheduled_source,
        required_columns=REPLAY_SCHEDULED_TELEMETRY_COLUMNS,
        table_label="vra_scheduled",
    )

    holdout_clean = load_holdout_split(
        clean_source,
        purpose=HoldoutAccessPurpose.OPERATIONAL_REPLAY,
        projected_columns=REPLAY_CLEAN_TELEMETRY_COLUMNS,
        extra_scanned_module_prefixes=extra_scanned_module_prefixes,
    )
    holdout_sched = load_holdout_split(
        scheduled_source,
        purpose=HoldoutAccessPurpose.OPERATIONAL_REPLAY,
        projected_columns=REPLAY_SCHEDULED_TELEMETRY_COLUMNS,
        extra_scanned_module_prefixes=extra_scanned_module_prefixes,
    )

    metar_df = _load_replay_metar_window(metar_source)
    aerodromes_df = _load_static_reference(aerodromes_source, table_label="aerodromes_br")
    holidays_df = _load_static_reference(holidays_source, table_label="holidays_br")

    history_clean = pl.concat([dev_clean, holdout_clean], how="vertical_relaxed")
    history_scheduled = pl.concat([dev_sched, holdout_sched], how="vertical_relaxed")

    index = build_point_in_time_feature_index(
        history_clean=history_clean,
        history_scheduled=history_scheduled,
        metar_df=metar_df,
        aerodromes_df=aerodromes_df,
        holidays_df=holidays_df,
        registry=registry,
    )

    _FIREWALL_AUDIT_LOGGER.info(
        "holdout_replay_telemetry_index_built",
        purpose=HoldoutAccessPurpose.OPERATIONAL_REPLAY.value,
        dev_clean_rows=dev_clean.height,
        holdout_clean_rows=holdout_clean.height,
        dev_scheduled_rows=dev_sched.height,
        holdout_scheduled_rows=holdout_sched.height,
        metar_rows=metar_df.height,
        feature_registry_version=registry.version,
        clean_source=str(clean_source) if isinstance(clean_source, Path) else "in_memory_dataframe",
        scheduled_source=(
            str(scheduled_source) if isinstance(scheduled_source, Path) else "in_memory_dataframe"
        ),
    )
    return index


def build_replay_point_in_time_feature_index_from_interim(
    interim_dir: Path,
    *,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    extra_scanned_module_prefixes: Sequence[str] = (),
) -> PointInTimeFeatureIndex:
    """Build the firewall-audited 2026 replay feature index from interim Parquet files."""
    resolved = interim_dir.resolve()
    clean_path = resolved / VRA_CLEAN_FILENAME
    sched_path = resolved / VRA_SCHEDULED_FILENAME
    metar_path = resolved / METAR_BR_FILENAME
    aero_path = resolved / AERODROMES_BR_FILENAME
    hol_path = resolved / HOLIDAYS_BR_FILENAME

    for required_file in (clean_path, sched_path, metar_path, aero_path, hol_path):
        if not required_file.is_file():
            raise FileNotFoundError(f"Required interim Parquet file not found: {required_file}")

    return build_replay_point_in_time_feature_index(
        clean_source=clean_path,
        scheduled_source=sched_path,
        metar_source=metar_path,
        aerodromes_source=aero_path,
        holidays_source=hol_path,
        registry=registry,
        extra_scanned_module_prefixes=extra_scanned_module_prefixes,
    )
