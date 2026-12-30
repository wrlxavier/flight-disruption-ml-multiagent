"""Deterministic materialization of holdout-free 2023-2025 feature matrices (`make features`).

Produces strictly separated, git-ignored Parquet artifacts under ``data/processed/``:
- ``features_train_2023_2024.parquet`` — dual-purged initial training matrix
  (``flight_key`` + 77 registered causal features; zero target/outcome columns).
- ``features_bridge_2024_purge.parquet`` — 2024-12-30..31 BRT boundary rows
  purged from Fold 1 / initial train, retained separately for Folds 2-12 in
  ``M1-08`` / ``M1-09`` rolling-origin validation.
- ``features_val_2025.parquet`` — 2025 validation matrix (12 expanding folds).
- ``targets_dev_2023_2025.parquet`` — strictly separate companion targets and
  split timestamps (``flight_key``, ``dep_sched_utc``, ``cutoff_utc``,
  ``arr_act_utc``, ``arr_delay_min``, ``y_sev60``, ``y_sev45``, ``y_del15``,
  ``split_partition``), computed directly from ``flight_ml.domain.targets``
  constants.
- ``feature_matrix_manifest.json`` — deterministic lineage, SHA-256 content
  hashes, registry metadata, and ``holdout_rows_accessed: 0`` audit record.

Holdout Firewall Guarantee:
    Empirical temporal tables (``vra_clean``, ``vra_scheduled``, ``metar_br``)
    are filtered strictly below ``HOLDOUT_START_UTC`` (2026-01-01 00:00 BRT)
    up front so zero 2026 holdout rows are ever accessed. Static/deterministic
    reference tables (``aerodromes_br``, ``holidays_br``) are **never**
    truncated at ``HOLDOUT_START_UTC`` so late-December 2025 flights see the
    statutory ``2026-01-01`` holiday (preserving cross-year train/serve parity).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl

from flight_ml.domain import (
    CANCELLATION_RESOLUTION_BUFFER,
    CAUSAL_CUTOFF_HORIZON,
    FEATURE_REGISTRY_V1,
    FLIGHT_KEY_COLUMN,
    HOLDOUT_START_UTC,
    LIVE_FEED_LAG,
    METAR_ASOF_TOLERANCE,
    TARGET_DEFINITIONS,
    TRAIN_START_UTC,
    FeatureRegistry,
    FeatureStep,
    InvalidSnapshotError,
    SplitLeakageError,
    SplitPartition,
    TargetName,
    build_initial_train_purge_spec,
    validate_history_lag,
    validate_metar_tolerance,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import (
    AERODROMES_BR_FILENAME,
    HOLIDAYS_BR_FILENAME,
)
from flight_ml.infrastructure.data.manifest import DEFAULT_MANIFEST_REL_PATH
from flight_ml.infrastructure.data.splits import (
    assert_zero_training_arrival_leakage,
    assign_split_partition,
    load_development_splits,
)
from flight_ml.infrastructure.data.vra_sanitizer import (
    VRA_CLEAN_FILENAME,
    VRA_SCHEDULED_FILENAME,
    compute_dataframe_content_hash,
)
from flight_ml.infrastructure.features.point_in_time import (
    build_point_in_time_feature_index,
    build_point_in_time_features,
    validate_feature_matrix,
)

FEATURES_TRAIN_FILENAME = "features_train_2023_2024.parquet"
FEATURES_BRIDGE_FILENAME = "features_bridge_2024_purge.parquet"
FEATURES_VAL_2025_FILENAME = "features_val_2025.parquet"
TARGETS_DEV_FILENAME = "targets_dev_2023_2025.parquet"
FEATURE_MATRIX_MANIFEST_FILENAME = "feature_matrix_manifest.json"

TARGET_TABLE_COLUMNS: tuple[str, ...] = (
    FLIGHT_KEY_COLUMN,
    "dep_sched_utc",
    "cutoff_utc",
    "arr_act_utc",
    "arr_delay_min",
    TargetName.Y_SEV60.value,
    TargetName.Y_SEV45.value,
    TargetName.Y_DEL15.value,
    "split_partition",
)


def _atomic_write_parquet(df: pl.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".tmp")
    df.rechunk().write_parquet(tmp_path)
    os.replace(tmp_path, destination)


def _atomic_write_json(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, destination)


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass(frozen=True)
class MatrixArtifactSummary:
    """Metadata and content-hash record for one materialized Parquet artifact."""

    filename: str
    row_count: int
    column_count: int
    columns: tuple[str, ...]
    content_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "column_count": self.column_count,
            "columns": list(self.columns),
            "content_sha256": self.content_sha256,
            "filename": self.filename,
            "row_count": self.row_count,
        }


@dataclass(frozen=True)
class FeatureMaterializationReport:
    """Complete lineage and zero-leakage verification report for ``make features``."""

    feature_registry_version: str
    feature_registry_schema_hash: str
    feature_count: int
    step1_feature_count: int
    step2_feature_count: int
    step3_feature_count: int
    history_lag_days: float
    cancellation_min_resolution_buffer_hours: float
    metar_tolerance_hours: float
    holdout_rows_accessed: int
    initial_train_arrival_leaks: int
    forbidden_columns_in_feature_matrices: int
    development_clean_rows: int
    development_scheduled_rows: int
    development_metar_rows: int
    train_matrix: MatrixArtifactSummary
    bridge_matrix: MatrixArtifactSummary
    val_2025_matrix: MatrixArtifactSummary
    targets_table: MatrixArtifactSummary
    data_manifest_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bridge_matrix": self.bridge_matrix.to_dict(),
            "cancellation_min_resolution_buffer_hours": (
                self.cancellation_min_resolution_buffer_hours
            ),
            "data_manifest_sha256": self.data_manifest_sha256,
            "development_clean_rows": self.development_clean_rows,
            "development_metar_rows": self.development_metar_rows,
            "development_scheduled_rows": self.development_scheduled_rows,
            "feature_count": self.feature_count,
            "feature_registry_schema_hash": self.feature_registry_schema_hash,
            "feature_registry_version": self.feature_registry_version,
            "forbidden_columns_in_feature_matrices": self.forbidden_columns_in_feature_matrices,
            "history_lag_days": self.history_lag_days,
            "holdout_rows_accessed": self.holdout_rows_accessed,
            "initial_train_arrival_leaks": self.initial_train_arrival_leaks,
            "metar_tolerance_hours": self.metar_tolerance_hours,
            "step1_feature_count": self.step1_feature_count,
            "step2_feature_count": self.step2_feature_count,
            "step3_feature_count": self.step3_feature_count,
            "targets_table": self.targets_table.to_dict(),
            "train_matrix": self.train_matrix.to_dict(),
            "val_2025_matrix": self.val_2025_matrix.to_dict(),
        }

    def format_text(self) -> str:
        lines = [
            "=== Causal T-2 h Feature Matrix Materialization Report (2023-2025 Dev Only) ===",
            f"Feature registry:      {self.feature_registry_version} "
            f"(schema_hash={self.feature_registry_schema_hash[:16]}...)",
            f"Feature counts:        Step 1={self.step1_feature_count} | "
            f"Step 2={self.step2_feature_count} | Step 3={self.step3_feature_count}",
            f"Causal parameters:     history_lag={self.history_lag_days:g}d | "
            f"cancel_buffer={self.cancellation_min_resolution_buffer_hours:g}h | "
            f"metar_tolerance={self.metar_tolerance_hours:g}h",
            f"Holdout rows accessed: {self.holdout_rows_accessed} (strict < 2026-01-01 BRT)",
            f"Initial-train leaks:   {self.initial_train_arrival_leaks}",
            f"Forbidden matrix cols: {self.forbidden_columns_in_feature_matrices}",
            "",
            "--- Materialized Artifacts ---",
            (
                f"  {self.train_matrix.filename:36s} rows={self.train_matrix.row_count:>10,}  "
                f"cols={self.train_matrix.column_count:>2}  "
                f"sha256={self.train_matrix.content_sha256[:16]}..."
            ),
            (
                f"  {self.bridge_matrix.filename:36s} rows={self.bridge_matrix.row_count:>10,}  "
                f"cols={self.bridge_matrix.column_count:>2}  "
                f"sha256={self.bridge_matrix.content_sha256[:16]}..."
            ),
            (
                f"  {self.val_2025_matrix.filename:36s} "
                f"rows={self.val_2025_matrix.row_count:>10,}  "
                f"cols={self.val_2025_matrix.column_count:>2}  "
                f"sha256={self.val_2025_matrix.content_sha256[:16]}..."
            ),
            (
                f"  {self.targets_table.filename:36s} rows={self.targets_table.row_count:>10,}  "
                f"cols={self.targets_table.column_count:>2}  "
                f"sha256={self.targets_table.content_sha256[:16]}..."
            ),
        ]
        return "\n".join(lines)


def _build_targets_table(dev_df: pl.DataFrame) -> pl.DataFrame:
    """Build separate targets/split table using domain target thresholds directly."""
    sev60_thresh = TARGET_DEFINITIONS[TargetName.Y_SEV60].threshold_minutes
    sev45_thresh = TARGET_DEFINITIONS[TargetName.Y_SEV45].threshold_minutes
    del15_thresh = TARGET_DEFINITIONS[TargetName.Y_DEL15].threshold_minutes
    cutoff_offset_us = (
        CAUSAL_CUTOFF_HORIZON.days * 86_400_000_000
        + CAUSAL_CUTOFF_HORIZON.seconds * 1_000_000
        + CAUSAL_CUTOFF_HORIZON.microseconds
    )

    partitioned = assign_split_partition(dev_df)
    disallowed_partitions = partitioned.filter(
        pl.col("split_partition").is_in(
            [
                SplitPartition.HOLDOUT.value,
                SplitPartition.OUT_OF_SCOPE_PRE_2023.value,
                SplitPartition.OUT_OF_SCOPE_POST_HOLDOUT.value,
            ]
        )
    ).height
    if disallowed_partitions > 0:
        raise SplitLeakageError(
            f"Development targets table contains {disallowed_partitions} holdout or "
            "out-of-scope row(s)."
        )

    return (
        partitioned.select(
            pl.col(FLIGHT_KEY_COLUMN).cast(pl.String),
            pl.col("dep_sched_utc").cast(pl.Datetime("us", "UTC")),
            (
                pl.col("dep_sched_utc").cast(pl.Datetime("us", "UTC"))
                - pl.duration(microseconds=cutoff_offset_us)
            ).alias("cutoff_utc"),
            pl.col("arr_act_utc").cast(pl.Datetime("us", "UTC")),
            pl.col("arr_delay_min").cast(pl.Int64),
            (pl.col("arr_delay_min").cast(pl.Float64) > float(sev60_thresh))
            .cast(pl.Int8)
            .alias(TargetName.Y_SEV60.value),
            (pl.col("arr_delay_min").cast(pl.Float64) > float(sev45_thresh))
            .cast(pl.Int8)
            .alias(TargetName.Y_SEV45.value),
            (pl.col("arr_delay_min").cast(pl.Float64) > float(del15_thresh))
            .cast(pl.Int8)
            .alias(TargetName.Y_DEL15.value),
            pl.col("split_partition").cast(pl.String),
        )
        .select(list(TARGET_TABLE_COLUMNS))
        .rechunk()
    )


def _summarize_artifact(filename: str, df: pl.DataFrame) -> MatrixArtifactSummary:
    return MatrixArtifactSummary(
        filename=filename,
        row_count=df.height,
        column_count=len(df.columns),
        columns=tuple(df.columns),
        content_sha256=compute_dataframe_content_hash(df),
    )


def materialize_development_feature_matrices(
    interim_dir: Path,
    output_dir: Path,
    *,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    history_lag: timedelta = LIVE_FEED_LAG,
    min_cancel_buffer: timedelta = CANCELLATION_RESOLUTION_BUFFER,
    metar_tolerance: timedelta = METAR_ASOF_TOLERANCE,
    manifest_path: Path | None = None,
    write_outputs: bool = True,
) -> FeatureMaterializationReport:
    """Materialize holdout-free 2023-2025 feature matrices and separate targets table.

    Strictly filters empirical temporal inputs (``vra_clean``, ``vra_scheduled``,
    ``metar_br``) below ``HOLDOUT_START_UTC`` while keeping static/deterministic
    reference tables (``aerodromes_br``, ``holidays_br``) intact for cross-year
    statutory holiday parity.
    """
    validated_lag = validate_history_lag(history_lag, field_name="history_lag")
    validated_cancel_buf = validate_history_lag(
        min_cancel_buffer,
        field_name="min_cancel_buffer",
    )
    validated_metar_tol = validate_metar_tolerance(metar_tolerance, field_name="metar_tolerance")

    clean_path = interim_dir / VRA_CLEAN_FILENAME
    sched_path = interim_dir / VRA_SCHEDULED_FILENAME
    metar_path = interim_dir / "metar_br.parquet"
    aero_path = interim_dir / AERODROMES_BR_FILENAME
    hol_path = interim_dir / HOLIDAYS_BR_FILENAME

    for required_file in (clean_path, sched_path, metar_path, aero_path, hol_path):
        if not required_file.is_file():
            raise FileNotFoundError(f"Required interim Parquet file not found: {required_file}")

    utc_start = pl.lit(TRAIN_START_UTC, dtype=pl.Datetime("us", "UTC"))
    utc_holdout = pl.lit(HOLDOUT_START_UTC, dtype=pl.Datetime("us", "UTC"))

    # 1. Empirical temporal tables strictly below HOLDOUT_START_UTC (0 holdout rows read).
    dev_splits = load_development_splits(clean_path)
    dev_clean = dev_splits.development_df
    dev_sched = (
        pl.scan_parquet(sched_path)
        .filter((pl.col("dep_sched_utc") >= utc_start) & (pl.col("dep_sched_utc") < utc_holdout))
        .collect()
    )
    dev_metar = pl.scan_parquet(metar_path).filter(pl.col("valid_utc") < utc_holdout).collect()

    # 2. Static/deterministic reference tables preserved in full (no 2026 truncation).
    aerodromes_df = pl.read_parquet(aero_path)
    holidays_df = pl.read_parquet(hol_path)

    # Assert zero arrival leakage on initial training split before feature assembly.
    assert_zero_training_arrival_leakage(
        dev_splits.initial_train_df,
        purge_spec=build_initial_train_purge_spec(),
        label="features_train_2023_2024",
    )

    # 3. Build unified index once and compute all 77 features through the ONE canonical entrypoint.
    index = build_point_in_time_feature_index(
        history_clean=dev_clean,
        history_scheduled=dev_sched,
        metar_df=dev_metar,
        aerodromes_df=aerodromes_df,
        holidays_df=holidays_df,
        registry=registry,
    )

    all_dev_features = build_point_in_time_features(
        dev_clean,
        index=index,
        step=FeatureStep.STEP_3_WEATHER_METAR,
        history_lag=validated_lag,
        min_cancel_buffer=validated_cancel_buf,
        metar_tolerance=validated_metar_tol,
        include_flight_key=True,
    )

    # 4. Partition into pairwise-disjoint split matrices preserving exact ordering.
    train_keys = dev_splits.initial_train_df.select(FLIGHT_KEY_COLUMN)
    bridge_keys = dev_splits.purged_2024_2025_df.select(FLIGHT_KEY_COLUMN)
    val_2025_keys = dev_splits.validation_2025_df.select(FLIGHT_KEY_COLUMN)

    train_matrix = train_keys.join(
        all_dev_features, on=FLIGHT_KEY_COLUMN, how="inner", maintain_order="left"
    ).rechunk()
    bridge_matrix = bridge_keys.join(
        all_dev_features, on=FLIGHT_KEY_COLUMN, how="inner", maintain_order="left"
    ).rechunk()
    val_2025_matrix = val_2025_keys.join(
        all_dev_features, on=FLIGHT_KEY_COLUMN, how="inner", maintain_order="left"
    ).rechunk()

    if (
        train_matrix.height != dev_splits.initial_train_df.height
        or bridge_matrix.height != dev_splits.purged_2024_2025_df.height
        or val_2025_matrix.height != dev_splits.validation_2025_df.height
        or (train_matrix.height + bridge_matrix.height + val_2025_matrix.height) != dev_clean.height
    ):
        raise InvalidSnapshotError(
            "Partitioned feature matrix row counts failed exact conservation check against "
            f"development_df ({dev_clean.height}): train={train_matrix.height}, "
            f"bridge={bridge_matrix.height}, val_2025={val_2025_matrix.height}."
        )

    for mat in (train_matrix, bridge_matrix, val_2025_matrix):
        validate_feature_matrix(
            mat,
            registry=registry,
            step=FeatureStep.STEP_3_WEATHER_METAR,
            allow_flight_key=True,
        )

    # 5. Build strictly separate targets & split-metadata table.
    targets_table = _build_targets_table(dev_clean)

    # Resolve optional data/manifest.json lineage digest.
    manifest_digest: str | None = None
    resolved_manifest = (
        manifest_path
        if manifest_path is not None
        else interim_dir.parent.parent / DEFAULT_MANIFEST_REL_PATH
    )
    if resolved_manifest.is_file():
        manifest_digest = _file_sha256(resolved_manifest)

    report = FeatureMaterializationReport(
        feature_registry_version=registry.version,
        feature_registry_schema_hash=registry.schema_hash,
        feature_count=registry.total_feature_count,
        step1_feature_count=len(registry.columns_for_step(FeatureStep.STEP_1_SCHEDULE_HISTORY)),
        step2_feature_count=len(registry.columns_for_step(FeatureStep.STEP_2_NETWORK_CASCADE)),
        step3_feature_count=len(registry.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)),
        history_lag_days=validated_lag.total_seconds() / 86_400.0,
        cancellation_min_resolution_buffer_hours=validated_cancel_buf.total_seconds() / 3_600.0,
        metar_tolerance_hours=validated_metar_tol.total_seconds() / 3_600.0,
        holdout_rows_accessed=0,
        initial_train_arrival_leaks=0,
        forbidden_columns_in_feature_matrices=0,
        development_clean_rows=dev_clean.height,
        development_scheduled_rows=dev_sched.height,
        development_metar_rows=dev_metar.height,
        train_matrix=_summarize_artifact(FEATURES_TRAIN_FILENAME, train_matrix),
        bridge_matrix=_summarize_artifact(FEATURES_BRIDGE_FILENAME, bridge_matrix),
        val_2025_matrix=_summarize_artifact(FEATURES_VAL_2025_FILENAME, val_2025_matrix),
        targets_table=_summarize_artifact(TARGETS_DEV_FILENAME, targets_table),
        data_manifest_sha256=manifest_digest,
    )

    if write_outputs:
        _atomic_write_parquet(train_matrix, output_dir / FEATURES_TRAIN_FILENAME)
        _atomic_write_parquet(bridge_matrix, output_dir / FEATURES_BRIDGE_FILENAME)
        _atomic_write_parquet(val_2025_matrix, output_dir / FEATURES_VAL_2025_FILENAME)
        _atomic_write_parquet(targets_table, output_dir / TARGETS_DEV_FILENAME)
        _atomic_write_json(report.to_dict(), output_dir / FEATURE_MATRIX_MANIFEST_FILENAME)

    return report
