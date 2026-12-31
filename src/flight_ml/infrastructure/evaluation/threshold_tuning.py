"""Holdout-isolated 2025 OOF criticality decision threshold evaluation & sensitivity (`M1-13`).

This module lives under the ``threshold_tuning`` segment protected by both the
static AST Holdout Firewall (``tests/leakage/test_temporal_splits_and_firewall.py``)
and the runtime ``sys._getframe()`` Holdout Firewall
(:mod:`flight_ml.application.holdout_firewall`). It **never** imports
``holdout_entrypoints`` or ``load_holdout_split`` and operates **exclusively** on
the strictly forward-calibrated 2025 out-of-fold predictions produced by ``M1-10``
(``data/processed/oof_step3_calibrated_2025.parquet``, Folds ``02..12``, ``0``
2026 holdout rows accessed).

Capabilities:
1. **Fail-Closed 2025 Calibrated OOF Validation:** Rejects any pre-2025 row,
   any 2026+ holdout row, any Fold ``01`` row (calibration fit window),
   duplicate ``flight_key`` rows, non-binary labels, non-finite or out-of-``[0, 1]``
   probabilities, or calibrator method mismatches against
   ``config/calibration_config.json`` and ``config/decision_thresholds.json``.
2. **Exact Gate Operating-Point & Daily Queue Metrics:** Evaluates
   ``calibrated_prob >= t*`` (matching :meth:`DecisionThreshold.should_proceed`)
   computing share discarded (LLM gating savings), alert rate, alerts per 1,000
   flights, precision, recall, F1, precision lift, active-BRT-day alerts/day
   distribution (mean, std, min, p10, median, p90, max, zero-alert days), and
   dimensionless Bayes expected cost vs. trivial baselines.
3. **Sensitivity Grid & Ex-December / Monthly Diagnostics:** Evaluates all
   configured sensitivity cost ratios (>= 3 per criticality level), plus
   per-month (``2025-02`` .. ``2025-12``) and ex-December (``2025-02..2025-11``)
   stability slices.
4. **Deterministic Governance Artifact & MLflow 3 Lineage:** Persists
   ``docs/reports/decision_thresholds_2025.json`` (zero volatile timestamps or
   row-level data), git-ignored ``data/processed/last_threshold_evaluation_run.json``,
   and logs parameters, metrics, lineage tags, and artifacts into local MLflow 3
   SQLite (``experiment = "m1-13-decision-thresholds"``).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from flight_ml.domain import (
    BRT_UTC_OFFSET,
    CRITICALITY_ORDER,
    FLIGHT_KEY_COLUMN,
    HOLDOUT_START_UTC,
    ROLLING_ORIGIN_FOLD_COUNT,
    VALIDATION_START_UTC,
    CostParameters,
    InvalidProbabilityError,
    InvalidSnapshotError,
    InvalidThresholdPolicyError,
    SplitLeakageError,
    TripCriticality,
    VersionedThresholdPolicy,
)
from flight_ml.infrastructure.data.manifest import DEFAULT_MANIFEST_REL_PATH
from flight_ml.infrastructure.data.vra_sanitizer import compute_dataframe_content_hash
from flight_ml.infrastructure.evaluation.calibration import (
    DEFAULT_CALIBRATED_OOF_FILENAME,
    DEFAULT_CALIBRATION_CONFIG_REL_PATH,
    CalibrationConfig,
    load_calibration_config,
)
from flight_ml.infrastructure.ml.threshold_policy import (
    DEFAULT_DECISION_THRESHOLDS_REL_PATH,
    load_versioned_threshold_policy,
)
from flight_ml.infrastructure.mlops.lineage import (
    DataManifestLineage,
    GitLineage,
    load_data_manifest_lineage,
    resolve_git_lineage,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import Mlflow3SqliteTracker

DEFAULT_THRESHOLDS_EXPERIMENT_NAME: str = "m1-13-decision-thresholds"
DEFAULT_THRESHOLDS_REPORT_REL_PATH: Path = Path("docs/reports/decision_thresholds_2025.json")
DEFAULT_LAST_THRESHOLDS_RUN_FILENAME: str = "last_threshold_evaluation_run.json"
THRESHOLD_REPORT_SCHEMA_VERSION: int = 1

_REQUIRED_CALIBRATED_OOF_COLUMNS: tuple[str, ...] = (
    FLIGHT_KEY_COLUMN,
    "fold_index",
    "fold_label",
    "dep_sched_utc",
    "arr_act_utc",
    "dep_date_brt",
    "y_true",
    "calibrated_prob",
    "selected_calibrator_method",
)


def _utc_lit(ts: Any) -> pl.Expr:
    return pl.lit(ts, dtype=pl.Datetime("us", "UTC"))


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, path)


@dataclass(frozen=True)
class ThresholdOperatingPointMetrics:
    """Operational gate metrics for one ``(C_FP, C_FN)`` / ``t*`` operating point."""

    cost_fp: float
    cost_fn: float
    fn_to_fp_ratio: float
    threshold: float
    is_selected: bool
    total_flights: int
    total_positives: int
    prevalence: float
    alerted_flights: int
    discarded_flights: int
    tp: int
    fp: int
    fn: int
    tn: int
    share_discarded: float
    share_alerted: float
    alerts_per_1000_flights: float
    precision: float
    recall: float
    f1: float
    precision_lift: float
    active_brt_days: int
    flights_per_day_mean: float
    positives_per_day_mean: float
    alerts_per_day_mean: float
    alerts_per_day_std: float
    alerts_per_day_min: int
    alerts_per_day_p10: float
    alerts_per_day_median: float
    alerts_per_day_p90: float
    alerts_per_day_max: int
    tp_per_day_mean: float
    fp_per_day_mean: float
    zero_alert_days: int
    expected_cost_per_flight: float
    never_alert_cost_per_flight: float
    always_alert_cost_per_flight: float
    best_trivial_policy: str
    best_trivial_cost_per_flight: float
    expected_cost_reduction_vs_trivial: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize operating point metrics to a JSON-safe dictionary."""
        return {
            "cost_fp": self.cost_fp,
            "cost_fn": self.cost_fn,
            "fn_to_fp_ratio": self.fn_to_fp_ratio,
            "threshold": self.threshold,
            "is_selected": self.is_selected,
            "total_flights": self.total_flights,
            "total_positives": self.total_positives,
            "prevalence": self.prevalence,
            "alerted_flights": self.alerted_flights,
            "discarded_flights": self.discarded_flights,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "share_discarded": self.share_discarded,
            "share_alerted": self.share_alerted,
            "alerts_per_1000_flights": self.alerts_per_1000_flights,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "precision_lift": self.precision_lift,
            "active_brt_days": self.active_brt_days,
            "flights_per_day_mean": self.flights_per_day_mean,
            "positives_per_day_mean": self.positives_per_day_mean,
            "alerts_per_day_mean": self.alerts_per_day_mean,
            "alerts_per_day_std": self.alerts_per_day_std,
            "alerts_per_day_min": self.alerts_per_day_min,
            "alerts_per_day_p10": self.alerts_per_day_p10,
            "alerts_per_day_median": self.alerts_per_day_median,
            "alerts_per_day_p90": self.alerts_per_day_p90,
            "alerts_per_day_max": self.alerts_per_day_max,
            "tp_per_day_mean": self.tp_per_day_mean,
            "fp_per_day_mean": self.fp_per_day_mean,
            "zero_alert_days": self.zero_alert_days,
            "expected_cost_per_flight": self.expected_cost_per_flight,
            "never_alert_cost_per_flight": self.never_alert_cost_per_flight,
            "always_alert_cost_per_flight": self.always_alert_cost_per_flight,
            "best_trivial_policy": self.best_trivial_policy,
            "best_trivial_cost_per_flight": self.best_trivial_cost_per_flight,
            "expected_cost_reduction_vs_trivial": self.expected_cost_reduction_vs_trivial,
        }


@dataclass(frozen=True)
class MonthlyThresholdMetrics:
    """Monthly 2025 BRT operating summary for one selected criticality threshold."""

    fold_index: int
    fold_label: str
    metrics: ThresholdOperatingPointMetrics

    def to_dict(self) -> dict[str, Any]:
        """Serialize monthly operating summary."""
        return {
            "fold_index": self.fold_index,
            "fold_label": self.fold_label,
            **self.metrics.to_dict(),
        }


@dataclass(frozen=True)
class CriticalityLevelThresholdReport:
    """Full 2025 OOF report and sensitivity table for one trip criticality level."""

    criticality: TripCriticality
    rationale: str
    selected: ThresholdOperatingPointMetrics
    ex_december_selected: ThresholdOperatingPointMetrics | None
    monthly_selected: tuple[MonthlyThresholdMetrics, ...]
    sensitivity_table: tuple[ThresholdOperatingPointMetrics, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this criticality level's full 2025 evaluation and sensitivity table."""
        return {
            "criticality": self.criticality.value,
            "rank": self.criticality.rank,
            "description": self.criticality.description,
            "rationale": self.rationale,
            "selected": self.selected.to_dict(),
            "ex_december_selected": (
                self.ex_december_selected.to_dict()
                if self.ex_december_selected is not None
                else None
            ),
            "monthly_selected": [m.to_dict() for m in self.monthly_selected],
            "sensitivity_table": [row.to_dict() for row in self.sensitivity_table],
        }


@dataclass(frozen=True)
class ThresholdEvaluationReport:
    """Deterministic aggregated 2025 OOF threshold evaluation & sensitivity report (`M1-13`)."""

    schema_version: int
    policy_version: str
    policy_sha256: str
    cost_unit: str
    policy_rationale: str
    target_column: str
    calibrator_method: str
    calibration_source: str
    model_config_id: str | None
    feature_registry_version: str | None
    feature_registry_schema_hash: str | None
    evaluated_rows: int
    evaluated_positives: int
    evaluated_prevalence: float
    evaluated_fold_count: int
    evaluated_fold_range: str
    active_brt_days: int
    holdout_rows_accessed: int
    monotonicity_verified: bool
    levels: Mapping[TripCriticality, CriticalityLevelThresholdReport]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic governance JSON (zero volatile timestamps or row data)."""
        return {
            "schema_version": self.schema_version,
            "policy_version": self.policy_version,
            "policy_sha256": self.policy_sha256,
            "cost_unit": self.cost_unit,
            "policy_rationale": self.policy_rationale,
            "target_column": self.target_column,
            "calibrator_method": self.calibrator_method,
            "calibration_source": self.calibration_source,
            "model_config_id": self.model_config_id,
            "feature_registry_version": self.feature_registry_version,
            "feature_registry_schema_hash": self.feature_registry_schema_hash,
            "evaluated_rows": self.evaluated_rows,
            "evaluated_positives": self.evaluated_positives,
            "evaluated_prevalence": self.evaluated_prevalence,
            "evaluated_fold_count": self.evaluated_fold_count,
            "evaluated_fold_range": self.evaluated_fold_range,
            "active_brt_days": self.active_brt_days,
            "holdout_rows_accessed": self.holdout_rows_accessed,
            "monotonicity_verified": self.monotonicity_verified,
            "levels": {level.value: self.levels[level].to_dict() for level in CRITICALITY_ORDER},
        }

    def format_text(self) -> str:
        """Format a concise human-readable terminal summary of 2025 threshold results."""
        lines = [
            f"=== M1-13 Criticality Decision Thresholds ({self.policy_version}) ===",
            (
                f"2025 Calibrated OOF ({self.evaluated_fold_range}, {self.evaluated_fold_count} "
                f"folds, {self.evaluated_rows:,} flights, {self.evaluated_positives:,} positives "
                f"= {self.evaluated_prevalence:.4%}, {self.active_brt_days} active BRT days, "
                f"calibrator={self.calibrator_method}, holdout_rows_accessed="
                f"{self.holdout_rows_accessed})"
            ),
            f"Cost unit: {self.cost_unit} | Monotonicity verified: {self.monotonicity_verified}",
            "",
            "Selected Operating Points (2025 OOF):",
            (
                f"  {'Criticality':<28} {'C_FN:C_FP':>9} {'t*':>7} {'Discard%':>9} "
                f"{'Prec%':>7} {'Rec%':>7} {'Alerts/d':>9} {'Med/d':>7} {'P90/d':>7} "
                f"{'CostRed%':>9}"
            ),
        ]
        for level in CRITICALITY_ORDER:
            rep = self.levels[level]
            s = rep.selected
            lines.append(
                f"  {level.value:<28} {s.fn_to_fp_ratio:>7.1f}:1 {s.threshold:>7.4f} "
                f"{s.share_discarded * 100:>8.2f}% {s.precision * 100:>6.2f}% "
                f"{s.recall * 100:>6.2f}% {s.alerts_per_day_mean:>9.1f} "
                f"{s.alerts_per_day_median:>7.1f} {s.alerts_per_day_p90:>7.1f} "
                f"{s.expected_cost_reduction_vs_trivial * 100:>+8.2f}%"
            )

        for level in CRITICALITY_ORDER:
            rep = self.levels[level]
            lines.extend(
                [
                    "",
                    f"Sensitivity Table — {level.value} ({len(rep.sensitivity_table)} ratios):",
                    (
                        f"  {'Ratio':>8} {'Sel':>3} {'t*':>7} {'Discard%':>9} "
                        f"{'Prec%':>7} {'Rec%':>7} {'Alerts/d':>9} {'/1k':>7} {'CostRed%':>9}"
                    ),
                ]
            )
            for row in rep.sensitivity_table:
                mark = "*" if row.is_selected else " "
                lines.append(
                    f"  {row.fn_to_fp_ratio:>6.1f}:1 {mark:>3} {row.threshold:>7.4f} "
                    f"{row.share_discarded * 100:>8.2f}% {row.precision * 100:>6.2f}% "
                    f"{row.recall * 100:>6.2f}% {row.alerts_per_day_mean:>9.1f} "
                    f"{row.alerts_per_1000_flights:>7.1f} "
                    f"{row.expected_cost_reduction_vs_trivial * 100:>+8.2f}%"
                )

        return "\n".join(lines)


@dataclass(frozen=True)
class ThresholdEvaluationRunResult:
    """Result bundle returned by :func:`run_threshold_evaluation_from_processed`."""

    report: ThresholdEvaluationReport
    policy: VersionedThresholdPolicy
    oof_content_sha256: str
    mlflow_run_id: str | None
    mlflow_experiment_id: str | None
    elapsed_seconds: float
    report_path: Path | None
    last_run_path: Path | None

    def to_local_audit_dict(self) -> dict[str, Any]:
        """Serialize local volatile audit metadata (MLflow run ID, timestamps, hashes)."""
        return {
            "completed_at_utc": datetime.now(tz=UTC).isoformat(),
            "elapsed_seconds": self.elapsed_seconds,
            "holdout_rows_accessed": self.report.holdout_rows_accessed,
            "mlflow_experiment_id": self.mlflow_experiment_id,
            "mlflow_run_id": self.mlflow_run_id,
            "oof_content_sha256": self.oof_content_sha256,
            "policy_sha256": self.report.policy_sha256,
            "policy_version": self.report.policy_version,
            "report_path": str(self.report_path) if self.report_path is not None else None,
            "selected_thresholds": {
                level.value: self.policy.for_criticality(level).threshold
                for level in CRITICALITY_ORDER
            },
        }


def validate_calibrated_oof_2025_dataframe(
    oof_df: pl.DataFrame,
    *,
    expected_calibrator_method: str | None = None,
) -> pl.DataFrame:
    """Fail-closed validation guaranteeing strictly 2025 forward-calibrated OOF input.

    Rejects:
    - empty DataFrames or missing required columns;
    - null values in required columns or duplicate ``flight_key`` rows;
    - any row with ``dep_sched_utc < VALIDATION_START_UTC`` (pre-2025) or
      ``dep_sched_utc >= HOLDOUT_START_UTC`` (2026+ blind holdout contamination);
    - any row from Fold ``01`` (calibration fit window only) or outside Folds ``02..12``;
    - any ``dep_date_brt`` inconsistent with ``(dep_sched_utc - 3h).date()`` or outside 2025;
    - non-binary ``y_true`` or non-finite / out-of-``[0, 1]`` ``calibrated_prob``;
    - inconsistent or mismatched ``selected_calibrator_method``.
    """
    missing = [col for col in _REQUIRED_CALIBRATED_OOF_COLUMNS if col not in oof_df.columns]
    if missing:
        raise InvalidSnapshotError(
            "Calibrated 2025 OOF table is missing required column(s): " + ", ".join(missing)
        )
    if oof_df.height == 0:
        raise InvalidSnapshotError("Calibrated 2025 OOF table must be non-empty.")

    for col in _REQUIRED_CALIBRATED_OOF_COLUMNS:
        null_count = int(oof_df[col].null_count())
        if null_count > 0:
            raise InvalidSnapshotError(
                f"Calibrated 2025 OOF column {col!r} contains {null_count} null value(s)."
            )

    dep_dtype = oof_df.schema["dep_sched_utc"]
    if not isinstance(dep_dtype, pl.Datetime) or dep_dtype.time_zone != "UTC":
        raise InvalidSnapshotError(
            f"dep_sched_utc must have timezone-aware UTC Datetime dtype; got {dep_dtype!r}."
        )

    holdout_rows = int(oof_df.filter(pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_START_UTC)).height)
    if holdout_rows > 0:
        raise SplitLeakageError(
            f"Threshold calibration input contains {holdout_rows} 2026+ holdout row(s) "
            f"(dep_sched_utc >= {HOLDOUT_START_UTC.isoformat()}); thresholds must NEVER "
            "be tuned or evaluated on 2026 holdout data."
        )

    pre_2025_rows = int(
        oof_df.filter(pl.col("dep_sched_utc") < _utc_lit(VALIDATION_START_UTC)).height
    )
    if pre_2025_rows > 0:
        raise SplitLeakageError(
            f"Threshold calibration input contains {pre_2025_rows} pre-2025 row(s) "
            f"(dep_sched_utc < {VALIDATION_START_UTC.isoformat()}); use 2025 OOF rows only."
        )

    fold_1_rows = int(oof_df.filter(pl.col("fold_index") == 1).height)
    if fold_1_rows > 0:
        raise SplitLeakageError(
            f"Threshold calibration input contains {fold_1_rows} Fold 01 row(s); "
            "Fold 01 is the initial calibration fit window and must never enter M1-13."
        )

    invalid_folds = int(
        oof_df.filter(
            (pl.col("fold_index") < 2) | (pl.col("fold_index") > ROLLING_ORIGIN_FOLD_COUNT)
        ).height
    )
    if invalid_folds > 0:
        raise SplitLeakageError(
            f"Threshold calibration input contains {invalid_folds} row(s) outside "
            f"2025 walk-forward Folds 02..{ROLLING_ORIGIN_FOLD_COUNT}."
        )

    # Verify dep_date_brt matches (dep_sched_utc + BRT_UTC_OFFSET).date() and lies strictly in 2025.
    expected_brt_date = (
        pl.col("dep_sched_utc") + pl.duration(seconds=int(BRT_UTC_OFFSET.total_seconds()))
    ).dt.strftime("%Y-%m-%d")
    mismatched_dates = int(oof_df.filter(pl.col("dep_date_brt") != expected_brt_date).height)
    if mismatched_dates > 0:
        raise SplitLeakageError(
            f"Calibrated 2025 OOF table has {mismatched_dates} row(s) whose dep_date_brt "
            "does not match (dep_sched_utc - 3h) BRT calendar date."
        )
    non_2025_dates = int(oof_df.filter(~pl.col("dep_date_brt").str.starts_with("2025-")).height)
    if non_2025_dates > 0:
        raise SplitLeakageError(
            f"Calibrated 2025 OOF table contains {non_2025_dates} dep_date_brt value(s) "
            "outside calendar year 2025."
        )

    n_unique_keys = int(oof_df[FLIGHT_KEY_COLUMN].n_unique())
    if n_unique_keys != oof_df.height:
        raise InvalidSnapshotError(
            f"Calibrated 2025 OOF table contains {oof_df.height - n_unique_keys} "
            f"duplicate {FLIGHT_KEY_COLUMN!r} row(s)."
        )

    y_vals = oof_df["y_true"].to_numpy()
    unique_y = set(np.unique(y_vals).tolist())
    if not unique_y.issubset({0, 1}):
        raise InvalidSnapshotError(
            f"y_true must contain only binary values {{0, 1}}; got {sorted(unique_y)}."
        )

    probs = oof_df["calibrated_prob"].to_numpy().astype(np.float64, copy=False)
    if not np.all(np.isfinite(probs)):
        raise InvalidProbabilityError(
            "calibrated_prob contains non-finite value(s) (NaN or +/-inf)."
        )
    if float(np.min(probs)) < 0.0 or float(np.max(probs)) > 1.0:
        raise InvalidProbabilityError(
            f"calibrated_prob values must lie within [0.0, 1.0]; got "
            f"[{float(np.min(probs))!r}, {float(np.max(probs))!r}]."
        )

    methods = sorted(str(m) for m in oof_df["selected_calibrator_method"].unique().to_list())
    if len(methods) != 1:
        raise InvalidSnapshotError(
            "Expected a single uniform selected_calibrator_method in 2025 OOF table; "
            f"got {methods}."
        )
    actual_method = methods[0]
    if expected_calibrator_method is not None and actual_method != expected_calibrator_method:
        raise InvalidThresholdPolicyError(
            f"Calibrator method mismatch: calibrated OOF table uses {actual_method!r} "
            f"but expected {expected_calibrator_method!r}."
        )

    return oof_df.sort(["fold_index", "dep_sched_utc", FLIGHT_KEY_COLUMN])


def evaluate_threshold_operating_point(
    y_true: npt.NDArray[np.int8],
    calibrated_prob: npt.NDArray[np.float64],
    day_indices: npt.NDArray[np.intp],
    *,
    active_brt_days: int,
    costs: CostParameters,
    is_selected: bool = False,
) -> ThresholdOperatingPointMetrics:
    """Compute exact gate, confusion, daily-volume, and Bayes-cost metrics for one ``(C_FP, C_FN)``.

    Args:
        y_true: 1-D binary outcome array in ``{0, 1}``.
        calibrated_prob: 1-D calibrated probability array in ``[0.0, 1.0]``.
        day_indices: 1-D integer array in ``[0, active_brt_days)`` indexing each
            row's BRT calendar date so zero-alert active days are always included
            in daily distribution statistics.
        active_brt_days: Total count of distinct active BRT days (``>= 1``).
        costs: Strictly positive :class:`CostParameters` defining ``t*``.
        is_selected: Whether this cost ratio is the selected production ratio.
    """
    if y_true.ndim != 1 or calibrated_prob.ndim != 1 or day_indices.ndim != 1:
        raise ValueError("y_true, calibrated_prob, and day_indices must be 1-D arrays.")
    n_total = int(y_true.size)
    if n_total == 0 or calibrated_prob.size != n_total or day_indices.size != n_total:
        raise ValueError(
            "y_true, calibrated_prob, and day_indices must be non-empty arrays of equal length."
        )
    if active_brt_days <= 0:
        raise ValueError(f"active_brt_days must be >= 1; got {active_brt_days}.")

    threshold = costs.optimal_threshold
    alerted = calibrated_prob >= threshold
    positives = y_true == 1

    alerted_flights = int(np.sum(alerted))
    discarded_flights = n_total - alerted_flights
    total_positives = int(np.sum(positives))
    tp = int(np.sum(alerted & positives))
    fp = alerted_flights - tp
    fn = total_positives - tp
    tn = discarded_flights - fn

    prevalence = total_positives / n_total
    share_alerted = alerted_flights / n_total
    share_discarded = discarded_flights / n_total
    alerts_per_1000 = 1000.0 * share_alerted

    precision = (tp / alerted_flights) if alerted_flights > 0 else 0.0
    recall = (tp / total_positives) if total_positives > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    precision_lift = (precision / prevalence) if prevalence > 0.0 else 0.0

    daily_alerts = np.bincount(
        day_indices,
        weights=alerted.astype(np.int64),
        minlength=active_brt_days,
    ).astype(np.int64)
    daily_alerts_f = daily_alerts.astype(np.float64)

    alerts_per_day_mean = float(np.mean(daily_alerts_f))
    alerts_per_day_std = float(np.std(daily_alerts_f, ddof=0))
    alerts_per_day_min = int(np.min(daily_alerts))
    alerts_per_day_p10 = float(np.quantile(daily_alerts_f, 0.10))
    alerts_per_day_median = float(np.median(daily_alerts_f))
    alerts_per_day_p90 = float(np.quantile(daily_alerts_f, 0.90))
    alerts_per_day_max = int(np.max(daily_alerts))
    zero_alert_days = int(np.sum(daily_alerts == 0))

    expected_cost = (costs.cost_fp * fp + costs.cost_fn * fn) / n_total
    never_alert_cost = (costs.cost_fn * total_positives) / n_total
    always_alert_cost = (costs.cost_fp * (n_total - total_positives)) / n_total
    if never_alert_cost <= always_alert_cost:
        best_trivial_policy = "never_alert"
        best_trivial_cost = never_alert_cost
    else:
        best_trivial_policy = "always_alert"
        best_trivial_cost = always_alert_cost

    cost_reduction = 1.0 - (expected_cost / best_trivial_cost) if best_trivial_cost > 0.0 else 0.0

    return ThresholdOperatingPointMetrics(
        cost_fp=costs.cost_fp,
        cost_fn=costs.cost_fn,
        fn_to_fp_ratio=costs.fn_to_fp_ratio,
        threshold=threshold,
        is_selected=is_selected,
        total_flights=n_total,
        total_positives=total_positives,
        prevalence=prevalence,
        alerted_flights=alerted_flights,
        discarded_flights=discarded_flights,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        share_discarded=share_discarded,
        share_alerted=share_alerted,
        alerts_per_1000_flights=alerts_per_1000,
        precision=precision,
        recall=recall,
        f1=f1,
        precision_lift=precision_lift,
        active_brt_days=active_brt_days,
        flights_per_day_mean=n_total / active_brt_days,
        positives_per_day_mean=total_positives / active_brt_days,
        alerts_per_day_mean=alerts_per_day_mean,
        alerts_per_day_std=alerts_per_day_std,
        alerts_per_day_min=alerts_per_day_min,
        alerts_per_day_p10=alerts_per_day_p10,
        alerts_per_day_median=alerts_per_day_median,
        alerts_per_day_p90=alerts_per_day_p90,
        alerts_per_day_max=alerts_per_day_max,
        tp_per_day_mean=tp / active_brt_days,
        fp_per_day_mean=fp / active_brt_days,
        zero_alert_days=zero_alert_days,
        expected_cost_per_flight=expected_cost,
        never_alert_cost_per_flight=never_alert_cost,
        always_alert_cost_per_flight=always_alert_cost,
        best_trivial_policy=best_trivial_policy,
        best_trivial_cost_per_flight=best_trivial_cost,
        expected_cost_reduction_vs_trivial=cost_reduction,
    )


def _encode_day_indices(
    dep_dates: Sequence[str] | npt.NDArray[Any],
) -> tuple[npt.NDArray[np.intp], int]:
    unique_dates, inverse = np.unique(np.asarray(dep_dates, dtype=object), return_inverse=True)
    return inverse.astype(np.intp, copy=False), int(unique_dates.size)


def evaluate_threshold_policy_on_2025_oof(
    oof_df: pl.DataFrame,
    policy: VersionedThresholdPolicy,
    *,
    calibration_config: CalibrationConfig | None = None,
) -> ThresholdEvaluationReport:
    """Evaluate a :class:`VersionedThresholdPolicy` and sensitivity tables on 2025 OOF only."""
    if not isinstance(policy, VersionedThresholdPolicy):
        raise InvalidThresholdPolicyError(
            f"policy must be a VersionedThresholdPolicy; got {type(policy).__name__}."
        )
    if calibration_config is not None:
        if calibration_config.selected_method.value != policy.calibrator_method:
            raise InvalidThresholdPolicyError(
                f"Policy calibrator_method={policy.calibrator_method!r} does not match "
                f"calibration_config.selected_method={calibration_config.selected_method.value!r}."
            )
        if calibration_config.target_column != policy.target_column:
            raise InvalidThresholdPolicyError(
                f"Policy target_column={policy.target_column!r} does not match "
                f"calibration_config.target_column={calibration_config.target_column!r}."
            )

    validated = validate_calibrated_oof_2025_dataframe(
        oof_df,
        expected_calibrator_method=policy.calibrator_method,
    )

    # Explicitly re-verify strict monotonicity across CRITICALITY_ORDER.
    for lower_level, higher_level in itertools.pairwise(CRITICALITY_ORDER):
        lower_t = policy.for_criticality(lower_level).threshold
        higher_t = policy.for_criticality(higher_level).threshold
        if not (higher_t < lower_t):
            raise InvalidThresholdPolicyError(
                f"Threshold monotonicity violated: {higher_level.value} (t*={higher_t:.6f}) "
                f"is not strictly lower than {lower_level.value} (t*={lower_t:.6f})."
            )

    y_all = validated["y_true"].to_numpy().astype(np.int8, copy=False)
    p_all = validated["calibrated_prob"].to_numpy().astype(np.float64, copy=False)
    dates_all = validated["dep_date_brt"].to_numpy()
    day_idx_all, active_days_all = _encode_day_indices(dates_all)

    fold_pairs = sorted(
        {
            (int(row["fold_index"]), str(row["fold_label"]))
            for row in validated.select(["fold_index", "fold_label"]).unique().iter_rows(named=True)
        }
    )
    fold_labels = [label for _, label in fold_pairs]
    fold_range = f"{fold_labels[0]}..{fold_labels[-1]}" if len(fold_labels) > 1 else fold_labels[0]

    # Pre-slice per-fold and ex-December views once for speed & determinism.
    fold_indices_arr = validated["fold_index"].to_numpy()
    ex_dec_mask = fold_indices_arr != 12
    has_ex_dec = bool(np.any(ex_dec_mask) and np.any(~ex_dec_mask))
    if has_ex_dec:
        y_ex_dec = y_all[ex_dec_mask]
        p_ex_dec = p_all[ex_dec_mask]
        day_idx_ex_dec, active_days_ex_dec = _encode_day_indices(dates_all[ex_dec_mask])
    else:
        y_ex_dec = np.empty(0, dtype=np.int8)
        p_ex_dec = np.empty(0, dtype=np.float64)
        day_idx_ex_dec = np.empty(0, dtype=np.intp)
        active_days_ex_dec = 0

    fold_slices: list[
        tuple[int, str, npt.NDArray[np.int8], npt.NDArray[np.float64], npt.NDArray[np.intp], int]
    ] = []
    for f_idx, f_label in fold_pairs:
        mask = fold_indices_arr == f_idx
        f_day_idx, f_days = _encode_day_indices(dates_all[mask])
        fold_slices.append((f_idx, f_label, y_all[mask], p_all[mask], f_day_idx, f_days))

    level_reports: dict[TripCriticality, CriticalityLevelThresholdReport] = {}
    for level in CRITICALITY_ORDER:
        lvl_cfg = policy.level_config(level)
        sel_costs = lvl_cfg.threshold.costs
        sel_t = sel_costs.optimal_threshold

        selected_metrics = evaluate_threshold_operating_point(
            y_all,
            p_all,
            day_idx_all,
            active_brt_days=active_days_all,
            costs=sel_costs,
            is_selected=True,
        )

        ex_dec_metrics: ThresholdOperatingPointMetrics | None = None
        if has_ex_dec:
            ex_dec_metrics = evaluate_threshold_operating_point(
                y_ex_dec,
                p_ex_dec,
                day_idx_ex_dec,
                active_brt_days=active_days_ex_dec,
                costs=sel_costs,
                is_selected=True,
            )

        monthly_rows = tuple(
            MonthlyThresholdMetrics(
                fold_index=f_idx,
                fold_label=f_label,
                metrics=evaluate_threshold_operating_point(
                    f_y,
                    f_p,
                    f_day_idx,
                    active_brt_days=f_days,
                    costs=sel_costs,
                    is_selected=True,
                ),
            )
            for f_idx, f_label, f_y, f_p, f_day_idx, f_days in fold_slices
        )

        sensitivity_rows = tuple(
            evaluate_threshold_operating_point(
                y_all,
                p_all,
                day_idx_all,
                active_brt_days=active_days_all,
                costs=cand,
                is_selected=math.isclose(
                    cand.optimal_threshold,
                    sel_t,
                    rel_tol=1e-12,
                    abs_tol=1e-15,
                ),
            )
            for cand in lvl_cfg.sensitivity_candidates
        )

        level_reports[level] = CriticalityLevelThresholdReport(
            criticality=level,
            rationale=lvl_cfg.rationale,
            selected=selected_metrics,
            ex_december_selected=ex_dec_metrics,
            monthly_selected=monthly_rows,
            sensitivity_table=sensitivity_rows,
        )

    total_rows = int(y_all.size)
    total_pos = int(np.sum(y_all == 1))
    return ThresholdEvaluationReport(
        schema_version=THRESHOLD_REPORT_SCHEMA_VERSION,
        policy_version=policy.policy_version,
        policy_sha256=policy.canonical_sha256(),
        cost_unit=policy.cost_unit,
        policy_rationale=policy.policy_rationale,
        target_column=policy.target_column,
        calibrator_method=policy.calibrator_method,
        calibration_source=policy.calibration_source,
        model_config_id=(
            calibration_config.model_config_id if calibration_config is not None else None
        ),
        feature_registry_version=(
            calibration_config.feature_registry_version if calibration_config is not None else None
        ),
        feature_registry_schema_hash=(
            calibration_config.feature_registry_schema_hash
            if calibration_config is not None
            else None
        ),
        evaluated_rows=total_rows,
        evaluated_positives=total_pos,
        evaluated_prevalence=(total_pos / total_rows) if total_rows > 0 else 0.0,
        evaluated_fold_count=len(fold_pairs),
        evaluated_fold_range=fold_range,
        active_brt_days=active_days_all,
        holdout_rows_accessed=0,
        monotonicity_verified=True,
        levels=level_reports,
    )


def _log_threshold_evaluation_to_mlflow(
    *,
    tracker: Mlflow3SqliteTracker,
    experiment_name: str,
    report: ThresholdEvaluationReport,
    policy: VersionedThresholdPolicy,
    oof_content_sha256: str,
    data_manifest_lineage: DataManifestLineage | None,
    git_lineage: GitLineage,
) -> tuple[str, str]:
    """Log M1-13 threshold configuration, 2025 OOF metrics, and sensitivity artifact to MLflow 3."""
    params: dict[str, Any] = {
        "policy_version": policy.policy_version,
        "policy_sha256": report.policy_sha256,
        "cost_unit": policy.cost_unit,
        "target_column": report.target_column,
        "calibrator_method": report.calibrator_method,
        "calibration_source": report.calibration_source,
        "evaluated_rows": report.evaluated_rows,
        "evaluated_fold_count": report.evaluated_fold_count,
        "evaluated_fold_range": report.evaluated_fold_range,
        "active_brt_days": report.active_brt_days,
        "holdout_rows_accessed": report.holdout_rows_accessed,
        "monotonicity_verified": report.monotonicity_verified,
    }
    for level in CRITICALITY_ORDER:
        lvl = policy.level_config(level)
        params[f"threshold.{level.value}.cost_fp"] = lvl.cost_fp
        params[f"threshold.{level.value}.cost_fn"] = lvl.cost_fn
        params[f"threshold.{level.value}.fn_to_fp_ratio"] = lvl.fn_to_fp_ratio
        params[f"threshold.{level.value}.t_star"] = lvl.optimal_threshold
        params[f"threshold.{level.value}.sensitivity_count"] = len(lvl.sensitivity_candidates)

    metrics: dict[str, float] = {
        "oof_2025/evaluated_rows": float(report.evaluated_rows),
        "oof_2025/evaluated_positives": float(report.evaluated_positives),
        "oof_2025/prevalence": float(report.evaluated_prevalence),
        "oof_2025/active_brt_days": float(report.active_brt_days),
        "oof_2025/holdout_rows_accessed": 0.0,
    }
    for level in CRITICALITY_ORDER:
        s = report.levels[level].selected
        prefix = f"level/{level.value}"
        metrics[f"{prefix}/t_star"] = s.threshold
        metrics[f"{prefix}/fn_to_fp_ratio"] = s.fn_to_fp_ratio
        metrics[f"{prefix}/share_discarded"] = s.share_discarded
        metrics[f"{prefix}/share_alerted"] = s.share_alerted
        metrics[f"{prefix}/alerts_per_1000_flights"] = s.alerts_per_1000_flights
        metrics[f"{prefix}/precision"] = s.precision
        metrics[f"{prefix}/recall"] = s.recall
        metrics[f"{prefix}/f1"] = s.f1
        metrics[f"{prefix}/precision_lift"] = s.precision_lift
        metrics[f"{prefix}/alerts_per_day_mean"] = s.alerts_per_day_mean
        metrics[f"{prefix}/alerts_per_day_median"] = s.alerts_per_day_median
        metrics[f"{prefix}/alerts_per_day_p90"] = s.alerts_per_day_p90
        metrics[f"{prefix}/alerts_per_day_max"] = float(s.alerts_per_day_max)
        metrics[f"{prefix}/expected_cost_per_flight"] = s.expected_cost_per_flight
        metrics[f"{prefix}/expected_cost_reduction_vs_trivial"] = (
            s.expected_cost_reduction_vs_trivial
        )

    tags: dict[str, str] = {
        "issue": "M1-13",
        "purpose": "decision_thresholds_by_criticality",
        "lineage.policy_version": policy.policy_version,
        "lineage.policy_sha256": report.policy_sha256,
        "lineage.oof_2025_sha256": oof_content_sha256,
        "governance.holdout_rows_accessed": "0",
    }
    tags.update(git_lineage.to_tags())
    if report.feature_registry_version:
        tags["lineage.feature_registry_version"] = report.feature_registry_version
    if report.feature_registry_schema_hash:
        tags["lineage.feature_registry_schema_hash"] = report.feature_registry_schema_hash
    if data_manifest_lineage is not None:
        tags.update(data_manifest_lineage.to_tags())

    run_name = f"m1_13_thresholds_{policy.policy_version}_{report.calibrator_method}"
    with tracker.start_run(
        experiment_name=experiment_name,
        run_name=run_name,
        tags=tags,
    ) as (experiment_id, run_id):
        tracker.log_params(run_id, params)
        tracker.log_metrics(run_id, metrics, step=0)
        tracker.log_json_artifact(run_id, policy.to_dict(), "thresholds/decision_thresholds.json")
        tracker.log_json_artifact(
            run_id,
            report.to_dict(),
            "thresholds/decision_thresholds_2025_report.json",
        )
        if data_manifest_lineage is not None:
            tracker.log_json_artifact(
                run_id,
                data_manifest_lineage.to_artifact_dict(),
                "lineage/data_manifest_hashes.json",
            )
    return experiment_id, run_id


def run_threshold_evaluation_from_processed(
    *,
    repo_root: Path,
    policy_path: Path | None = None,
    oof_parquet_path: Path | None = None,
    calibration_config_path: Path | None = None,
    processed_dir: Path | None = None,
    manifest_path: Path | None = None,
    output_report_path: Path | None = None,
    write_report: bool = True,
    write_last_run: bool = True,
    tracking_uri: str | None = None,
    artifact_root: Path | None = None,
    experiment_name: str = DEFAULT_THRESHOLDS_EXPERIMENT_NAME,
) -> ThresholdEvaluationRunResult:
    """Load frozen threshold config + 2025 calibrated OOF Parquet and run M1-13 evaluation."""
    t0 = time.perf_counter()
    resolved_root = repo_root.resolve()
    resolved_processed = (
        processed_dir.resolve()
        if processed_dir is not None
        else resolved_root / "data" / "processed"
    )
    resolved_policy_path = (
        policy_path.resolve()
        if policy_path is not None
        else resolved_root / DEFAULT_DECISION_THRESHOLDS_REL_PATH
    )
    resolved_oof_path = (
        oof_parquet_path.resolve()
        if oof_parquet_path is not None
        else resolved_processed / DEFAULT_CALIBRATED_OOF_FILENAME
    )
    resolved_cal_cfg_path = (
        calibration_config_path.resolve()
        if calibration_config_path is not None
        else resolved_root / DEFAULT_CALIBRATION_CONFIG_REL_PATH
    )
    resolved_manifest_path = (
        manifest_path.resolve()
        if manifest_path is not None
        else resolved_root / DEFAULT_MANIFEST_REL_PATH
    )

    if not resolved_oof_path.is_file():
        raise FileNotFoundError(
            f"Calibrated 2025 OOF predictions Parquet not found: {resolved_oof_path}. "
            "Run `make calibrate` first."
        )

    policy = load_versioned_threshold_policy(resolved_policy_path)
    calibration_config = (
        load_calibration_config(resolved_cal_cfg_path) if resolved_cal_cfg_path.is_file() else None
    )

    oof_df = pl.read_parquet(resolved_oof_path)
    validated_oof = validate_calibrated_oof_2025_dataframe(
        oof_df,
        expected_calibrator_method=policy.calibrator_method,
    )
    oof_sha256 = compute_dataframe_content_hash(validated_oof)

    report = evaluate_threshold_policy_on_2025_oof(
        validated_oof,
        policy,
        calibration_config=calibration_config,
    )

    written_report_path: Path | None = None
    if write_report:
        target_report = (
            output_report_path.resolve()
            if output_report_path is not None
            else resolved_root / DEFAULT_THRESHOLDS_REPORT_REL_PATH
        )
        _write_json_atomic(report.to_dict(), target_report)
        written_report_path = target_report

    mlflow_experiment_id: str | None = None
    mlflow_run_id: str | None = None
    if tracking_uri is not None:
        data_manifest_lineage = (
            load_data_manifest_lineage(resolved_manifest_path)
            if resolved_manifest_path.is_file()
            else None
        )
        git_lineage = resolve_git_lineage(resolved_root)
        tracker = Mlflow3SqliteTracker(
            tracking_uri,
            base_dir=resolved_root,
            artifact_root=artifact_root,
        )
        mlflow_experiment_id, mlflow_run_id = _log_threshold_evaluation_to_mlflow(
            tracker=tracker,
            experiment_name=experiment_name,
            report=report,
            policy=policy,
            oof_content_sha256=oof_sha256,
            data_manifest_lineage=data_manifest_lineage,
            git_lineage=git_lineage,
        )

    elapsed = time.perf_counter() - t0
    last_run_path: Path | None = None
    result = ThresholdEvaluationRunResult(
        report=report,
        policy=policy,
        oof_content_sha256=oof_sha256,
        mlflow_run_id=mlflow_run_id,
        mlflow_experiment_id=mlflow_experiment_id,
        elapsed_seconds=elapsed,
        report_path=written_report_path,
        last_run_path=None,
    )
    if write_last_run:
        target_last_run = resolved_processed / DEFAULT_LAST_THRESHOLDS_RUN_FILENAME
        _write_json_atomic(result.to_local_audit_dict(), target_last_run)
        last_run_path = target_last_run
        result = ThresholdEvaluationRunResult(
            report=report,
            policy=policy,
            oof_content_sha256=oof_sha256,
            mlflow_run_id=mlflow_run_id,
            mlflow_experiment_id=mlflow_experiment_id,
            elapsed_seconds=elapsed,
            report_path=written_report_path,
            last_run_path=last_run_path,
        )

    return result
