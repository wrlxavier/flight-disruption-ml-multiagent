"""Dedicated CLI entrypoint for offline ML evaluation studies and rolling-origin runs.

Kept separate from :mod:`flight_ml.infrastructure.data.cli` and
:mod:`flight_ml.infrastructure.features.cli` so lightweight raw data and feature
materialization commands never import ``lightgbm``, ``numpy``, or ``mlflow``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from flight_ml.domain import DomainError, FeatureStep, TargetName
from flight_ml.infrastructure.data.manifest import DEFAULT_MANIFEST_REL_PATH, DataManifestError
from flight_ml.infrastructure.evaluation.ablation import (
    DEFAULT_ABLATION_REPORT_REL_PATH,
    DEFAULT_ABLATION_THREADS,
    DEFAULT_LAST_TRAIN_RUN_FILENAME,
    DEFAULT_SELECTION_EXPERIMENT_NAME,
    DEFAULT_SELECTION_REPORT_FILENAME,
    DEFAULT_STEP3_CONFIG_REL_PATH,
    DEFAULT_STEP3_OOF_FILENAME,
    load_step3_model_config,
    run_ablation_ladder_and_targets,
    run_step3_selection_study,
    save_step3_model_config,
)
from flight_ml.infrastructure.evaluation.calibration import (
    DEFAULT_CALIBRATED_OOF_FILENAME,
    DEFAULT_CALIBRATION_CONFIG_REL_PATH,
    DEFAULT_CALIBRATION_EXPERIMENT_NAME,
    DEFAULT_CALIBRATION_REPORT_REL_PATH,
    DEFAULT_LAST_CALIBRATION_RUN_FILENAME,
    load_calibration_config,
    run_walk_forward_calibration_study,
)
from flight_ml.infrastructure.evaluation.champion_promotion import (
    DEFAULT_CHAMPION_EXPERIMENT_NAME,
    DEFAULT_CHAMPION_REPORT_REL_PATH,
    DEFAULT_LAST_CHAMPION_RUN_FILENAME,
    DEFAULT_PROMOTION_LATENCY_SAMPLES,
    DEFAULT_PROMOTION_LATENCY_WARMUP,
    PromotionGateConfig,
    run_champion_registration_from_processed,
)
from flight_ml.infrastructure.evaluation.drift import (
    DEFAULT_DRIFT_EXPERIMENT_NAME,
    DEFAULT_DRIFT_REPORT_REL_PATH,
    DEFAULT_LAST_DRIFT_RUN_FILENAME,
    run_drift_governance_analysis_from_processed,
)
from flight_ml.infrastructure.evaluation.holdout_evaluation import (
    DEFAULT_HOLDOUT_EXPERIMENT_NAME,
    DEFAULT_HOLDOUT_REPORT_REL_PATH,
    DEFAULT_HOLDOUT_SCORING_CHUNK_SIZE,
    DEFAULT_HOLDOUT_SCORING_THREADS,
    DEFAULT_LAST_HOLDOUT_RUN_FILENAME,
    run_blind_holdout_evaluation_from_interim,
)
from flight_ml.infrastructure.evaluation.lag_sensitivity import (
    DEFAULT_UNTUNED_LGBM_NUM_BOOST_ROUND,
    DEFAULT_UNTUNED_LGBM_SEED,
    DEFAULT_UNTUNED_LGBM_THREADS,
    LAG_SENSITIVITY_REPORT_FILENAME,
    run_2025_lag_sensitivity_from_interim,
)
from flight_ml.infrastructure.evaluation.rolling_origin import (
    DEFAULT_HARNESS_EXPERIMENT_NAME,
    DEFAULT_ROLLING_ORIGIN_BOOST_ROUNDS,
    DEFAULT_ROLLING_ORIGIN_SEED,
    DEFAULT_ROLLING_ORIGIN_THREADS,
    RollingOriginConfig,
    run_rolling_origin_from_processed,
)
from flight_ml.infrastructure.evaluation.threshold_tuning import (
    DEFAULT_LAST_THRESHOLDS_RUN_FILENAME,
    DEFAULT_THRESHOLDS_EXPERIMENT_NAME,
    DEFAULT_THRESHOLDS_REPORT_REL_PATH,
    run_threshold_evaluation_from_processed,
)
from flight_ml.infrastructure.evaluation.treeshap_benchmark import (
    DEFAULT_BENCHMARK_REPORT_REL_PATH,
    DEFAULT_BENCHMARK_SAMPLES,
    DEFAULT_BENCHMARK_SEED,
    DEFAULT_BENCHMARK_THREADS,
    DEFAULT_BENCHMARK_WARMUP,
    run_treeshap_latency_benchmark_from_processed,
)
from flight_ml.infrastructure.ml.drift_policy import DEFAULT_DRIFT_THRESHOLDS_REL_PATH
from flight_ml.infrastructure.ml.threshold_policy import DEFAULT_DECISION_THRESHOLDS_REL_PATH
from flight_ml.infrastructure.mlops.mlflow_tracking import (
    Mlflow3SqliteTracker,
    resolve_default_model_name,
    resolve_default_tracking_uri,
)
from flight_ml.infrastructure.mlops.model_registry import rollback_champion

_STEP_CHOICES: dict[str, FeatureStep] = {
    "step1": FeatureStep.STEP_1_SCHEDULE_HISTORY,
    "step2": FeatureStep.STEP_2_NETWORK_CASCADE,
    "step3": FeatureStep.STEP_3_WEATHER_METAR,
}


def _parse_key_value_tags(raw_tags: Sequence[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for entry in raw_tags:
        if "=" not in entry:
            raise ValueError(f"Invalid --tag {entry!r}; expected KEY=VALUE format.")
        key, value = entry.split("=", 1)
        clean_key = key.strip()
        clean_val = value.strip()
        if not clean_key or not clean_val:
            raise ValueError(f"Invalid --tag {entry!r}; key and value must be non-empty.")
        parsed[clean_key] = clean_val
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flight-eval",
        description="Run holdout-isolated 2025 model and feature evaluation studies.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root directory (defaults to current working directory).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    lag_parser = subparsers.add_parser(
        "lag-sensitivity",
        help=(
            "Measure on 2025 (12 rolling-origin folds, zero 2026 rows) how "
            "Step 0 and Step 1 performance changes under the 27-day ANAC VRA lag."
        ),
    )
    lag_parser.add_argument(
        "--interim-dir",
        type=Path,
        default=None,
        help="Directory containing interim Parquet files (default: <repo-root>/data/interim).",
    )
    lag_parser.add_argument(
        "--num-boost-round",
        type=int,
        default=DEFAULT_UNTUNED_LGBM_NUM_BOOST_ROUND,
        help=(
            "Untuned LightGBM boosting iterations "
            f"(default: {DEFAULT_UNTUNED_LGBM_NUM_BOOST_ROUND})."
        ),
    )
    lag_parser.add_argument(
        "--num-threads",
        type=int,
        default=DEFAULT_UNTUNED_LGBM_THREADS,
        help=f"CPU thread count for LightGBM (default: {DEFAULT_UNTUNED_LGBM_THREADS}).",
    )
    lag_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_UNTUNED_LGBM_SEED,
        help=f"Fixed RNG seed (default: {DEFAULT_UNTUNED_LGBM_SEED}).",
    )
    lag_parser.add_argument(
        "--write-json",
        action="store_true",
        help=(f"Persist the report JSON to <interim-dir>/{LAG_SENSITIVITY_REPORT_FILENAME}."),
    )
    lag_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the lag-sensitivity report as formatted JSON instead of human-readable text.",
    )

    ro_parser = subparsers.add_parser(
        "rolling-origin",
        help=(
            "Run deterministic 12-fold 2025 CPU LightGBM rolling-origin validation "
            "over data/processed/ (zero 2026 rows) and log to MLflow 3 SQLite."
        ),
    )
    ro_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Directory containing processed feature Parquet matrices "
        "(default: <repo-root>/data/processed).",
    )
    ro_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=f"Path to data/manifest.json (default: <repo-root>/{DEFAULT_MANIFEST_REL_PATH}).",
    )
    ro_parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help=(
            "MLflow 3 SQLite tracking URI (default: MLFLOW_TRACKING_URI from env/.env "
            "or sqlite:///mlflow.db)."
        ),
    )
    ro_parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Optional MLflow local artifact root directory (default: <db-dir>/mlartifacts).",
    )
    ro_parser.add_argument(
        "--experiment",
        type=str,
        default=DEFAULT_HARNESS_EXPERIMENT_NAME,
        help=f"MLflow experiment name (default: {DEFAULT_HARNESS_EXPERIMENT_NAME}).",
    )
    ro_parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional explicit MLflow run name.",
    )
    ro_parser.add_argument(
        "--step",
        choices=tuple(_STEP_CHOICES.keys()),
        default="step3",
        help="Feature step from FEATURE_REGISTRY_V1 (default: step3).",
    )
    ro_parser.add_argument(
        "--target",
        choices=tuple(t.value for t in TargetName),
        default=TargetName.Y_SEV60.value,
        help=f"Binary arrival-delay target (default: {TargetName.Y_SEV60.value}).",
    )
    ro_parser.add_argument(
        "--num-boost-round",
        type=int,
        default=DEFAULT_ROLLING_ORIGIN_BOOST_ROUNDS,
        help=f"Fixed LightGBM boosting rounds (default: {DEFAULT_ROLLING_ORIGIN_BOOST_ROUNDS}).",
    )
    ro_parser.add_argument(
        "--num-threads",
        type=int,
        default=DEFAULT_ROLLING_ORIGIN_THREADS,
        help=f"Fixed positive CPU thread count (default: {DEFAULT_ROLLING_ORIGIN_THREADS}).",
    )
    ro_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_ROLLING_ORIGIN_SEED,
        help=f"Fixed RNG seed (default: {DEFAULT_ROLLING_ORIGIN_SEED}).",
    )
    ro_parser.add_argument(
        "--tag",
        action="append",
        default=[],
        help="Additional MLflow run tag in KEY=VALUE format (repeatable).",
    )
    ro_parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Run validation without writing to MLflow (diagnostics only).",
    )
    ro_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the run summary as formatted JSON instead of human-readable text.",
    )

    train_parser = subparsers.add_parser(
        "train",
        help=(
            "Re-run the canonical 2025 ablation ladder (Steps 0-3, persisting both "
            "step1_checkout_lag27d and step1_live_lag0d) and target comparison "
            "(y_del15/y_sev45/y_sev60) into MLflow 3 SQLite."
        ),
    )
    train_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Frozen Step 3 model config JSON "
            f"(default: <repo-root>/{DEFAULT_STEP3_CONFIG_REL_PATH})."
        ),
    )
    train_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Processed feature matrices dir (default: <repo-root>/data/processed).",
    )
    train_parser.add_argument(
        "--interim-dir",
        type=Path,
        default=None,
        help="Interim Parquet dir for 27d-lagged Step 1 (default: <repo-root>/data/interim).",
    )
    train_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=f"Path to data/manifest.json (default: <repo-root>/{DEFAULT_MANIFEST_REL_PATH}).",
    )
    train_parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow 3 SQLite tracking URI (default: MLFLOW_TRACKING_URI or sqlite:///mlflow.db).",
    )
    train_parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Optional MLflow local artifact root directory.",
    )
    train_parser.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help=(
            "Path to persist deterministic aggregated ablation governance JSON "
            f"(default: <repo-root>/{DEFAULT_ABLATION_REPORT_REL_PATH})."
        ),
    )
    train_parser.add_argument(
        "--no-write-report",
        action="store_true",
        help="Skip writing the deterministic aggregated ablation report JSON.",
    )
    train_parser.add_argument(
        "--skip-targets",
        action="store_true",
        help="Run Steps 0-3 on y_sev60 only, skipping comparative y_del15/y_sev45 runs.",
    )
    train_parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Run ladder without writing to MLflow (diagnostics only).",
    )
    train_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the deterministic ablation report JSON to stdout.",
    )

    sel_parser = subparsers.add_parser(
        "select-step3",
        help=(
            "Run the lean pre-registered 2025 Step 3 hyperparameter (H0..H6) and "
            "feature-subset (F0..F3) selection study on 2025 rolling-origin folds."
        ),
    )
    sel_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Processed feature matrices dir (default: <repo-root>/data/processed).",
    )
    sel_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=f"Path to data/manifest.json (default: <repo-root>/{DEFAULT_MANIFEST_REL_PATH}).",
    )
    sel_parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow 3 SQLite tracking URI (default: MLFLOW_TRACKING_URI or sqlite:///mlflow.db).",
    )
    sel_parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Optional MLflow local artifact root directory.",
    )
    sel_parser.add_argument(
        "--experiment",
        type=str,
        default=DEFAULT_SELECTION_EXPERIMENT_NAME,
        help=f"MLflow experiment name (default: {DEFAULT_SELECTION_EXPERIMENT_NAME}).",
    )
    sel_parser.add_argument(
        "--num-threads",
        type=int,
        default=DEFAULT_ABLATION_THREADS,
        help=f"Fixed positive CPU thread count (default: {DEFAULT_ABLATION_THREADS}).",
    )
    sel_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_ROLLING_ORIGIN_SEED,
        help=f"Fixed RNG seed (default: {DEFAULT_ROLLING_ORIGIN_SEED}).",
    )
    sel_parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help=(
            "Output path for full selection study JSON "
            f"(default: <processed-dir>/{DEFAULT_SELECTION_REPORT_FILENAME})."
        ),
    )
    sel_parser.add_argument(
        "--write-config",
        type=Path,
        default=None,
        help="Optional path to write the recommended Step3ModelConfig JSON.",
    )
    sel_parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Run selection study without writing to MLflow.",
    )
    sel_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the selection study summary as formatted JSON.",
    )

    cal_parser = subparsers.add_parser(
        "calibrate",
        help=(
            "Run strictly forward-in-time 2025 expanding monthly walk-forward "
            "probability calibration (Raw vs. Platt vs. Isotonic via FrozenEstimator) "
            "and apply the pre-registered Section 3.2 selection rule."
        ),
    )
    cal_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Frozen Step 3 model config JSON "
            f"(default: <repo-root>/{DEFAULT_STEP3_CONFIG_REL_PATH})."
        ),
    )
    cal_parser.add_argument(
        "--oof-parquet",
        type=Path,
        default=None,
        help=(
            "2025 Step 3 OOF predictions Parquet "
            f"(default: <repo-root>/data/processed/{DEFAULT_STEP3_OOF_FILENAME})."
        ),
    )
    cal_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Processed artifacts dir (default: <repo-root>/data/processed).",
    )
    cal_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=f"Path to data/manifest.json (default: <repo-root>/{DEFAULT_MANIFEST_REL_PATH}).",
    )
    cal_parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow 3 SQLite tracking URI (default: MLFLOW_TRACKING_URI or sqlite:///mlflow.db).",
    )
    cal_parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Optional MLflow local artifact root directory.",
    )
    cal_parser.add_argument(
        "--experiment",
        type=str,
        default=DEFAULT_CALIBRATION_EXPERIMENT_NAME,
        help=f"MLflow experiment name (default: {DEFAULT_CALIBRATION_EXPERIMENT_NAME}).",
    )
    cal_parser.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help=(
            "Path to persist deterministic aggregated calibration report JSON "
            f"(default: <repo-root>/{DEFAULT_CALIBRATION_REPORT_REL_PATH})."
        ),
    )
    cal_parser.add_argument(
        "--output-config",
        type=Path,
        default=None,
        help=(
            "Path to persist frozen calibration selection config JSON "
            f"(default: <repo-root>/{DEFAULT_CALIBRATION_CONFIG_REL_PATH})."
        ),
    )
    cal_parser.add_argument(
        "--no-write-report",
        action="store_true",
        help="Skip writing deterministic calibration report JSON.",
    )
    cal_parser.add_argument(
        "--no-write-config",
        action="store_true",
        help="Skip writing frozen calibration config JSON.",
    )
    cal_parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Run calibration study without writing to MLflow (diagnostics only).",
    )
    cal_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the deterministic calibration report JSON to stdout.",
    )

    bench_parser = subparsers.add_parser(
        "benchmark-treeshap",
        help=(
            "Run the 1-thread CPU LightGBM TreeSHAP latency and additivity benchmark "
            "(with vs. without pred_contrib=True; zero 2026 holdout rows)."
        ),
    )
    bench_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Frozen Step 3 model config JSON "
            f"(default: <repo-root>/{DEFAULT_STEP3_CONFIG_REL_PATH})."
        ),
    )
    bench_parser.add_argument(
        "--calibration-config",
        type=Path,
        default=None,
        help=(
            "Frozen calibration config JSON "
            f"(default: <repo-root>/{DEFAULT_CALIBRATION_CONFIG_REL_PATH})."
        ),
    )
    bench_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Processed feature matrices dir (default: <repo-root>/data/processed).",
    )
    bench_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=f"Path to data/manifest.json (default: <repo-root>/{DEFAULT_MANIFEST_REL_PATH}).",
    )
    bench_parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_BENCHMARK_SAMPLES,
        help=(
            "Number of 2025 single-flight inferences to time "
            f"(default: {DEFAULT_BENCHMARK_SAMPLES})."
        ),
    )
    bench_parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_BENCHMARK_WARMUP,
        help=f"Number of warmup iterations before timing (default: {DEFAULT_BENCHMARK_WARMUP}).",
    )
    bench_parser.add_argument(
        "--num-threads",
        type=int,
        default=DEFAULT_BENCHMARK_THREADS,
        help=f"CPU threads for inference timing (default: {DEFAULT_BENCHMARK_THREADS}).",
    )
    bench_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BENCHMARK_SEED,
        help=f"Deterministic flight-sampling seed (default: {DEFAULT_BENCHMARK_SEED}).",
    )
    bench_parser.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help=(
            "Path to write aggregated benchmark report JSON "
            f"(default: <repo-root>/{DEFAULT_BENCHMARK_REPORT_REL_PATH})."
        ),
    )
    bench_parser.add_argument(
        "--no-write-report",
        action="store_true",
        help="Skip writing the aggregated benchmark report JSON.",
    )
    bench_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the benchmark report JSON to stdout.",
    )

    reg_parser = subparsers.add_parser(
        "register-champion",
        help=(
            "Fit the 2023-2024 booster and 2025 boundary-purged FrozenEstimator "
            "calibrator, register atomically as @challenger with lineage tags, "
            "run automated promotion gates, and promote @champion."
        ),
    )
    reg_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Frozen Step 3 model config JSON "
            f"(default: <repo-root>/{DEFAULT_STEP3_CONFIG_REL_PATH})."
        ),
    )
    reg_parser.add_argument(
        "--calibration-config",
        type=Path,
        default=None,
        help=(
            "Frozen calibration config JSON "
            f"(default: <repo-root>/{DEFAULT_CALIBRATION_CONFIG_REL_PATH})."
        ),
    )
    reg_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Processed feature matrices dir (default: <repo-root>/data/processed).",
    )
    reg_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=f"Path to data/manifest.json (default: <repo-root>/{DEFAULT_MANIFEST_REL_PATH}).",
    )
    reg_parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow 3 SQLite tracking URI (default: MLFLOW_TRACKING_URI or sqlite:///mlflow.db).",
    )
    reg_parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Optional MLflow local artifact root directory.",
    )
    reg_parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Registered model name (default: MLFLOW_MODEL_NAME or flight-disruption-t2h).",
    )
    reg_parser.add_argument(
        "--experiment",
        type=str,
        default=DEFAULT_CHAMPION_EXPERIMENT_NAME,
        help=f"MLflow experiment name (default: {DEFAULT_CHAMPION_EXPERIMENT_NAME}).",
    )
    reg_parser.add_argument(
        "--latency-samples",
        type=int,
        default=DEFAULT_PROMOTION_LATENCY_SAMPLES,
        help=(
            "Single-flight samples timed on reloaded @challenger "
            f"(default: {DEFAULT_PROMOTION_LATENCY_SAMPLES})."
        ),
    )
    reg_parser.add_argument(
        "--latency-warmup",
        type=int,
        default=DEFAULT_PROMOTION_LATENCY_WARMUP,
        help=(
            "Warmup iterations before latency timing "
            f"(default: {DEFAULT_PROMOTION_LATENCY_WARMUP})."
        ),
    )
    reg_parser.add_argument(
        "--skip-pytest-leakage",
        action="store_true",
        help="Skip invoking `pytest -m leakage` subprocess during gate evaluation (diagnostics).",
    )
    reg_parser.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help=(
            "Path to persist aggregated champion governance JSON "
            f"(default: <repo-root>/{DEFAULT_CHAMPION_REPORT_REL_PATH})."
        ),
    )
    reg_parser.add_argument(
        "--no-write-report",
        action="store_true",
        help="Skip writing the aggregated champion governance report JSON.",
    )
    reg_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the governance report JSON to stdout.",
    )

    rb_parser = subparsers.add_parser(
        "rollback-champion",
        help=(
            "Roll back the @champion alias to the previous registered version "
            "(aliases only; stages are never used)."
        ),
    )
    rb_parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow 3 SQLite tracking URI (default: MLFLOW_TRACKING_URI or sqlite:///mlflow.db).",
    )
    rb_parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Optional MLflow local artifact root directory.",
    )
    rb_parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Registered model name (default: MLFLOW_MODEL_NAME or flight-disruption-t2h).",
    )
    rb_parser.add_argument(
        "--to-version",
        type=str,
        default=None,
        help=(
            "Explicit version number to reassign @champion to "
            "(default: promotion.previous_champion_version tag)."
        ),
    )
    rb_parser.add_argument(
        "--reason",
        type=str,
        default="cli_rollback",
        help="Audit reason recorded on the rolled-back model version tags.",
    )
    rb_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit rollback result JSON to stdout.",
    )

    thr_parser = subparsers.add_parser(
        "thresholds",
        help=(
            "Evaluate the versioned criticality threshold policy and sensitivity "
            "tables strictly on 2025 calibrated OOF predictions (zero 2026 rows)."
        ),
    )
    thr_parser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help=(
            "Versioned decision thresholds config JSON "
            f"(default: <repo-root>/{DEFAULT_DECISION_THRESHOLDS_REL_PATH})."
        ),
    )
    thr_parser.add_argument(
        "--oof-parquet",
        type=Path,
        default=None,
        help=(
            "2025 calibrated OOF predictions Parquet "
            f"(default: <repo-root>/data/processed/{DEFAULT_CALIBRATED_OOF_FILENAME})."
        ),
    )
    thr_parser.add_argument(
        "--calibration-config",
        type=Path,
        default=None,
        help=(
            "Frozen calibration config JSON "
            f"(default: <repo-root>/{DEFAULT_CALIBRATION_CONFIG_REL_PATH})."
        ),
    )
    thr_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Processed artifacts dir (default: <repo-root>/data/processed).",
    )
    thr_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=f"Path to data/manifest.json (default: <repo-root>/{DEFAULT_MANIFEST_REL_PATH}).",
    )
    thr_parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow 3 SQLite tracking URI (default: MLFLOW_TRACKING_URI or sqlite:///mlflow.db).",
    )
    thr_parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Optional MLflow local artifact root directory.",
    )
    thr_parser.add_argument(
        "--experiment",
        type=str,
        default=DEFAULT_THRESHOLDS_EXPERIMENT_NAME,
        help=f"MLflow experiment name (default: {DEFAULT_THRESHOLDS_EXPERIMENT_NAME}).",
    )
    thr_parser.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help=(
            "Path to persist deterministic aggregated threshold report JSON "
            f"(default: <repo-root>/{DEFAULT_THRESHOLDS_REPORT_REL_PATH})."
        ),
    )
    thr_parser.add_argument(
        "--no-write-report",
        action="store_true",
        help="Skip writing deterministic threshold report JSON.",
    )
    thr_parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Run threshold evaluation without writing to MLflow (diagnostics only).",
    )
    thr_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the deterministic threshold report JSON to stdout.",
    )

    ho_parser = subparsers.add_parser(
        "evaluate-holdout",
        help=(
            "Run the one-shot blind Jan-Oct/2026 holdout evaluation on the frozen "
            "@champion model (requires explicit --confirm-final-evaluation)."
        ),
    )
    ho_parser.add_argument(
        "--confirm-final-evaluation",
        action="store_true",
        help=(
            "Explicitly confirm reading the blind Jan-Oct/2026 holdout outcomes "
            "(required; fails closed when omitted)."
        ),
    )
    ho_parser.add_argument(
        "--interim-dir",
        type=Path,
        default=None,
        help="Directory containing interim Parquet files (default: <repo-root>/data/interim).",
    )
    ho_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help=(
            "Processed artifacts dir for local run audit JSON "
            "(default: <repo-root>/data/processed)."
        ),
    )
    ho_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=f"Path to data/manifest.json (default: <repo-root>/{DEFAULT_MANIFEST_REL_PATH}).",
    )
    ho_parser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help=(
            "Frozen decision thresholds config JSON "
            f"(default: <repo-root>/{DEFAULT_DECISION_THRESHOLDS_REL_PATH})."
        ),
    )
    ho_parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow 3 SQLite tracking URI (default: MLFLOW_TRACKING_URI or sqlite:///mlflow.db).",
    )
    ho_parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Optional MLflow local artifact root directory.",
    )
    ho_parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Registered model name (default: MLFLOW_MODEL_NAME or flight-disruption-t2h).",
    )
    ho_parser.add_argument(
        "--experiment",
        type=str,
        default=DEFAULT_HOLDOUT_EXPERIMENT_NAME,
        help=f"MLflow experiment name (default: {DEFAULT_HOLDOUT_EXPERIMENT_NAME}).",
    )
    ho_parser.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help=(
            "Path to persist aggregated holdout evaluation JSON "
            f"(default: <repo-root>/{DEFAULT_HOLDOUT_REPORT_REL_PATH})."
        ),
    )
    ho_parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_HOLDOUT_SCORING_CHUNK_SIZE,
        help=f"Row chunk size for scoring (default: {DEFAULT_HOLDOUT_SCORING_CHUNK_SIZE}).",
    )
    ho_parser.add_argument(
        "--num-threads",
        type=int,
        default=DEFAULT_HOLDOUT_SCORING_THREADS,
        help=f"CPU threads for LightGBM scoring (default: {DEFAULT_HOLDOUT_SCORING_THREADS}).",
    )
    ho_parser.add_argument(
        "--fail-on-rerun",
        action="store_true",
        help=(
            "Exit non-zero before touching holdout data if this champion version "
            "was already evaluated."
        ),
    )
    ho_parser.add_argument(
        "--no-write-report",
        action="store_true",
        help="Skip writing the aggregated holdout report JSON.",
    )
    ho_parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Skip logging the evaluation run to MLflow (still loads @champion and checks ledger).",
    )
    ho_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the aggregated holdout evaluation report JSON to stdout.",
    )

    drift_parser = subparsers.add_parser(
        "drift",
        help=(
            "Compute 2024-2025 PSI, KS, prior shift, 27-day ANAC label-lag "
            "reconciliation, and governance-only SBPA/PTB regime-shift reports "
            "(zero 2026 holdout rows)."
        ),
    )
    drift_parser.add_argument(
        "--policy",
        type=Path,
        default=None,
        help=(
            "Pre-registered drift thresholds config JSON "
            f"(default: <repo-root>/{DEFAULT_DRIFT_THRESHOLDS_REL_PATH})."
        ),
    )
    drift_parser.add_argument(
        "--threshold-policy",
        type=Path,
        default=None,
        help=(
            "Frozen decision thresholds config JSON for monthly gate alert rates "
            f"(default: <repo-root>/{DEFAULT_DECISION_THRESHOLDS_REL_PATH})."
        ),
    )
    drift_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Processed feature/OOF Parquet dir (default: <repo-root>/data/processed).",
    )
    drift_parser.add_argument(
        "--interim-dir",
        type=Path,
        default=None,
        help=(
            "Interim Parquet dir for scheduled/cancelled counts "
            "(default: <repo-root>/data/interim)."
        ),
    )
    drift_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=f"Path to data/manifest.json (default: <repo-root>/{DEFAULT_MANIFEST_REL_PATH}).",
    )
    drift_parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow 3 SQLite tracking URI (default: MLFLOW_TRACKING_URI or sqlite:///mlflow.db).",
    )
    drift_parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Optional MLflow local artifact root directory.",
    )
    drift_parser.add_argument(
        "--experiment",
        type=str,
        default=DEFAULT_DRIFT_EXPERIMENT_NAME,
        help=f"MLflow experiment name (default: {DEFAULT_DRIFT_EXPERIMENT_NAME}).",
    )
    drift_parser.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help=(
            "Path to persist deterministic aggregated drift governance JSON "
            f"(default: <repo-root>/{DEFAULT_DRIFT_REPORT_REL_PATH})."
        ),
    )
    drift_parser.add_argument(
        "--no-write-report",
        action="store_true",
        help="Skip writing deterministic drift governance report JSON.",
    )
    drift_parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Run drift analysis without writing to MLflow (diagnostics only).",
    )
    drift_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the deterministic aggregated drift governance report JSON to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested evaluation subcommand and return a POSIX exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    repo_root: Path = args.repo_root.resolve()

    try:
        if args.command == "lag-sensitivity":
            interim_dir = (
                args.interim_dir.resolve()
                if args.interim_dir is not None
                else repo_root / "data" / "interim"
            )
            report = run_2025_lag_sensitivity_from_interim(
                interim_dir,
                num_boost_round=int(args.num_boost_round),
                num_threads=int(args.num_threads),
                seed=int(args.seed),
                write_json=bool(args.write_json),
            )
            if args.as_json:
                print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
            else:
                print(report.format_text())
                if args.write_json:
                    print(
                        f"\nWrote lag-sensitivity report JSON: "
                        f"{interim_dir / LAG_SENSITIVITY_REPORT_FILENAME}"
                    )
            return 0

        if args.command == "rolling-origin":
            processed_dir = (
                args.processed_dir.resolve()
                if args.processed_dir is not None
                else repo_root / "data" / "processed"
            )
            manifest_path = (
                args.manifest.resolve()
                if args.manifest is not None
                else repo_root / DEFAULT_MANIFEST_REL_PATH
            )
            tracking_uri: str | None = None
            if not args.no_mlflow:
                tracking_uri = (
                    str(args.tracking_uri)
                    if args.tracking_uri is not None
                    else resolve_default_tracking_uri(repo_root=repo_root)
                )
            extra_tags = _parse_key_value_tags(args.tag)

            config = RollingOriginConfig(
                target_column=TargetName(args.target),
                step=_STEP_CHOICES[args.step],
                seed=int(args.seed),
                num_threads=int(args.num_threads),
                num_boost_round=int(args.num_boost_round),
                experiment_name=str(args.experiment),
                run_name=args.run_name,
                tracking_uri=tracking_uri,
                artifact_root=(
                    args.artifact_root.resolve() if args.artifact_root is not None else None
                ),
                manifest_path=manifest_path,
                extra_tags=extra_tags,
            )
            result = run_rolling_origin_from_processed(
                processed_dir,
                config=config,
                repo_root=repo_root,
            )
            if args.as_json:
                print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
            else:
                print(result.format_text())
            return 0

        if args.command == "train":
            config_path = (
                args.config.resolve()
                if args.config is not None
                else repo_root / DEFAULT_STEP3_CONFIG_REL_PATH
            )
            processed_dir = (
                args.processed_dir.resolve()
                if args.processed_dir is not None
                else repo_root / "data" / "processed"
            )
            interim_dir = (
                args.interim_dir.resolve()
                if args.interim_dir is not None
                else repo_root / "data" / "interim"
            )
            manifest_path = (
                args.manifest.resolve()
                if args.manifest is not None
                else repo_root / DEFAULT_MANIFEST_REL_PATH
            )
            tracking_uri = None
            if not args.no_mlflow:
                tracking_uri = (
                    str(args.tracking_uri)
                    if args.tracking_uri is not None
                    else resolve_default_tracking_uri(repo_root=repo_root)
                )
            output_report_path: Path | None = None
            if not args.no_write_report:
                output_report_path = (
                    args.output_report.resolve()
                    if args.output_report is not None
                    else repo_root / DEFAULT_ABLATION_REPORT_REL_PATH
                )

            model_cfg = load_step3_model_config(config_path)
            ladder_report = run_ablation_ladder_and_targets(
                model_config=model_cfg,
                processed_dir=processed_dir,
                interim_dir=interim_dir,
                repo_root=repo_root,
                manifest_path=manifest_path,
                tracking_uri=tracking_uri,
                artifact_root=(
                    args.artifact_root.resolve() if args.artifact_root is not None else None
                ),
                include_targets=not bool(args.skip_targets),
                output_report_path=output_report_path,
                output_runtime_path=processed_dir / DEFAULT_LAST_TRAIN_RUN_FILENAME,
                output_oof_path=processed_dir / DEFAULT_STEP3_OOF_FILENAME,
            )
            if args.as_json:
                print(json.dumps(ladder_report.to_deterministic_dict(), indent=2, sort_keys=True))
            else:
                print(ladder_report.format_text())
                if output_report_path is not None:
                    print(f"\nDeterministic ablation report: {output_report_path}")
                print(
                    f"Step 3 2025 OOF predictions:   {processed_dir / DEFAULT_STEP3_OOF_FILENAME}"
                )
            return 0

        if args.command == "select-step3":
            processed_dir = (
                args.processed_dir.resolve()
                if args.processed_dir is not None
                else repo_root / "data" / "processed"
            )
            manifest_path = (
                args.manifest.resolve()
                if args.manifest is not None
                else repo_root / DEFAULT_MANIFEST_REL_PATH
            )
            tracking_uri = None
            if not args.no_mlflow:
                tracking_uri = (
                    str(args.tracking_uri)
                    if args.tracking_uri is not None
                    else resolve_default_tracking_uri(repo_root=repo_root)
                )
            output_json = (
                args.output_json.resolve()
                if args.output_json is not None
                else processed_dir / DEFAULT_SELECTION_REPORT_FILENAME
            )
            selection_report = run_step3_selection_study(
                processed_dir=processed_dir,
                repo_root=repo_root,
                manifest_path=manifest_path,
                tracking_uri=tracking_uri,
                artifact_root=(
                    args.artifact_root.resolve() if args.artifact_root is not None else None
                ),
                experiment_name=str(args.experiment),
                seed=int(args.seed),
                num_threads=int(args.num_threads),
                output_json_path=output_json,
            )
            if args.write_config is not None:
                save_step3_model_config(
                    selection_report.recommended_config,
                    args.write_config.resolve(),
                )
            if args.as_json:
                print(json.dumps(selection_report.to_dict(), indent=2, sort_keys=True))
            else:
                print(selection_report.format_text())
                print(f"\nSelection report JSON: {output_json}")
            return 0

        if args.command == "calibrate":
            config_path = (
                args.config.resolve()
                if args.config is not None
                else repo_root / DEFAULT_STEP3_CONFIG_REL_PATH
            )
            processed_dir = (
                args.processed_dir.resolve()
                if args.processed_dir is not None
                else repo_root / "data" / "processed"
            )
            oof_path = (
                args.oof_parquet.resolve()
                if args.oof_parquet is not None
                else processed_dir / DEFAULT_STEP3_OOF_FILENAME
            )
            manifest_path = (
                args.manifest.resolve()
                if args.manifest is not None
                else repo_root / DEFAULT_MANIFEST_REL_PATH
            )
            tracking_uri = None
            if not args.no_mlflow:
                tracking_uri = (
                    str(args.tracking_uri)
                    if args.tracking_uri is not None
                    else resolve_default_tracking_uri(repo_root=repo_root)
                )
            output_report_path = None
            if not args.no_write_report:
                output_report_path = (
                    args.output_report.resolve()
                    if args.output_report is not None
                    else repo_root / DEFAULT_CALIBRATION_REPORT_REL_PATH
                )
            output_config_path = None
            if not args.no_write_config:
                output_config_path = (
                    args.output_config.resolve()
                    if args.output_config is not None
                    else repo_root / DEFAULT_CALIBRATION_CONFIG_REL_PATH
                )

            model_cfg = load_step3_model_config(config_path)
            cal_report = run_walk_forward_calibration_study(
                oof_path,
                model_config=model_cfg,
                repo_root=repo_root,
                manifest_path=manifest_path,
                tracking_uri=tracking_uri,
                artifact_root=(
                    args.artifact_root.resolve() if args.artifact_root is not None else None
                ),
                experiment_name=str(args.experiment),
                output_report_path=output_report_path,
                output_config_path=output_config_path,
                output_calibrated_oof_path=processed_dir / DEFAULT_CALIBRATED_OOF_FILENAME,
                output_runtime_path=processed_dir / DEFAULT_LAST_CALIBRATION_RUN_FILENAME,
            )
            if args.as_json:
                print(json.dumps(cal_report.to_deterministic_dict(), indent=2, sort_keys=True))
            else:
                print(cal_report.format_text())
                if output_report_path is not None:
                    print(f"\nDeterministic calibration report: {output_report_path}")
                if output_config_path is not None:
                    print(f"Frozen calibration config:        {output_config_path}")
                print(
                    f"Forward-calibrated 2025 OOF:      "
                    f"{processed_dir / DEFAULT_CALIBRATED_OOF_FILENAME}"
                )
            return 0

        if args.command == "benchmark-treeshap":
            config_path = (
                args.config.resolve()
                if args.config is not None
                else repo_root / DEFAULT_STEP3_CONFIG_REL_PATH
            )
            cal_config_path = (
                args.calibration_config.resolve()
                if args.calibration_config is not None
                else repo_root / DEFAULT_CALIBRATION_CONFIG_REL_PATH
            )
            processed_dir = (
                args.processed_dir.resolve()
                if args.processed_dir is not None
                else repo_root / "data" / "processed"
            )
            manifest_path = (
                args.manifest.resolve()
                if args.manifest is not None
                else repo_root / DEFAULT_MANIFEST_REL_PATH
            )
            output_report_path = None
            if not args.no_write_report:
                output_report_path = (
                    args.output_report.resolve()
                    if args.output_report is not None
                    else repo_root / DEFAULT_BENCHMARK_REPORT_REL_PATH
                )

            model_cfg = load_step3_model_config(config_path)
            cal_cfg = load_calibration_config(cal_config_path)
            bench_report = run_treeshap_latency_benchmark_from_processed(
                processed_dir,
                model_config=model_cfg,
                calibration_config=cal_cfg,
                repo_root=repo_root,
                manifest_path=manifest_path,
                n_samples=int(args.samples),
                warmup_runs=int(args.warmup),
                sample_seed=int(args.seed),
                num_threads=int(args.num_threads),
                output_report_path=output_report_path,
            )
            if args.as_json:
                print(json.dumps(bench_report.to_dict(), indent=2, sort_keys=True))
            else:
                print(bench_report.format_text())
                if output_report_path is not None:
                    print(f"\nAggregated benchmark report: {output_report_path}")
            return 0 if bench_report.slo_passed else 1

        if args.command == "register-champion":
            config_path = (
                args.config.resolve()
                if args.config is not None
                else repo_root / DEFAULT_STEP3_CONFIG_REL_PATH
            )
            cal_config_path = (
                args.calibration_config.resolve()
                if args.calibration_config is not None
                else repo_root / DEFAULT_CALIBRATION_CONFIG_REL_PATH
            )
            processed_dir = (
                args.processed_dir.resolve()
                if args.processed_dir is not None
                else repo_root / "data" / "processed"
            )
            manifest_path = (
                args.manifest.resolve()
                if args.manifest is not None
                else repo_root / DEFAULT_MANIFEST_REL_PATH
            )
            tracking_uri = (
                str(args.tracking_uri)
                if args.tracking_uri is not None
                else resolve_default_tracking_uri(repo_root=repo_root)
            )
            model_name = (
                str(args.model_name)
                if args.model_name is not None
                else resolve_default_model_name(repo_root=repo_root)
            )
            output_report_path = None
            if not args.no_write_report:
                output_report_path = (
                    args.output_report.resolve()
                    if args.output_report is not None
                    else repo_root / DEFAULT_CHAMPION_REPORT_REL_PATH
                )

            model_cfg = load_step3_model_config(config_path)
            cal_cfg = load_calibration_config(cal_config_path)
            gate_cfg = PromotionGateConfig(
                latency_sample_count=int(args.latency_samples),
                latency_warmup_count=int(args.latency_warmup),
                run_pytest_leakage_suite=not bool(args.skip_pytest_leakage),
            )
            reg_report = run_champion_registration_from_processed(
                processed_dir,
                model_config=model_cfg,
                calibration_config=cal_cfg,
                repo_root=repo_root,
                manifest_path=manifest_path,
                tracking_uri=tracking_uri,
                artifact_root=(
                    args.artifact_root.resolve() if args.artifact_root is not None else None
                ),
                model_name=model_name,
                experiment_name=str(args.experiment),
                gate_config=gate_cfg,
                output_report_path=output_report_path,
                output_runtime_path=processed_dir / DEFAULT_LAST_CHAMPION_RUN_FILENAME,
            )
            if args.as_json:
                print(json.dumps(reg_report.to_governance_dict(), indent=2, sort_keys=True))
            else:
                print(reg_report.format_text())
                if output_report_path is not None:
                    print(f"\nGovernance report JSON:      {output_report_path}")
                print(
                    f"Runtime provenance JSON:     "
                    f"{processed_dir / DEFAULT_LAST_CHAMPION_RUN_FILENAME}"
                )
            return 0 if reg_report.promoted else 1

        if args.command == "rollback-champion":
            tracking_uri = (
                str(args.tracking_uri)
                if args.tracking_uri is not None
                else resolve_default_tracking_uri(repo_root=repo_root)
            )
            model_name = (
                str(args.model_name)
                if args.model_name is not None
                else resolve_default_model_name(repo_root=repo_root)
            )
            tracker = Mlflow3SqliteTracker(
                tracking_uri,
                base_dir=repo_root,
                artifact_root=(
                    args.artifact_root.resolve() if args.artifact_root is not None else None
                ),
            )
            rb_result = rollback_champion(
                tracker=tracker,
                model_name=model_name,
                target_version=args.to_version,
                reason=str(args.reason),
            )
            if args.as_json:
                print(json.dumps(rb_result.to_dict(), indent=2, sort_keys=True))
            else:
                print(
                    f"Rolled back models:/{rb_result.model_name}@champion: "
                    f"v{rb_result.previous_active_version} -> "
                    f"v{rb_result.rolled_back_to_version} "
                    f"(registry={rb_result.verified_feature_registry_version}, "
                    f"calibrator={rb_result.verified_calibrator_method}, "
                    f"reason={rb_result.reason})"
                )
            return 0

        if args.command == "thresholds":
            tracking_uri = None
            if not args.no_mlflow:
                tracking_uri = (
                    str(args.tracking_uri)
                    if args.tracking_uri is not None
                    else resolve_default_tracking_uri(repo_root=repo_root)
                )
            thr_result = run_threshold_evaluation_from_processed(
                repo_root=repo_root,
                policy_path=args.policy,
                oof_parquet_path=args.oof_parquet,
                calibration_config_path=args.calibration_config,
                processed_dir=args.processed_dir,
                manifest_path=args.manifest,
                output_report_path=args.output_report,
                write_report=not bool(args.no_write_report),
                write_last_run=True,
                tracking_uri=tracking_uri,
                artifact_root=(
                    args.artifact_root.resolve() if args.artifact_root is not None else None
                ),
                experiment_name=str(args.experiment),
            )
            if args.as_json:
                print(json.dumps(thr_result.report.to_dict(), indent=2, sort_keys=True))
            else:
                print(thr_result.report.format_text())
                if thr_result.report_path is not None:
                    print(f"\nGovernance report JSON:      {thr_result.report_path}")
                if thr_result.last_run_path is not None:
                    print(
                        f"Runtime provenance JSON:     "
                        f"{thr_result.last_run_path.parent / DEFAULT_LAST_THRESHOLDS_RUN_FILENAME}"
                    )
                if thr_result.mlflow_run_id is not None:
                    print(f"MLflow run ID:               {thr_result.mlflow_run_id}")
            return 0

        if args.command == "evaluate-holdout":
            ho_result = run_blind_holdout_evaluation_from_interim(
                repo_root=repo_root,
                confirm_final_evaluation=bool(args.confirm_final_evaluation),
                interim_dir=args.interim_dir,
                processed_dir=args.processed_dir,
                manifest_path=args.manifest,
                policy_path=args.policy,
                tracking_uri=args.tracking_uri,
                artifact_root=(
                    args.artifact_root.resolve() if args.artifact_root is not None else None
                ),
                model_name=args.model_name,
                experiment_name=str(args.experiment),
                output_report_path=args.output_report,
                write_report=not bool(args.no_write_report),
                write_last_run=True,
                log_to_mlflow=not bool(args.no_mlflow),
                fail_on_rerun=bool(args.fail_on_rerun),
                chunk_size=int(args.chunk_size),
                num_threads=int(args.num_threads),
            )
            if args.as_json:
                print(json.dumps(ho_result.report.to_dict(), indent=2, sort_keys=True))
            else:
                print(ho_result.report.format_text())
                if ho_result.report_path is not None:
                    print(f"\nAggregated holdout report:   {ho_result.report_path}")
                if ho_result.last_run_path is not None:
                    print(
                        f"Runtime provenance JSON:     "
                        f"{ho_result.last_run_path.parent / DEFAULT_LAST_HOLDOUT_RUN_FILENAME}"
                    )
                if ho_result.report.governance.mlflow_run_id is not None:
                    print(
                        f"MLflow run ID:               {ho_result.report.governance.mlflow_run_id}"
                    )
            return 0

        if args.command == "drift":
            tracking_uri = None
            if not args.no_mlflow:
                tracking_uri = (
                    str(args.tracking_uri)
                    if args.tracking_uri is not None
                    else resolve_default_tracking_uri(repo_root=repo_root)
                )
            drift_result = run_drift_governance_analysis_from_processed(
                repo_root=repo_root,
                policy_path=args.policy,
                processed_dir=args.processed_dir,
                interim_dir=args.interim_dir,
                manifest_path=args.manifest,
                threshold_policy_path=args.threshold_policy,
                output_report_path=args.output_report,
                write_report=not bool(args.no_write_report),
                write_last_run=True,
                tracking_uri=tracking_uri,
                artifact_root=(
                    args.artifact_root.resolve() if args.artifact_root is not None else None
                ),
                experiment_name=str(args.experiment),
            )
            if args.as_json:
                print(json.dumps(drift_result.report.to_dict(), indent=2, sort_keys=True))
            else:
                print(drift_result.report.format_text())
                if drift_result.report_path is not None:
                    print(f"\nAggregated drift report:     {drift_result.report_path}")
                if drift_result.last_run_path is not None:
                    print(
                        f"Runtime provenance JSON:     "
                        f"{drift_result.last_run_path.parent / DEFAULT_LAST_DRIFT_RUN_FILENAME}"
                    )
                if drift_result.mlflow_run_id is not None:
                    print(f"MLflow run ID:               {drift_result.mlflow_run_id}")
            return 0
    except (
        DataManifestError,
        DomainError,
        FileNotFoundError,
        LookupError,
        RuntimeError,
        ValueError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
