"""Offline atomic champion training, ``FrozenEstimator`` calibration & promotion (`M1-12`).

Strictly enforces the pre-registered ``docs/EVALUATION.md`` Section 4 boundary:
1. **Booster training window (`2023-2024` dual-purged):** fits the single Step 3
   CPU LightGBM booster and :class:`CategoricalVocabEncoder` strictly on
   ``build_initial_train_purge_spec()`` (``1,497,642`` rows; ``0`` arrivals in
   ``2025+``) so ``2025`` remains completely untouched by booster fitting.
2. **Calibrator fitting window (`2025` boundary-purged via ``FrozenEstimator``):**
   wraps that single fitted ``2023-2024`` booster in :class:`BoosterRawScoreAdapter`
   inside ``sklearn.frozen.FrozenEstimator`` (never ``cv="prefit"``) and fits
   the ``M1-10`` selected calibrator method strictly on its out-of-sample
   predictions over the ``2025`` split purged via
   :func:`build_2025_2026_boundary_purge_spec` (``765,274`` rows; ``0`` arrivals
   in ``2026+``). Never reuses the 12-fold rolling-origin OOF calibrator and
   never omits the ``2025/2026`` boundary purge.
3. **Atomic MLflow 3 registration & automated promotion gates:** registers the
   pickle-free :class:`AtomicChampionBundle` under ``@challenger`` with full
   lineage version tags (``data/manifest.json`` SHA-256 hashes, Git commit,
   training & calibration windows, feature registry version/hash), then
   executes four automated promotion checks (leakage suite, metric floors,
   1-thread CPU latency + TreeSHAP additivity, and schema/serving compatibility)
   before reassigning ``@champion``. Deprecated MLflow stages are never used.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import polars as pl
from sklearn.base import BaseEstimator, ClassifierMixin

from flight_ml.domain import (
    FEATURE_REGISTRY_V1,
    FLIGHT_KEY_COLUMN,
    HOLDOUT_START_UTC,
    INITIAL_TRAIN_END_UTC,
    TRAIN_START_UTC,
    VALIDATION_START_UTC,
    FeatureRegistry,
    FeatureStep,
    SplitLeakageError,
    build_2025_2026_boundary_purge_spec,
    build_initial_train_purge_spec,
)
from flight_ml.infrastructure.data.manifest import DEFAULT_MANIFEST_REL_PATH
from flight_ml.infrastructure.data.splits import materialize_purged_training_window
from flight_ml.infrastructure.evaluation.ablation import (
    DEFAULT_STEP3_CONFIG_REL_PATH,
    MILESTONE_M1_STEP3_GATES,
    Step3ModelConfig,
    load_step3_model_config,
)
from flight_ml.infrastructure.evaluation.calibration import (
    DEFAULT_CALIBRATION_CONFIG_REL_PATH,
    CalibrationConfig,
    MonotonicityAndBoundsCheck,
    ScoreCalibrator,
    load_calibration_config,
)
from flight_ml.infrastructure.evaluation.metrics import (
    EvaluationMetricBundle,
    evaluate_binary_predictions,
)
from flight_ml.infrastructure.evaluation.rolling_origin import (
    CategoricalVocabEncoder,
    ProcessedDevelopmentDataset,
    RollingOriginConfig,
    load_processed_development_dataset,
)
from flight_ml.infrastructure.evaluation.treeshap_benchmark import (
    TREESHAP_P95_SLO_MS,
    LatencySummary,
    summarize_latencies_ms,
)
from flight_ml.infrastructure.ml.champion_bundle import (
    ATOMIC_BUNDLE_SCHEMA_VERSION,
    AtomicChampionBundle,
    AtomicChampionMetadata,
    ServingCategoricalEncoder,
    ServingScoreCalibrator,
)
from flight_ml.infrastructure.ml.treeshap import (
    DEFAULT_ADDITIVITY_TOLERANCE,
    DEFAULT_SERVING_NUM_THREADS,
    DEFAULT_TOP_K_DRIVERS,
)
from flight_ml.infrastructure.mlops.lineage import (
    DataManifestLineage,
    FeatureListLineage,
    FeatureMatrixManifestLineage,
    GitLineage,
    build_feature_list_lineage,
    load_data_manifest_lineage,
    resolve_git_lineage,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import (
    DEFAULT_REGISTERED_MODEL_NAME,
    Mlflow3SqliteTracker,
    resolve_default_model_name,
    resolve_default_tracking_uri,
)
from flight_ml.infrastructure.mlops.model_registry import (
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    CandidateRegistrationResult,
    PromotionCheckResult,
    PromotionDecisionResult,
    PromotionGateReport,
    build_model_version_lineage_tags,
    load_atomic_bundle_by_alias,
    promote_challenger_to_champion,
    register_atomic_champion_candidate,
)

DEFAULT_CHAMPION_EXPERIMENT_NAME: str = "m1-12-champion-registry"
DEFAULT_CHAMPION_REPORT_REL_PATH: Path = Path("docs/reports/champion_registration_m1_12.json")
DEFAULT_LAST_CHAMPION_RUN_FILENAME: str = "last_champion_registration.json"

CHAMPION_TRAINING_WINDOW_LABEL: str = "2023-01-01..2024-12-29 BRT (48h+arrival dual-purged)"
CHAMPION_CALIBRATION_WINDOW_LABEL: str = "2025-01-01..2025-12-29 BRT (2025/2026 boundary-purged)"

DEFAULT_PROMOTION_LATENCY_SAMPLES: int = 300
DEFAULT_PROMOTION_LATENCY_WARMUP: int = 50
DEFAULT_PROMOTION_PARITY_ATOL: float = 1e-12
DEFAULT_PROMOTION_SAMPLE_SEED: int = 20261230

LeakageSuiteRunner = Callable[[Path], tuple[bool, str, dict[str, Any]]]


def _utc_lit(ts: Any) -> pl.Expr:
    return pl.lit(ts, dtype=pl.Datetime("us", "UTC"))


def _write_json_atomic(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, path)


class BoosterRawScoreAdapter(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Pre-fitted scikit-learn adapter exposing a LightGBM booster's raw log-odds.

    Designed for wrapping inside ``sklearn.frozen.FrozenEstimator`` when
    calibrating the single ``2023-2024`` champion booster on the
    boundary-purged ``2025`` calibration split (zero ``cv="prefit"``).
    """

    def __init__(
        self,
        booster: lgb.Booster,
        *,
        num_threads: int = DEFAULT_SERVING_NUM_THREADS,
    ) -> None:
        if not isinstance(booster, lgb.Booster):
            raise TypeError(f"booster must be a lightgbm.Booster; got {type(booster).__name__}.")
        self.booster = booster
        self.num_threads = int(num_threads)
        self.classes_: npt.NDArray[np.int8] = np.array([0, 1], dtype=np.int8)

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def fit(self, X: Any, y: Any = None) -> BoosterRawScoreAdapter:  # noqa: N803
        """No-op fit preserving pre-fitted ``FrozenEstimator`` semantics."""
        del X, y
        self.classes_ = np.array([0, 1], dtype=np.int8)
        return self

    def decision_function(self, X: Any) -> npt.NDArray[np.float64]:  # noqa: N803
        """Return 1-D finite raw log-odds predictions from the wrapped booster."""
        x_arr = np.asarray(X, dtype=np.float64)
        scores = np.asarray(
            self.booster.predict(
                x_arr,
                raw_score=True,
                num_threads=self.num_threads,
                validate_features=False,
            ),
            dtype=np.float64,
        )
        if scores.ndim != 1 or not np.all(np.isfinite(scores)):
            raise ValueError(
                f"BoosterRawScoreAdapter expected finite 1-D raw scores; got shape {scores.shape}."
            )
        return scores

    def predict(self, X: Any) -> npt.NDArray[np.int8]:  # noqa: N803
        """Threshold raw log-odds at 0.0 to satisfy scikit-learn classifier interface."""
        return (self.decision_function(X) >= 0.0).astype(np.int8)


@dataclass(frozen=True)
class PromotionMetricFloors:
    """Metric floors enforced before promoting ``@challenger`` to ``@champion``."""

    min_roc_auc: float = float(MILESTONE_M1_STEP3_GATES["roc_auc_min"])
    min_pr_auc: float = float(MILESTONE_M1_STEP3_GATES["pr_auc_min"])
    max_brier: float = float(MILESTONE_M1_STEP3_GATES["brier_max"])
    min_bss_causal_prior: float = float(MILESTONE_M1_STEP3_GATES["bss_min"])
    max_ece_uniform_10: float = float(MILESTONE_M1_STEP3_GATES["ece_uniform_max"])
    min_precision_at_5pct_pooled: float = float(
        MILESTONE_M1_STEP3_GATES["precision_at_5pct_pooled_min"]
    )

    def to_dict(self) -> dict[str, float]:
        return {
            "max_brier": self.max_brier,
            "max_ece_uniform_10": self.max_ece_uniform_10,
            "min_bss_causal_prior": self.min_bss_causal_prior,
            "min_pr_auc": self.min_pr_auc,
            "min_precision_at_5pct_pooled": self.min_precision_at_5pct_pooled,
            "min_roc_auc": self.min_roc_auc,
        }


@dataclass(frozen=True)
class PromotionGateConfig:
    """Thresholds and runtime knobs for the four automated promotion gates."""

    metric_floors: PromotionMetricFloors = field(default_factory=PromotionMetricFloors)
    max_p95_latency_ms: float = TREESHAP_P95_SLO_MS
    additivity_atol: float = DEFAULT_ADDITIVITY_TOLERANCE
    parity_atol: float = DEFAULT_PROMOTION_PARITY_ATOL
    latency_sample_count: int = DEFAULT_PROMOTION_LATENCY_SAMPLES
    latency_warmup_count: int = DEFAULT_PROMOTION_LATENCY_WARMUP
    latency_num_threads: int = DEFAULT_SERVING_NUM_THREADS
    sample_seed: int = DEFAULT_PROMOTION_SAMPLE_SEED
    run_pytest_leakage_suite: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "additivity_atol": self.additivity_atol,
            "latency_num_threads": self.latency_num_threads,
            "latency_sample_count": self.latency_sample_count,
            "latency_warmup_count": self.latency_warmup_count,
            "max_p95_latency_ms": self.max_p95_latency_ms,
            "metric_floors": self.metric_floors.to_dict(),
            "parity_atol": self.parity_atol,
            "run_pytest_leakage_suite": self.run_pytest_leakage_suite,
            "sample_seed": self.sample_seed,
        }


def run_pytest_leakage_suite(repo_root: Path) -> tuple[bool, str, dict[str, Any]]:
    """Execute the repository's anti-leakage pytest suite (``pytest -m leakage``)."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-m", "leakage", "-q"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    elapsed = round(time.perf_counter() - t0, 3)
    tail_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()][-3:]
    summary_line = tail_lines[-1] if tail_lines else f"exit_code={proc.returncode}"
    passed = proc.returncode == 0
    return (
        passed,
        f"pytest -m leakage {'passed' if passed else 'FAILED'} ({summary_line})",
        {
            "command": "pytest -m leakage -q",
            "elapsed_seconds": elapsed,
            "exit_code": proc.returncode,
            "stdout_tail": tail_lines,
        },
    )


@dataclass(frozen=True)
class ChampionFitArtifact:
    """In-memory fitted ``2023-2024`` booster + ``2025`` ``FrozenEstimator`` calibrator bundle."""

    bundle: AtomicChampionBundle
    calibrator: ScoreCalibrator
    encoder: CategoricalVocabEncoder
    bounds_and_monotonicity: MonotonicityAndBoundsCheck
    train_rows: int
    train_purged_by_departure: int
    train_purged_by_arrival_tail: int
    train_prevalence: float
    calibration_rows: int
    calibration_purged_by_departure: int
    calibration_purged_by_arrival_tail: int
    calibration_prevalence: float
    raw_2025_purged_metrics: EvaluationMetricBundle
    calibrated_2025_purged_metrics: EvaluationMetricBundle
    sample_raw_rows: tuple[dict[str, Any], ...]
    sample_expected_probs: npt.NDArray[np.float64]
    feature_lineage: FeatureListLineage
    data_manifest_lineage: DataManifestLineage
    feature_matrix_lineage: FeatureMatrixManifestLineage | None
    git_lineage: GitLineage


def fit_atomic_champion_on_dataset(
    *,
    dataset: ProcessedDevelopmentDataset,
    model_config: Step3ModelConfig,
    calibration_config: CalibrationConfig,
    data_manifest_lineage: DataManifestLineage,
    git_lineage: GitLineage,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    sample_count: int = DEFAULT_PROMOTION_LATENCY_SAMPLES,
    sample_seed: int = DEFAULT_PROMOTION_SAMPLE_SEED,
) -> ChampionFitArtifact:
    """Fit the single ``2023-2024`` booster and ``2025`` ``FrozenEstimator`` calibrator.

    Enforces ``docs/EVALUATION.md`` Section 4 fail-closed:
    - ``0`` holdout rows accessed,
    - ``0`` booster training arrivals in ``2025+``,
    - ``0`` calibrator fitting arrivals in ``2026+`` (via
      :func:`build_2025_2026_boundary_purge_spec`).
    """
    if dataset.holdout_rows_accessed != 0:
        raise SplitLeakageError(
            "Champion training dataset unexpectedly reported holdout_rows_accessed != 0."
        )

    ro_config = RollingOriginConfig(
        target_column=model_config.target_column,
        step=FeatureStep.STEP_3_WEATHER_METAR,
        feature_columns=model_config.selected_feature_columns,
        seed=model_config.seed,
        num_threads=model_config.num_threads,
        num_boost_round=model_config.num_boost_round,
        lgbm_params=dict(model_config.lgbm_params),
        registry=registry,
    )
    feat_cols = ro_config.resolved_feature_columns
    cat_cols = ro_config.resolved_categorical_columns
    feature_lineage = build_feature_list_lineage(
        feat_cols,
        step=FeatureStep.STEP_3_WEATHER_METAR,
        registry=registry,
    )

    aligned_df = dataset.aligned_df

    # 1. Dual-purged 2023-2024 booster training window (48h departure + arrival cutoff).
    train_purge_spec = build_initial_train_purge_spec()
    train_mat = materialize_purged_training_window(
        aligned_df,
        purge_spec=train_purge_spec,
        window_start_utc=TRAIN_START_UTC,
        label="m1_12_champion_booster_2023_2024",
    )
    train_df = train_mat.train_df
    if train_df.height == 0:
        raise SplitLeakageError("Dual-purged 2023-2024 champion training split is empty.")

    train_arrivals_2025_plus = train_df.filter(
        pl.col("arr_act_utc") >= _utc_lit(VALIDATION_START_UTC)
    ).height
    if train_arrivals_2025_plus != 0:
        raise SplitLeakageError(
            f"Champion booster training split contains {train_arrivals_2025_plus} row(s) "
            "arriving in 2025 or later."
        )
    train_post_cutoff_deps = train_df.filter(
        pl.col("dep_sched_utc") >= _utc_lit(INITIAL_TRAIN_END_UTC)
    ).height
    if train_post_cutoff_deps != 0:
        raise SplitLeakageError(
            f"Champion booster training split contains {train_post_cutoff_deps} row(s) "
            "departing on or after 2024-12-30 BRT."
        )

    # 2. Boundary-purged 2025 calibration split via build_2025_2026_boundary_purge_spec().
    cal_purge_spec = build_2025_2026_boundary_purge_spec()
    cal_mat = materialize_purged_training_window(
        aligned_df,
        purge_spec=cal_purge_spec,
        window_start_utc=VALIDATION_START_UTC,
        label="m1_12_champion_calibrator_2025",
    )
    cal_df = cal_mat.train_df
    if cal_df.height == 0:
        raise SplitLeakageError("Boundary-purged 2025 calibration split is empty.")

    cal_arrivals_2026_plus = cal_df.filter(
        pl.col("arr_act_utc") >= _utc_lit(HOLDOUT_START_UTC)
    ).height
    if cal_arrivals_2026_plus != 0:
        raise SplitLeakageError(
            f"Champion calibration split contains {cal_arrivals_2026_plus} row(s) "
            "arriving in 2026 or later."
        )
    cal_pre_2025_rows = cal_df.filter(
        pl.col("dep_sched_utc") < _utc_lit(VALIDATION_START_UTC)
    ).height
    if cal_pre_2025_rows != 0:
        raise SplitLeakageError(
            f"Champion calibration split contains {cal_pre_2025_rows} pre-2025 row(s)."
        )

    # 3. Fit encoder & LightGBM booster strictly on dual-purged 2023-2024.
    encoder = CategoricalVocabEncoder.fit(
        train_df,
        feature_columns=feat_cols,
        categorical_columns=cat_cols,
    )
    x_train = encoder.transform(train_df)
    y_train = train_df["_target"].to_numpy().astype(np.int32)
    train_prevalence = float(np.mean(y_train))

    train_params = ro_config.build_lgbm_train_params(train_rows=train_df.height)
    train_dataset = lgb.Dataset(
        x_train,
        label=y_train,
        feature_name=list(feat_cols),
        categorical_feature=list(cat_cols),
        free_raw_data=True,
    )
    booster = lgb.train(
        train_params,
        train_dataset,
        num_boost_round=model_config.num_boost_round,
    )

    # 4. Fit FrozenEstimator calibrator strictly on single 2023-2024 booster's OOS 2025 predictions.
    x_cal = encoder.transform(cal_df)
    y_cal = cal_df["_target"].to_numpy().astype(np.int8)
    cal_prevalence = float(np.mean(y_cal))

    booster_adapter = BoosterRawScoreAdapter(
        booster,
        num_threads=model_config.num_threads,
    )
    cal_raw_scores = booster_adapter.decision_function(x_cal)
    calibrator = ScoreCalibrator.fit_from_frozen_estimator(
        booster_adapter,
        x_cal,
        y_cal,
        method=calibration_config.selected_method,
        verify_sklearn_parity=True,
    )
    bounds_check = calibrator.check_bounds_and_monotonicity(cal_raw_scores)

    cal_raw_probs = ScoreCalibrator.identity().predict_proba(cal_raw_scores)
    cal_probs = calibrator.predict_proba(cal_raw_scores)

    cal_brt_dates = cal_df["_dep_date_brt_str"].to_list()
    cal_keys = cal_df[FLIGHT_KEY_COLUMN].to_list()

    raw_2025_purged_metrics = evaluate_binary_predictions(
        y_cal,
        cal_raw_probs,
        causal_reference_prevalence=train_prevalence,
        brt_dates=cal_brt_dates,
        tie_breaker_keys=cal_keys,
    )
    calibrated_2025_purged_metrics = evaluate_binary_predictions(
        y_cal,
        cal_probs,
        causal_reference_prevalence=train_prevalence,
        brt_dates=cal_brt_dates,
        tie_breaker_keys=cal_keys,
    )

    # 5. Assemble pickle-free AtomicChampionBundle.
    num_leaves = int(model_config.lgbm_params.get("num_leaves", 31))
    metadata = AtomicChampionMetadata(
        schema_version=ATOMIC_BUNDLE_SCHEMA_VERSION,
        model_config_id=model_config.config_id,
        target_column=model_config.target_column.value,
        feature_step=FeatureStep.STEP_3_WEATHER_METAR.value,
        feature_registry_version=feature_lineage.registry_version,
        feature_registry_schema_hash=feature_lineage.registry_schema_hash,
        feature_list_sha256=feature_lineage.feature_list_sha256,
        feature_columns=feat_cols,
        categorical_columns=cat_cols,
        calibrator_method=calibrator.method.value,
        num_trees=int(booster.num_trees()),
        num_leaves=num_leaves,
        training_window=CHAMPION_TRAINING_WINDOW_LABEL,
        training_window_start_utc=TRAIN_START_UTC.isoformat(),
        training_window_end_utc=train_purge_spec.departure_cutoff_utc.isoformat(),
        training_arrival_cutoff_utc=train_purge_spec.arrival_completion_cutoff_utc.isoformat(),
        training_rows=train_df.height,
        train_arrivals_in_2025_or_later=train_arrivals_2025_plus,
        calibration_window=CHAMPION_CALIBRATION_WINDOW_LABEL,
        calibration_window_start_utc=VALIDATION_START_UTC.isoformat(),
        calibration_window_end_utc=cal_purge_spec.departure_cutoff_utc.isoformat(),
        calibration_arrival_cutoff_utc=cal_purge_spec.arrival_completion_cutoff_utc.isoformat(),
        calibration_rows=cal_df.height,
        calibration_arrivals_in_2026_or_later=cal_arrivals_2026_plus,
        holdout_rows_accessed=0,
        data_manifest_sha256=data_manifest_lineage.manifest_sha256,
        feature_matrix_manifest_sha256=(
            dataset.feature_matrix_lineage.manifest_sha256
            if dataset.feature_matrix_lineage is not None
            else None
        ),
        git_commit=git_lineage.commit,
        git_dirty=git_lineage.dirty,
    )

    bundle = AtomicChampionBundle(
        booster=booster,
        encoder=ServingCategoricalEncoder.from_dict(encoder.to_dict()),
        calibrator=ServingScoreCalibrator.from_dict(calibrator.to_dict()),
        metadata=metadata,
        feature_list_artifact=feature_lineage.to_artifact_dict(),
        data_manifest_artifact=data_manifest_lineage.to_artifact_dict(),
        registry=registry,
        num_threads=DEFAULT_SERVING_NUM_THREADS,
        top_k=DEFAULT_TOP_K_DRIVERS,
    )

    # 6. Deterministic 2025 sample rows for latency & reloaded-artifact parity checks.
    effective_samples = max(1, min(int(sample_count), cal_df.height))
    rng = np.random.default_rng(sample_seed)
    sample_indices = rng.choice(cal_df.height, size=effective_samples, replace=False).tolist()
    sampled_rows = tuple(cal_df.select(list(feat_cols))[sample_indices].to_dicts())
    sample_expected = cal_probs[sample_indices]

    return ChampionFitArtifact(
        bundle=bundle,
        calibrator=calibrator,
        encoder=encoder,
        bounds_and_monotonicity=bounds_check,
        train_rows=train_df.height,
        train_purged_by_departure=train_mat.purged_by_departure_count,
        train_purged_by_arrival_tail=train_mat.purged_by_arrival_tail_count,
        train_prevalence=train_prevalence,
        calibration_rows=cal_df.height,
        calibration_purged_by_departure=cal_mat.purged_by_departure_count,
        calibration_purged_by_arrival_tail=cal_mat.purged_by_arrival_tail_count,
        calibration_prevalence=cal_prevalence,
        raw_2025_purged_metrics=raw_2025_purged_metrics,
        calibrated_2025_purged_metrics=calibrated_2025_purged_metrics,
        sample_raw_rows=sampled_rows,
        sample_expected_probs=sample_expected,
        feature_lineage=feature_lineage,
        data_manifest_lineage=data_manifest_lineage,
        feature_matrix_lineage=dataset.feature_matrix_lineage,
        git_lineage=git_lineage,
    )


def evaluate_promotion_gates(
    *,
    tracker: Mlflow3SqliteTracker,
    model_name: str,
    challenger_alias: str,
    candidate_version: str,
    fit_artifact: ChampionFitArtifact,
    repo_root: Path,
    gate_config: PromotionGateConfig = PromotionGateConfig(),
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    leakage_suite_runner: LeakageSuiteRunner | None = None,
) -> tuple[PromotionGateReport, LatencySummary | None]:
    """Run all 4 automated promotion checks against the registered ``@challenger``."""
    checks: list[PromotionCheckResult] = []
    meta = fit_artifact.bundle.metadata

    # ------------------------------------------------------------------
    # Gate 1: Leakage suite (runtime invariants + pytest -m leakage)
    # ------------------------------------------------------------------
    runtime_leakage_issues: list[str] = []
    if meta.holdout_rows_accessed != 0:
        runtime_leakage_issues.append(f"holdout_rows_accessed={meta.holdout_rows_accessed} != 0")
    if meta.train_arrivals_in_2025_or_later != 0:
        runtime_leakage_issues.append(
            f"train_arrivals_in_2025_or_later={meta.train_arrivals_in_2025_or_later} != 0"
        )
    if meta.calibration_arrivals_in_2026_or_later != 0:
        runtime_leakage_issues.append(
            "calibration_arrivals_in_2026_or_later="
            f"{meta.calibration_arrivals_in_2026_or_later} != 0"
        )

    pytest_passed = True
    pytest_summary = "skipped (run_pytest_leakage_suite=False)"
    pytest_details: dict[str, Any] = {"executed": False}
    if gate_config.run_pytest_leakage_suite:
        runner = (
            leakage_suite_runner if leakage_suite_runner is not None else run_pytest_leakage_suite
        )
        pytest_passed, pytest_summary, pytest_details = runner(repo_root)
        pytest_details["executed"] = True

    leakage_passed = (not runtime_leakage_issues) and pytest_passed
    checks.append(
        PromotionCheckResult(
            name="leakage_suite",
            passed=leakage_passed,
            summary=(
                f"Runtime causal invariants OK; {pytest_summary}"
                if leakage_passed
                else (
                    f"Leakage gate FAILED: runtime_issues={runtime_leakage_issues}; "
                    f"{pytest_summary}"
                )
            ),
            details={
                "calibration_arrivals_in_2026_or_later": (
                    meta.calibration_arrivals_in_2026_or_later
                ),
                "holdout_rows_accessed": meta.holdout_rows_accessed,
                "pytest_leakage_suite": pytest_details,
                "runtime_issues": runtime_leakage_issues,
                "train_arrivals_in_2025_or_later": meta.train_arrivals_in_2025_or_later,
            },
        )
    )

    # ------------------------------------------------------------------
    # Gate 2: Metric floors + calibration bounds/monotonicity
    # ------------------------------------------------------------------
    floors = gate_config.metric_floors
    cal_m = fit_artifact.calibrated_2025_purged_metrics
    floor_results: dict[str, dict[str, Any]] = {
        "roc_auc": {
            "measured": cal_m.roc_auc,
            "passed": cal_m.roc_auc >= floors.min_roc_auc,
            "threshold": f">= {floors.min_roc_auc}",
        },
        "pr_auc": {
            "measured": cal_m.pr_auc,
            "passed": cal_m.pr_auc >= floors.min_pr_auc,
            "threshold": f">= {floors.min_pr_auc}",
        },
        "brier": {
            "measured": cal_m.brier,
            "passed": cal_m.brier <= floors.max_brier,
            "threshold": f"<= {floors.max_brier}",
        },
        "bss_causal_prior": {
            "measured": cal_m.bss_causal_prior,
            "passed": cal_m.bss_causal_prior >= floors.min_bss_causal_prior,
            "threshold": f">= {floors.min_bss_causal_prior}",
        },
        "ece_uniform_10": {
            "measured": cal_m.ece_uniform_10,
            "passed": cal_m.ece_uniform_10 <= floors.max_ece_uniform_10,
            "threshold": f"<= {floors.max_ece_uniform_10}",
        },
        "precision_at_5pct_pooled": {
            "measured": cal_m.precision_at_5pct_pooled,
            "passed": cal_m.precision_at_5pct_pooled >= floors.min_precision_at_5pct_pooled,
            "threshold": f">= {floors.min_precision_at_5pct_pooled}",
        },
        "calibrator_bounds_and_monotonicity": {
            "measured": fit_artifact.bounds_and_monotonicity.passed,
            "passed": fit_artifact.bounds_and_monotonicity.passed,
            "threshold": "True ([0, 1] and monotonic non-decreasing)",
        },
    }
    failed_metrics = [k for k, v in floor_results.items() if not v["passed"]]
    metric_passed = len(failed_metrics) == 0
    checks.append(
        PromotionCheckResult(
            name="metric_floors",
            passed=metric_passed,
            summary=(
                "All 6 M1 metric floors + calibrator monotonicity passed "
                f"(ROC={cal_m.roc_auc:.4f}, PR={cal_m.pr_auc:.4f}, "
                f"Brier={cal_m.brier:.5f}, BSS={cal_m.bss_causal_prior:+.4f}, "
                f"ECE_U10={cal_m.ece_uniform_10:.5f}, "
                f"P@5%={cal_m.precision_at_5pct_pooled * 100.0:.2f}%)"
                if metric_passed
                else f"Metric floors FAILED on: {', '.join(failed_metrics)}"
            ),
            details={
                "checks": floor_results,
                "failed_metrics": failed_metrics,
                "raw_oos_2025_purged_reference": {
                    "brier": fit_artifact.raw_2025_purged_metrics.brier,
                    "bss_causal_prior": fit_artifact.raw_2025_purged_metrics.bss_causal_prior,
                    "ece_quantile_10": fit_artifact.raw_2025_purged_metrics.ece_quantile_10,
                    "ece_uniform_10": fit_artifact.raw_2025_purged_metrics.ece_uniform_10,
                    "pr_auc": fit_artifact.raw_2025_purged_metrics.pr_auc,
                    "precision_at_5pct_pooled": (
                        fit_artifact.raw_2025_purged_metrics.precision_at_5pct_pooled
                    ),
                    "roc_auc": fit_artifact.raw_2025_purged_metrics.roc_auc,
                },
            },
        )
    )

    # ------------------------------------------------------------------
    # Reload actual registered @challenger artifact for Gates 3 & 4
    # ------------------------------------------------------------------
    reloaded = load_atomic_bundle_by_alias(tracker, model_name, alias=challenger_alias)
    reloaded_bundle = reloaded.bundle

    # ------------------------------------------------------------------
    # Gate 3: 1-thread CPU latency + TreeSHAP additivity on reloaded @challenger
    # ------------------------------------------------------------------
    sample_rows = fit_artifact.sample_raw_rows
    n_samples = len(sample_rows)
    warmup = min(gate_config.latency_warmup_count, n_samples)

    for idx in range(warmup):
        _ = reloaded_bundle.predict_single_flight(
            sample_rows[idx],
            include_drivers=True,
            num_threads=gate_config.latency_num_threads,
        )

    latencies_ms = np.empty(n_samples, dtype=np.float64)
    for idx in range(n_samples):
        t0 = time.perf_counter_ns()
        _ = reloaded_bundle.predict_single_flight(
            sample_rows[idx],
            include_drivers=True,
            num_threads=gate_config.latency_num_threads,
        )
        latencies_ms[idx] = (time.perf_counter_ns() - t0) / 1_000_000.0

    latency_summary = summarize_latencies_ms(
        latencies_ms,
        mode="reloaded_challenger_serving_with_treeshap",
        warmup_count=warmup,
        num_threads=gate_config.latency_num_threads,
        slo_target_p95_ms=gate_config.max_p95_latency_ms,
    )

    x_sample_encoded = reloaded_bundle.encoder.transform_rows(sample_rows)
    additivity_report = reloaded_bundle.explainer.verify_additivity(
        x_sample_encoded,
        atol=gate_config.additivity_atol,
        num_threads=gate_config.latency_num_threads,
    )

    latency_passed = latency_summary.passes_slo and additivity_report.passed
    checks.append(
        PromotionCheckResult(
            name="latency",
            passed=latency_passed,
            summary=(
                f"Reloaded @{challenger_alias} v{candidate_version} 1-thread TreeSHAP "
                f"P95={latency_summary.p95_ms:.3f} ms (< {gate_config.max_p95_latency_ms:.1f} ms), "
                f"additivity max_err={additivity_report.max_abs_error:.2e}"
            ),
            details={
                "additivity": additivity_report.to_dict(),
                "latency_ms": latency_summary.to_dict(),
            },
        )
    )

    # ------------------------------------------------------------------
    # Gate 4: Schema, registry, lineage-tag, and round-trip parity compatibility
    # ------------------------------------------------------------------
    schema_issues = reloaded_bundle.validate_schema_compatibility(registry=registry)

    if reloaded.version_info.version != str(candidate_version):
        schema_issues.append(
            f"@{challenger_alias} resolved to version {reloaded.version_info.version}, "
            f"expected {candidate_version}."
        )
    if reloaded.version_info.current_stage != "None":
        schema_issues.append(
            f"Deprecated MLflow stage unexpectedly set: {reloaded.version_info.current_stage!r}."
        )

    required_version_tags = (
        "lineage.data_manifest_sha256",
        "lineage.data_manifest_vra_sha256",
        "lineage.data_manifest_metar_sha256",
        "lineage.data_manifest_ourairports_sha256",
        "lineage.feature_registry_version",
        "lineage.feature_registry_schema_hash",
        "lineage.git_commit",
        "lineage.training_window",
        "lineage.calibration_window",
        "lineage.calibrator_method",
    )
    missing_tags = [
        tag for tag in required_version_tags if not reloaded.version_info.tags.get(tag, "").strip()
    ]
    if missing_tags:
        schema_issues.append(f"Missing required model version lineage tags: {missing_tags}")

    # Verify standard mlflow.pyfunc.load_model("models:/<name>@challenger").predict() parity.
    with tracker.scoped_mlflow_uris() as mlflow_mod:
        pyfunc_loaded = mlflow_mod.pyfunc.load_model(f"models:/{model_name}@{challenger_alias}")
        pyfunc_probs = np.asarray(pyfunc_loaded.predict(list(sample_rows)), dtype=np.float64)

    parity_max_diff = float(np.max(np.abs(pyfunc_probs - fit_artifact.sample_expected_probs)))
    if (
        not np.all(np.isfinite(pyfunc_probs))
        or np.any(pyfunc_probs < 0.0)
        or np.any(pyfunc_probs > 1.0)
    ):
        schema_issues.append("Reloaded pyfunc predict() emitted out-of-bounds probabilities.")
    if parity_max_diff > gate_config.parity_atol:
        schema_issues.append(
            f"Reloaded pyfunc predict() diverged from pre-registration predictions by "
            f"{parity_max_diff:.3e} (> {gate_config.parity_atol:.1e})."
        )

    # Verify single-flight TreeSHAP driver contract on first sample row.
    first_pred = reloaded_bundle.predict_single_flight(
        sample_rows[0],
        include_drivers=True,
        num_threads=gate_config.latency_num_threads,
    )
    if len(first_pred.top_drivers) != DEFAULT_TOP_K_DRIVERS:
        schema_issues.append(
            f"Expected {DEFAULT_TOP_K_DRIVERS} top TreeSHAP drivers; "
            f"got {len(first_pred.top_drivers)}."
        )
    if abs(first_pred.calibrated_probability - float(pyfunc_probs[0])) > gate_config.parity_atol:
        schema_issues.append(
            "Single-flight predict_single_flight() probability diverged from pyfunc.predict()."
        )

    schema_passed = len(schema_issues) == 0
    checks.append(
        PromotionCheckResult(
            name="schema_compatibility",
            passed=schema_passed,
            summary=(
                f"Registry {registry.version} ({registry.schema_hash[:12]}...), "
                f"{len(reloaded_bundle.metadata.feature_columns)} features, "
                f"pyfunc round-trip parity={parity_max_diff:.2e}, stages=None"
                if schema_passed
                else f"Schema compatibility FAILED: {'; '.join(schema_issues)}"
            ),
            details={
                "feature_count": len(reloaded_bundle.metadata.feature_columns),
                "feature_registry_schema_hash": (
                    reloaded_bundle.metadata.feature_registry_schema_hash
                ),
                "feature_registry_version": reloaded_bundle.metadata.feature_registry_version,
                "issues": schema_issues,
                "missing_lineage_tags": missing_tags,
                "pyfunc_parity_max_abs_diff": parity_max_diff,
                "resolved_stage": reloaded.version_info.current_stage,
                "resolved_version": reloaded.version_info.version,
                "top_k_drivers_verified": len(first_pred.top_drivers),
            },
        )
    )

    return PromotionGateReport(checks=tuple(checks)), latency_summary


@dataclass(frozen=True)
class ChampionRegistrationWorkflowReport:
    """Complete governance and runtime report for an ``M1-12`` champion registration run."""

    schema_version: int
    recorded_at_utc: str
    model_name: str
    registered_version: str
    challenger_alias: str
    champion_alias: str
    promoted: bool
    previous_champion_version: str | None
    active_champion_version: str | None
    metadata: AtomicChampionMetadata
    calibrator_parameters: dict[str, Any]
    bounds_and_monotonicity: MonotonicityAndBoundsCheck
    train_prevalence: float
    train_purged_by_departure: int
    train_purged_by_arrival_tail: int
    calibration_prevalence: float
    calibration_purged_by_departure: int
    calibration_purged_by_arrival_tail: int
    raw_2025_purged_metrics: EvaluationMetricBundle
    calibrated_2025_purged_metrics: EvaluationMetricBundle
    gate_report: PromotionGateReport
    reloaded_latency_ms: LatencySummary | None
    registration: CandidateRegistrationResult
    promotion: PromotionDecisionResult
    version_lineage_tags: dict[str, str]

    def to_governance_dict(self) -> dict[str, Any]:
        """Serialize aggregated governance report (zero row-level data; safe to commit)."""
        return {
            "active_champion_version": self.active_champion_version,
            "bounds_and_monotonicity": self.bounds_and_monotonicity.to_dict(),
            "calibrated_2025_purged_fit_window_metrics": (
                self.calibrated_2025_purged_metrics.to_dict(include_calibration_curves=False)
            ),
            "calibration_split": {
                "arrival_cutoff_utc": self.metadata.calibration_arrival_cutoff_utc,
                "arrivals_in_2026_or_later": self.metadata.calibration_arrivals_in_2026_or_later,
                "prevalence": self.calibration_prevalence,
                "purged_by_arrival_tail": self.calibration_purged_by_arrival_tail,
                "purged_by_departure": self.calibration_purged_by_departure,
                "rows": self.metadata.calibration_rows,
                "window": self.metadata.calibration_window,
                "window_end_utc": self.metadata.calibration_window_end_utc,
                "window_start_utc": self.metadata.calibration_window_start_utc,
            },
            "calibrator_parameters": self.calibrator_parameters,
            "challenger_alias": self.challenger_alias,
            "champion_alias": self.champion_alias,
            "feature_registry": {
                "categorical_feature_count": len(self.metadata.categorical_columns),
                "feature_count": len(self.metadata.feature_columns),
                "feature_list_sha256": self.metadata.feature_list_sha256,
                "schema_hash": self.metadata.feature_registry_schema_hash,
                "version": self.metadata.feature_registry_version,
            },
            "holdout_rows_accessed": self.metadata.holdout_rows_accessed,
            "lineage": {
                "data_manifest_metar_sha256": self.version_lineage_tags.get(
                    "lineage.data_manifest_metar_sha256"
                ),
                "data_manifest_ourairports_sha256": self.version_lineage_tags.get(
                    "lineage.data_manifest_ourairports_sha256"
                ),
                "data_manifest_sha256": self.metadata.data_manifest_sha256,
                "data_manifest_vra_sha256": self.version_lineage_tags.get(
                    "lineage.data_manifest_vra_sha256"
                ),
                "feature_matrix_manifest_sha256": self.metadata.feature_matrix_manifest_sha256,
                "git_commit": self.metadata.git_commit,
                "git_dirty": self.metadata.git_dirty,
                "holiday_calendar_version": self.version_lineage_tags.get(
                    "lineage.holiday_calendar_version"
                ),
            },
            "model_config_id": self.metadata.model_config_id,
            "model_name": self.model_name,
            "previous_champion_version": self.previous_champion_version,
            "promoted": self.promoted,
            "promotion_gates": self.gate_report.to_dict(),
            "raw_oos_2025_purged_metrics": self.raw_2025_purged_metrics.to_dict(
                include_calibration_curves=False
            ),
            "registered_version": self.registered_version,
            "registry_policy": "aliases_only_no_stages",
            "reloaded_latency_ms": (
                self.reloaded_latency_ms.to_dict() if self.reloaded_latency_ms is not None else None
            ),
            "schema_version": self.schema_version,
            "target_column": self.metadata.target_column,
            "training_split": {
                "arrival_cutoff_utc": self.metadata.training_arrival_cutoff_utc,
                "arrivals_in_2025_or_later": self.metadata.train_arrivals_in_2025_or_later,
                "prevalence": self.train_prevalence,
                "purged_by_arrival_tail": self.train_purged_by_arrival_tail,
                "purged_by_departure": self.train_purged_by_departure,
                "rows": self.metadata.training_rows,
                "window": self.metadata.training_window,
                "window_end_utc": self.metadata.training_window_end_utc,
                "window_start_utc": self.metadata.training_window_start_utc,
            },
        }

    def to_runtime_dict(self) -> dict[str, Any]:
        """Serialize volatile MLflow runtime identifiers for ``data/processed/``."""
        return {
            "active_champion_version": self.active_champion_version,
            "experiment_id": self.registration.experiment_id,
            "experiment_name": self.registration.experiment_name,
            "model_name": self.model_name,
            "previous_champion_version": self.previous_champion_version,
            "promoted": self.promoted,
            "recorded_at_utc": self.recorded_at_utc,
            "registered_version": self.registered_version,
            "run_id": self.registration.run_id,
            "tracking_uri": self.registration.tracking_uri,
            "version_info": self.promotion.version_info.to_dict(),
        }

    def format_text(self) -> str:
        """Render a concise summary of champion fitting, lineage, and promotion gates."""
        raw_m = self.raw_2025_purged_metrics
        cal_m = self.calibrated_2025_purged_metrics
        lines = [
            "=== MLflow 3 Atomic Champion Registration & Promotion (M1-12) ===",
            (
                f"Registered Model: {self.model_name} | Version: v{self.registered_version} | "
                f"@{self.challenger_alias}=v{self.registered_version} | "
                f"@{self.champion_alias}="
                f"{f'v{self.active_champion_version}' if self.active_champion_version else 'NONE'} "
                f"| Promoted: {self.promoted}"
            ),
            (
                f"Booster Window:    {self.metadata.training_window} "
                f"(rows={self.metadata.training_rows:,}, "
                f"arrivals_2025+={self.metadata.train_arrivals_in_2025_or_later})"
            ),
            (
                f"Calibrator Window: {self.metadata.calibration_window} "
                f"(rows={self.metadata.calibration_rows:,}, "
                f"arrivals_2026+={self.metadata.calibration_arrivals_in_2026_or_later}, "
                f"method={self.metadata.calibrator_method})"
            ),
            (
                f"Feature Registry:  {self.metadata.feature_registry_version} "
                f"({self.metadata.feature_registry_schema_hash[:16]}..., "
                f"{len(self.metadata.feature_columns)} features)"
            ),
            (
                f"Lineage:           manifest={self.metadata.data_manifest_sha256[:16]}... | "
                f"git={self.metadata.git_commit[:12]} (dirty={self.metadata.git_dirty}) | "
                f"holdout_rows_accessed={self.metadata.holdout_rows_accessed}"
            ),
            "",
            "--- 2025 Boundary-Purged Metrics (Single 2023-2024 Booster) ---",
            (
                f"  Raw OOS:    ROC={raw_m.roc_auc:.4f} | PR={raw_m.pr_auc:.4f} | "
                f"Brier={raw_m.brier:.5f} | BSS(prior)={raw_m.bss_causal_prior:+.4f} | "
                f"ECE(Q10/U10)={raw_m.ece_quantile_10:.5f}/{raw_m.ece_uniform_10:.5f} | "
                f"P@5%={raw_m.precision_at_5pct_pooled * 100.0:.2f}%"
            ),
            (
                f"  Calibrated: ROC={cal_m.roc_auc:.4f} | PR={cal_m.pr_auc:.4f} | "
                f"Brier={cal_m.brier:.5f} | BSS(prior)={cal_m.bss_causal_prior:+.4f} | "
                f"ECE(Q10/U10)={cal_m.ece_quantile_10:.5f}/{cal_m.ece_uniform_10:.5f} | "
                f"P@5%={cal_m.precision_at_5pct_pooled * 100.0:.2f}%"
            ),
            "",
            "--- Automated Promotion Gate Results ---",
        ]
        for chk in self.gate_report.checks:
            status = "PASS" if chk.passed else "FAIL"
            lines.append(f"  [{status}] {chk.name:<22} {chk.summary}")
        lines.extend(
            [
                "",
                f"MLflow Run ID:    {self.registration.run_id}",
                f"Tracking URI:     {self.registration.tracking_uri}",
            ]
        )
        return "\n".join(lines)


def register_and_promote_champion_on_dataset(
    *,
    dataset: ProcessedDevelopmentDataset,
    model_config: Step3ModelConfig,
    calibration_config: CalibrationConfig,
    data_manifest_lineage: DataManifestLineage,
    git_lineage: GitLineage,
    tracker: Mlflow3SqliteTracker,
    repo_root: Path,
    model_name: str = DEFAULT_REGISTERED_MODEL_NAME,
    experiment_name: str = DEFAULT_CHAMPION_EXPERIMENT_NAME,
    gate_config: PromotionGateConfig = PromotionGateConfig(),
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    leakage_suite_runner: LeakageSuiteRunner | None = None,
    challenger_alias: str = CHALLENGER_ALIAS,
    champion_alias: str = CHAMPION_ALIAS,
    extra_tags: Mapping[str, str] | None = None,
) -> ChampionRegistrationWorkflowReport:
    """Fit, register as ``@challenger``, gate-check, and conditionally promote ``@champion``."""
    fit_artifact = fit_atomic_champion_on_dataset(
        dataset=dataset,
        model_config=model_config,
        calibration_config=calibration_config,
        data_manifest_lineage=data_manifest_lineage,
        git_lineage=git_lineage,
        registry=registry,
        sample_count=gate_config.latency_sample_count,
        sample_seed=gate_config.sample_seed,
    )

    version_tags = build_model_version_lineage_tags(
        metadata=fit_artifact.bundle.metadata,
        data_manifest_lineage=fit_artifact.data_manifest_lineage,
        feature_lineage=fit_artifact.feature_lineage,
        feature_matrix_lineage=fit_artifact.feature_matrix_lineage,
        git_lineage=fit_artifact.git_lineage,
        extra_tags=extra_tags,
    )

    run_params: dict[str, Any] = {
        **fit_artifact.feature_lineage.to_params(),
        "calibration_rows": fit_artifact.calibration_rows,
        "calibrator_method": fit_artifact.calibrator.method.value,
        "holdout_rows_accessed": 0,
        "model_config_id": model_config.config_id,
        "num_boost_round": model_config.num_boost_round,
        "num_threads": model_config.num_threads,
        "seed": model_config.seed,
        "target_column": model_config.target_column.value,
        "training_rows": fit_artifact.train_rows,
        **{f"lgbm.{k}": v for k, v in sorted(model_config.lgbm_params.items())},
    }
    raw_m = fit_artifact.raw_2025_purged_metrics
    cal_m = fit_artifact.calibrated_2025_purged_metrics
    run_metrics: dict[str, float] = {
        **raw_m.to_flat_metrics(prefix="raw_oos_2025_purged"),
        **cal_m.to_flat_metrics(prefix="calibrated_2025_purged"),
        "calibration/train_prevalence": fit_artifact.train_prevalence,
        "calibration/cal_prevalence": fit_artifact.calibration_prevalence,
        "calibration/sklearn_parity_max_abs_diff": (
            fit_artifact.calibrator.sklearn_parity_max_abs_diff
        ),
        "causality/holdout_rows_accessed": 0.0,
        "causality/train_arrivals_2025_plus": 0.0,
        "causality/cal_arrivals_2026_plus": 0.0,
    }
    if fit_artifact.calibrator.platt_a is not None:
        run_metrics["calibration/platt_a"] = float(fit_artifact.calibrator.platt_a)
    if fit_artifact.calibrator.platt_b is not None:
        run_metrics["calibration/platt_b"] = float(fit_artifact.calibrator.platt_b)

    run_name = f"champion-{model_config.config_id}-{fit_artifact.calibrator.method.value}"
    registration = register_atomic_champion_candidate(
        tracker=tracker,
        model_name=model_name,
        experiment_name=experiment_name,
        run_name=run_name,
        bundle=fit_artifact.bundle,
        version_tags=version_tags,
        run_params=run_params,
        run_metrics=run_metrics,
        run_tags=version_tags,
        extra_json_artifacts={
            "calibration/calibrator_parameters.json": fit_artifact.calibrator.to_dict(),
            "calibration/bounds_and_monotonicity.json": (
                fit_artifact.bounds_and_monotonicity.to_dict()
            ),
            "calibration/raw_oos_2025_curve_quantile.json": (
                raw_m.calibration_curve_quantile.to_dict()
            ),
            "calibration/calibrated_2025_curve_quantile.json": (
                cal_m.calibration_curve_quantile.to_dict()
            ),
        },
        challenger_alias=challenger_alias,
    )

    gate_report, latency_summary = evaluate_promotion_gates(
        tracker=tracker,
        model_name=model_name,
        challenger_alias=challenger_alias,
        candidate_version=registration.version_info.version,
        fit_artifact=fit_artifact,
        repo_root=repo_root,
        gate_config=gate_config,
        registry=registry,
        leakage_suite_runner=leakage_suite_runner,
    )

    # Persist gate evidence as an artifact on the candidate's MLflow run.
    tracker.log_json_artifact(
        registration.run_id,
        gate_report.to_dict(),
        "promotion/gate_report.json",
    )

    promotion = promote_challenger_to_champion(
        tracker=tracker,
        model_name=model_name,
        candidate_version=registration.version_info.version,
        gate_report=gate_report,
        champion_alias=champion_alias,
    )

    return ChampionRegistrationWorkflowReport(
        schema_version=1,
        recorded_at_utc=datetime.now(UTC).isoformat(),
        model_name=model_name,
        registered_version=registration.version_info.version,
        challenger_alias=challenger_alias,
        champion_alias=champion_alias,
        promoted=promotion.promoted,
        previous_champion_version=promotion.previous_champion_version,
        active_champion_version=promotion.active_champion_version,
        metadata=fit_artifact.bundle.metadata,
        calibrator_parameters=fit_artifact.calibrator.parameter_summary(),
        bounds_and_monotonicity=fit_artifact.bounds_and_monotonicity,
        train_prevalence=fit_artifact.train_prevalence,
        train_purged_by_departure=fit_artifact.train_purged_by_departure,
        train_purged_by_arrival_tail=fit_artifact.train_purged_by_arrival_tail,
        calibration_prevalence=fit_artifact.calibration_prevalence,
        calibration_purged_by_departure=fit_artifact.calibration_purged_by_departure,
        calibration_purged_by_arrival_tail=fit_artifact.calibration_purged_by_arrival_tail,
        raw_2025_purged_metrics=raw_m,
        calibrated_2025_purged_metrics=cal_m,
        gate_report=gate_report,
        reloaded_latency_ms=latency_summary,
        registration=registration,
        promotion=promotion,
        version_lineage_tags=version_tags,
    )


def run_champion_registration_from_processed(
    processed_dir: Path,
    *,
    model_config: Step3ModelConfig | None = None,
    calibration_config: CalibrationConfig | None = None,
    repo_root: Path | None = None,
    manifest_path: Path | None = None,
    tracking_uri: str | None = None,
    artifact_root: Path | None = None,
    model_name: str | None = None,
    experiment_name: str = DEFAULT_CHAMPION_EXPERIMENT_NAME,
    gate_config: PromotionGateConfig = PromotionGateConfig(),
    output_report_path: Path | None = None,
    output_runtime_path: Path | None = None,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    leakage_suite_runner: LeakageSuiteRunner | None = None,
) -> ChampionRegistrationWorkflowReport:
    """End-to-end ``make register-champion`` entrypoint reading ``data/processed/``."""
    root = repo_root.resolve() if repo_root is not None else Path.cwd().resolve()
    cfg = (
        model_config
        if model_config is not None
        else load_step3_model_config(root / DEFAULT_STEP3_CONFIG_REL_PATH)
    )
    cal_cfg = (
        calibration_config
        if calibration_config is not None
        else load_calibration_config(root / DEFAULT_CALIBRATION_CONFIG_REL_PATH)
    )
    resolved_manifest = (
        manifest_path.resolve() if manifest_path is not None else root / DEFAULT_MANIFEST_REL_PATH
    )
    data_manifest_lineage = load_data_manifest_lineage(resolved_manifest)
    git_lineage = resolve_git_lineage(repo_root=root)

    resolved_tracking_uri = (
        tracking_uri if tracking_uri is not None else resolve_default_tracking_uri(repo_root=root)
    )
    resolved_model_name = (
        model_name if model_name is not None else resolve_default_model_name(repo_root=root)
    )

    dataset = load_processed_development_dataset(
        processed_dir,
        target_column=cfg.target_column,
        step=FeatureStep.STEP_3_WEATHER_METAR,
        feature_columns=cfg.selected_feature_columns,
        expected_data_manifest_sha256=data_manifest_lineage.manifest_sha256,
        registry=registry,
    )

    tracker = Mlflow3SqliteTracker(
        resolved_tracking_uri,
        base_dir=root,
        artifact_root=artifact_root,
    )

    report = register_and_promote_champion_on_dataset(
        dataset=dataset,
        model_config=cfg,
        calibration_config=cal_cfg,
        data_manifest_lineage=data_manifest_lineage,
        git_lineage=git_lineage,
        tracker=tracker,
        repo_root=root,
        model_name=resolved_model_name,
        experiment_name=experiment_name,
        gate_config=gate_config,
        registry=registry,
        leakage_suite_runner=leakage_suite_runner,
    )

    if output_report_path is not None:
        _write_json_atomic(report.to_governance_dict(), output_report_path)
    if output_runtime_path is not None:
        _write_json_atomic(report.to_runtime_dict(), output_runtime_path)

    return report
