"""Holdout-isolated 2025 ablation ladder, target comparison, and Step 3 selection (`M1-09`).

This module lives under the ``ablation`` module segment protected by both the
static AST Holdout Firewall (``tests/leakage/test_temporal_splits_and_firewall.py``)
and the runtime ``sys._getframe()`` Holdout Firewall
(:mod:`flight_ml.application.holdout_firewall`). It **never** imports
``holdout_entrypoints`` or ``load_holdout_split`` and operates exclusively on
the ``2023-2025`` development population (``0`` 2026 holdout rows accessed).

Capabilities:
1. **Frozen Step 3 Model Configuration (:class:`Step3ModelConfig`):**
   Loads, validates, and persists ``config/step3_model_config.json`` with strict
   feature-registry alignment, CPU determinism, and anti-peeking checks.
2. **Canonical 2025 Ablation Ladder (:func:`run_ablation_ladder_and_targets`):**
   Evaluates and logs to MLflow 3 SQLite across all 12 expanding monthly 2025
   BRT folds:
   - ``step0_route_airline_30d_lag27d`` (non-ML causal 50/50 blend, 27d lag)
   - ``step0_route_airline_30d_lag0d`` (non-ML causal 50/50 blend, 0d live lag)
   - ``step1_checkout_lag27d`` (Step 1 LightGBM, 27d history + 27d+48h fold purge;
     reconciles ``BSS < 0`` for ``docs/SCOPE.md`` & ``M4-07`` Governance tab)
   - ``step1_live_lag0d`` (Step 1 LightGBM, 0d live history + 48h fold purge;
     apples-to-apples live-feed baseline for Steps 2 and 3)
   - ``step2_network_cascade`` (Step 1b + T-2 h actual-timestamp network cascade)
   - ``step3_weather_metar`` (Step 2 + backward as-of METAR ``tolerance="2h"``)
   Plus the Step 3 target comparison across ``y_del15``, ``y_sev45``, and
   ``y_sev60`` (including 2025 prevalence, ``P(arr_delay_min >= 120 | y = 1)``,
   and ``y_del15`` ``[16, 31]`` min noise share).
3. **Lean Hypothesis-Driven 2025 Step 3 Selection (:func:`run_step3_selection_study`):**
   Evaluates the 7 pre-registered CPU LightGBM hyperparameter configs
   (``H0``..``H6``) and up to 4 feature-subset candidates (``F0``..``F3``,
   strictly via ``RollingOriginConfig.feature_columns`` without touching
   ``point_in_time.py`` serving fast paths) under the pre-registered selection
   rule in ``docs/EVALUATION.md`` Section 2.3.
4. **Deterministic Governance Report Persistence:**
   Separates 100% deterministic aggregated metrics/curves/lineage
   (``docs/reports/ablation_ladder_2025.json``, zero row-level data, zero
   volatile ``run_id``/timestamps) from local runtime metadata
   (``data/processed/last_train_run.json``) and 2025 OOF predictions
   (``data/processed/oof_step3_selected_2025.parquet`` for ``M1-10``).
"""

from __future__ import annotations

import gc
import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from flight_ml.domain import (
    ANAC_VRA_PUBLICATION_LAG,
    ANAC_VRA_PUBLICATION_LAG_DAYS,
    DEFAULT_DEPARTURE_PURGE_HORIZON,
    DEFAULT_DEPARTURE_PURGE_HOURS,
    FEATURE_REGISTRY_V1,
    FLIGHT_KEY_COLUMN,
    HOLDOUT_START_UTC,
    LIVE_FEED_LAG,
    ROLLING_ORIGIN_FOLD_COUNT,
    TARGET_DEFINITIONS,
    TRAIN_START_UTC,
    VALIDATION_START_UTC,
    FeatureRegistry,
    FeatureStep,
    InvalidFeatureParameterError,
    InvalidSnapshotError,
    PurgeWindowSpec,
    SplitLeakageError,
    TargetName,
    build_2025_rolling_origin_fold_specs,
)
from flight_ml.domain.cutoff import CAUSAL_CUTOFF_HOURS
from flight_ml.infrastructure.data.auxiliary_ingestion import (
    AERODROMES_BR_FILENAME,
    HOLIDAYS_BR_FILENAME,
)
from flight_ml.infrastructure.data.manifest import DEFAULT_MANIFEST_REL_PATH
from flight_ml.infrastructure.data.splits import (
    load_development_splits,
    materialize_purged_training_window,
    materialize_rolling_origin_fold,
)
from flight_ml.infrastructure.data.vra_sanitizer import (
    VRA_CLEAN_FILENAME,
    VRA_SCHEDULED_FILENAME,
)
from flight_ml.infrastructure.evaluation.metrics import (
    DEFAULT_ECE_N_BINS,
    DEFAULT_PRECISION_AT_K_FRACTION,
    EvaluationMetricBundle,
    evaluate_binary_predictions,
)
from flight_ml.infrastructure.evaluation.rolling_origin import (
    DEFAULT_LGBM_HYPERPARAMS,
    DEFAULT_ROLLING_ORIGIN_BOOST_ROUNDS,
    DEFAULT_ROLLING_ORIGIN_SEED,
    LoadedProcessedTables,
    OutOfFoldPredictions,
    ProcessedDevelopmentDataset,
    RollingOriginConfig,
    RollingOriginRunResult,
    load_processed_development_tables,
    run_rolling_origin_on_dataset,
    validate_development_frames,
)
from flight_ml.infrastructure.features import (
    assemble_step1_features,
    build_historical_rate_index,
)
from flight_ml.infrastructure.mlops.lineage import (
    DataManifestLineage,
    FeatureMatrixManifestLineage,
    build_feature_list_lineage,
    load_data_manifest_lineage,
    resolve_git_lineage,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import (
    LoggedRunSummary,
    Mlflow3SqliteTracker,
    RollingOriginFoldLogRecord,
    log_rolling_origin_run,
)

DEFAULT_STEP3_CONFIG_REL_PATH = Path("config/step3_model_config.json")
DEFAULT_ABLATION_REPORT_REL_PATH = Path("docs/reports/ablation_ladder_2025.json")
DEFAULT_LAST_TRAIN_RUN_FILENAME = "last_train_run.json"
DEFAULT_STEP3_OOF_FILENAME = "oof_step3_selected_2025.parquet"
DEFAULT_SELECTION_REPORT_FILENAME = "step3_selection_2025.json"

DEFAULT_ABLATION_EXPERIMENT_NAME = "m1-09-ablation-ladder"
DEFAULT_SELECTION_EXPERIMENT_NAME = "m1-09-step3-selection"
DEFAULT_ABLATION_THREADS: int = 8

ESCALATION_THRESHOLD_MIN: int = 120
DEL15_NOISE_LOWER_MIN: int = 16
DEL15_NOISE_UPPER_MIN: int = 31

LOW_GAIN_PRUNE_THRESHOLD: float = 0.001
PARSIMONY_MAX_LOG_LOSS_DELTA: float = 5e-5
PARSIMONY_MAX_BRIER_DELTA: float = 1e-5
PARSIMONY_MIN_PR_AUC_DELTA: float = -5e-4
PARSIMONY_MIN_REDUCTION_FRACTION: float = 0.10
BRIER_NON_INFERIORITY_TOL: float = 1e-5

STEP1_CHECKOUT_RUNG_ID = "step1_checkout_lag27d"
STEP1_LIVE_RUNG_ID = "step1_live_lag0d"
STEP0_LAG27D_RUNG_ID = "step0_route_airline_30d_lag27d"
STEP0_LAG0D_RUNG_ID = "step0_route_airline_30d_lag0d"
STEP2_RUNG_ID = "step2_network_cascade"
STEP3_RUNG_ID = "step3_weather_metar"

# Reference benchmark values recorded in docs/SCOPE.md (2025 clean population).
SCOPE_STEP1_REFERENCE: dict[str, float] = {
    "bss": -0.0082,
    "precision_at_5pct_pooled": 0.0592,
    "roc_auc": 0.6387,
}

# Measured M1-05 untuned default LightGBM (lr=0.05, rounds=200, leaves=31, min_leaf=50,
# lambda_l2=0.0) under full 27-day VRA lag (docs/DATA_SOURCES.md Section 10.3).
M1_05_UNTUNED_STEP1_LAG27D_ANCHOR: dict[str, float] = {
    "brier": 0.027274802630927183,
    "bss_causal_prior": -0.00609035586065465,
    "bss_realized": -0.006563133700977719,
    "ece_quantile_10": 0.004195659000410274,
    "ece_uniform_10": 0.0028911088239738816,
    "pr_auc": 0.04624545546987912,
    "precision_at_5pct_daily_mean": 0.05816496001219618,
    "precision_at_5pct_pooled": 0.05939538873437134,
    "roc_auc": 0.6504014681749478,
}

SCOPE_STEP3_REFERENCE: dict[str, float] = {
    "brier": 0.02596,
    "bss": 0.0418,
    "ece": 0.00064,
    "pr_auc": 0.1149,
    "pr_auc_lift": 4.12,
    "precision_at_5pct_pooled": 0.1359,
    "prevalence": 0.0279,
    "roc_auc": 0.7213,
}

# Pre-registered MILESTONES.md M1 exit gates for Step 3 raw scores on 2025 y_sev60.
MILESTONE_M1_STEP3_GATES: dict[str, float] = {
    "brier_max": 0.0262,
    "bss_min": 0.035,
    "ece_uniform_max": 0.002,
    "pr_auc_min": 0.110,
    "precision_at_5pct_pooled_min": 0.130,
    "roc_auc_min": 0.715,
}

_DISPERSION_METRIC_KEYS: tuple[str, ...] = (
    "roc_auc",
    "pr_auc",
    "pr_auc_lift",
    "log_loss",
    "brier",
    "bss_causal_prior",
    "bss_realized",
    "ece_quantile_10",
    "ece_uniform_10",
    "precision_at_5pct_pooled",
    "precision_at_5pct_daily_mean",
    "precision_at_5pct_daily_weighted",
)

_STEP0_ROUTE_COL = "route_sev60_rate_30d"
_STEP0_AIRLINE_COL = "airline_sev60_rate_30d"


def _utc_lit(ts: Any) -> pl.Expr:
    return pl.lit(ts, dtype=pl.Datetime("us", "UTC"))


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, path)


def _write_parquet_atomic(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.rechunk().write_parquet(tmp_path)
    os.replace(tmp_path, path)


def compute_fold_dispersion(
    fold_records: Sequence[RollingOriginFoldLogRecord],
) -> dict[str, dict[str, float]]:
    """Compute per-fold dispersion (mean, std, min, max, p10, p90) across folds."""
    if not fold_records:
        raise ValueError("fold_records must be non-empty.")

    summary: dict[str, dict[str, float]] = {}
    for key in _DISPERSION_METRIC_KEYS:
        vals = np.array(
            [rec.metrics.to_flat_metrics()[key] for rec in fold_records],
            dtype=np.float64,
        )
        summary[key] = {
            "max": float(np.max(vals)),
            "mean": float(np.mean(vals)),
            "min": float(np.min(vals)),
            "p10": float(np.quantile(vals, 0.10)),
            "p90": float(np.quantile(vals, 0.90)),
            "std": float(np.std(vals, ddof=0)),
        }
    return summary


def _fold_record_to_deterministic_dict(rec: RollingOriginFoldLogRecord) -> dict[str, Any]:
    """Serialize one fold record without volatile wall-clock ``train_seconds``."""
    return {
        "arrival_completion_cutoff_utc": rec.arrival_completion_cutoff_utc,
        "departure_cutoff_utc": rec.departure_cutoff_utc,
        "fold_index": rec.fold_index,
        "fold_label": rec.fold_label,
        "metrics": rec.metrics.to_dict(include_calibration_curves=False),
        "purged_by_arrival_tail": rec.purged_by_arrival_tail,
        "purged_by_departure": rec.purged_by_departure,
        "train_prevalence": rec.train_prevalence,
        "train_rows": rec.train_rows,
        "train_start_utc": rec.train_start_utc,
        "val_end_utc": rec.val_end_utc,
        "val_start_utc": rec.val_start_utc,
    }


def evaluate_m1_step3_gates(metrics: EvaluationMetricBundle) -> dict[str, bool]:
    """Evaluate all pre-registered ``MILESTONES.md`` M1 Step 3 gates on 2025 OOF ``y_sev60``."""
    checks = {
        "brier_le_0_0262": metrics.brier <= MILESTONE_M1_STEP3_GATES["brier_max"],
        "bss_causal_prior_ge_0_035": (
            metrics.bss_causal_prior >= MILESTONE_M1_STEP3_GATES["bss_min"]
        ),
        "bss_realized_ge_0_035": metrics.bss_realized >= MILESTONE_M1_STEP3_GATES["bss_min"],
        "ece_uniform_10_le_0_002": (
            metrics.ece_uniform_10 <= MILESTONE_M1_STEP3_GATES["ece_uniform_max"]
        ),
        "pr_auc_ge_0_110": metrics.pr_auc >= MILESTONE_M1_STEP3_GATES["pr_auc_min"],
        "precision_at_5pct_pooled_ge_0_130": (
            metrics.precision_at_5pct_pooled
            >= MILESTONE_M1_STEP3_GATES["precision_at_5pct_pooled_min"]
        ),
        "roc_auc_ge_0_715": metrics.roc_auc >= MILESTONE_M1_STEP3_GATES["roc_auc_min"],
    }
    checks["all_passed"] = all(checks.values())
    return checks


@dataclass(frozen=True)
class HyperparamCandidateSpec:
    """One pre-registered CPU LightGBM candidate configuration in the M1-09 tuning study."""

    candidate_id: str
    hypothesis: str
    num_boost_round: int
    lgbm_params: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "hypothesis": self.hypothesis,
            "lgbm_params": dict(sorted(self.lgbm_params.items())),
            "num_boost_round": self.num_boost_round,
        }


# Pre-registered lean 7-config CPU LightGBM tuning grid (docs/EVALUATION.md Section 2.3).
STEP3_HYPERPARAM_CANDIDATES: tuple[HyperparamCandidateSpec, ...] = (
    HyperparamCandidateSpec(
        candidate_id="H0_default",
        hypothesis="M1-08 untuned baseline (lr=0.05, rounds=200, leaves=31, min_leaf=50).",
        num_boost_round=200,
        lgbm_params={
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "boosting": "gbdt",
            "feature_fraction": 1.0,
            "lambda_l2": 0.0,
            "learning_rate": 0.05,
            "min_data_in_leaf": 50,
            "num_leaves": 31,
        },
    ),
    HyperparamCandidateSpec(
        candidate_id="H1_more_rounds",
        hypothesis=(
            "Top-decile convergence test: double rounds (400) at lr=0.05 to test whether "
            "M1-08 Decile 9 under-prediction (-0.00746) was under-convergence."
        ),
        num_boost_round=400,
        lgbm_params={
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "boosting": "gbdt",
            "feature_fraction": 1.0,
            "lambda_l2": 0.0,
            "learning_rate": 0.05,
            "min_data_in_leaf": 50,
            "num_leaves": 31,
        },
    ),
    HyperparamCandidateSpec(
        candidate_id="H2_slow_shrinkage",
        hypothesis=(
            "Smooth rare-event shrinkage: lr=0.03, rounds=500, min_leaf=100, lambda_l2=5.0, "
            "feature_fraction=0.8 to reduce high-risk tail variance."
        ),
        num_boost_round=500,
        lgbm_params={
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "boosting": "gbdt",
            "feature_fraction": 0.8,
            "lambda_l2": 5.0,
            "learning_rate": 0.03,
            "min_data_in_leaf": 100,
            "num_leaves": 31,
        },
    ),
    HyperparamCandidateSpec(
        candidate_id="H3_higher_capacity_reg",
        hypothesis=(
            "Interaction capacity (weather x cascade x hub): leaves=63 with leaf floor 150, "
            "lambda_l2=10.0, feature_fraction=0.8, lr=0.04, rounds=350."
        ),
        num_boost_round=350,
        lgbm_params={
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "boosting": "gbdt",
            "feature_fraction": 0.8,
            "lambda_l2": 10.0,
            "learning_rate": 0.04,
            "min_data_in_leaf": 150,
            "num_leaves": 63,
        },
    ),
    HyperparamCandidateSpec(
        candidate_id="H4_conservative_reg",
        hypothesis=(
            "High regularization / anti-shift: leaves=31, min_leaf=200, lambda_l2=20.0, "
            "feature_fraction=0.7, bagging_fraction=0.8 (freq=1) for seasonal stability."
        ),
        num_boost_round=350,
        lgbm_params={
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "boosting": "gbdt",
            "feature_fraction": 0.7,
            "lambda_l2": 20.0,
            "learning_rate": 0.04,
            "min_data_in_leaf": 200,
            "num_leaves": 31,
        },
    ),
    HyperparamCandidateSpec(
        candidate_id="H5_compact_shallow",
        hypothesis=(
            "Compact low-variance trees (leaves=15, min_leaf=100, lambda_l2=5.0, rounds=400) "
            "testing generalization and faster CPU TreeSHAP for M1-11."
        ),
        num_boost_round=400,
        lgbm_params={
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "boosting": "gbdt",
            "feature_fraction": 0.8,
            "lambda_l2": 5.0,
            "learning_rate": 0.05,
            "min_data_in_leaf": 100,
            "num_leaves": 15,
        },
    ),
    HyperparamCandidateSpec(
        candidate_id="H6_high_cap_deep_conv",
        hypothesis=(
            "Upper capacity + deeper shrinkage: lr=0.03, rounds=500, leaves=63, min_leaf=200, "
            "lambda_l2=15.0, feature_fraction=0.75, bagging_fraction=0.8 (freq=1)."
        ),
        num_boost_round=500,
        lgbm_params={
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "boosting": "gbdt",
            "feature_fraction": 0.75,
            "lambda_l2": 15.0,
            "learning_rate": 0.03,
            "min_data_in_leaf": 200,
            "num_leaves": 63,
        },
    ),
)


@dataclass(frozen=True)
class Step3ModelConfig:
    """Committed frozen Step 3 model specification produced by M1-09."""

    config_id: str
    selected_feature_columns: tuple[str, ...]
    num_boost_round: int = DEFAULT_ROLLING_ORIGIN_BOOST_ROUNDS
    lgbm_params: Mapping[str, Any] = field(default_factory=lambda: dict(DEFAULT_LGBM_HYPERPARAMS))
    seed: int = DEFAULT_ROLLING_ORIGIN_SEED
    num_threads: int = DEFAULT_ABLATION_THREADS
    target_column: TargetName = TargetName.Y_SEV60
    feature_registry_version: str = FEATURE_REGISTRY_V1.version
    feature_registry_schema_hash: str = FEATURE_REGISTRY_V1.schema_hash
    experiment_name: str = DEFAULT_ABLATION_EXPERIMENT_NAME
    selection_rationale: str = ""
    schema_version: int = 1
    registry: FeatureRegistry = FEATURE_REGISTRY_V1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"Unsupported Step3ModelConfig schema_version={self.schema_version}.")
        if not isinstance(self.config_id, str) or not self.config_id.strip():
            raise ValueError("config_id must be a non-empty string.")
        raw_target: object = self.target_column
        if isinstance(raw_target, str) and not isinstance(raw_target, TargetName):
            object.__setattr__(self, "target_column", TargetName(raw_target))
        if self.target_column is not TargetName.Y_SEV60:
            raise ValueError(
                f"Step3ModelConfig primary target must be 'y_sev60'; got {self.target_column!r}."
            )
        if (
            self.feature_registry_version != self.registry.version
            or self.feature_registry_schema_hash != self.registry.schema_hash
        ):
            raise ValueError(
                f"Step3ModelConfig registry mismatch: config has "
                f"{self.feature_registry_version!r} ({self.feature_registry_schema_hash[:16]}...), "
                f"active registry is {self.registry.version!r} "
                f"({self.registry.schema_hash[:16]}...)."
            )

        selected_tuple = tuple(self.selected_feature_columns)
        # Validate features & LightGBM hyperparameters via RollingOriginConfig invariants.
        validated_ro = RollingOriginConfig(
            target_column=self.target_column,
            step=FeatureStep.STEP_3_WEATHER_METAR,
            feature_columns=selected_tuple,
            seed=self.seed,
            num_threads=self.num_threads,
            num_boost_round=self.num_boost_round,
            lgbm_params=self.lgbm_params,
            experiment_name=self.experiment_name,
            registry=self.registry,
        )
        # Ensure every cumulative ablation step retains at least one feature.
        for step in (
            FeatureStep.STEP_1_SCHEDULE_HISTORY,
            FeatureStep.STEP_2_NETWORK_CASCADE,
            FeatureStep.STEP_3_WEATHER_METAR,
        ):
            allowed = set(self.registry.columns_for_step(step))
            step_cols = tuple(c for c in selected_tuple if c in allowed)
            if not step_cols:
                raise InvalidFeatureParameterError(
                    "Step3ModelConfig selected_feature_columns retains 0 features for "
                    f"{step.value}."
                )

        object.__setattr__(self, "config_id", self.config_id.strip())
        object.__setattr__(self, "selected_feature_columns", validated_ro.resolved_feature_columns)
        object.__setattr__(self, "lgbm_params", dict(sorted(validated_ro.lgbm_params.items())))
        object.__setattr__(self, "experiment_name", validated_ro.experiment_name)
        object.__setattr__(self, "selection_rationale", self.selection_rationale.strip())

    def feature_columns_for_step(self, step: FeatureStep) -> tuple[str, ...]:
        """Return selected features belonging cumulatively to ``step`` in canonical order."""
        allowed = set(self.registry.columns_for_step(step))
        return tuple(c for c in self.selected_feature_columns if c in allowed)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic JSON-compatible dictionary."""
        return {
            "config_id": self.config_id,
            "experiment_name": self.experiment_name,
            "feature_count": len(self.selected_feature_columns),
            "feature_registry_schema_hash": self.feature_registry_schema_hash,
            "feature_registry_version": self.feature_registry_version,
            "lgbm_params": dict(sorted(self.lgbm_params.items())),
            "num_boost_round": self.num_boost_round,
            "num_threads": self.num_threads,
            "schema_version": self.schema_version,
            "seed": self.seed,
            "selected_feature_columns": list(self.selected_feature_columns),
            "selection_rationale": self.selection_rationale,
            "target_column": self.target_column.value,
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    ) -> Step3ModelConfig:
        """Deserialize and validate a frozen Step 3 configuration dictionary."""
        return cls(
            schema_version=int(payload.get("schema_version", 1)),
            config_id=str(payload["config_id"]),
            target_column=TargetName(str(payload.get("target_column", TargetName.Y_SEV60.value))),
            feature_registry_version=str(payload["feature_registry_version"]),
            feature_registry_schema_hash=str(payload["feature_registry_schema_hash"]),
            selected_feature_columns=tuple(str(c) for c in payload["selected_feature_columns"]),
            seed=int(payload["seed"]),
            num_threads=int(payload["num_threads"]),
            num_boost_round=int(payload["num_boost_round"]),
            lgbm_params=dict(payload["lgbm_params"]),
            experiment_name=str(payload.get("experiment_name", DEFAULT_ABLATION_EXPERIMENT_NAME)),
            selection_rationale=str(payload.get("selection_rationale", "")),
            registry=registry,
        )


def load_step3_model_config(
    path: Path,
    *,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
) -> Step3ModelConfig:
    """Load and validate ``config/step3_model_config.json`` fail-fast."""
    if not path.is_file():
        raise FileNotFoundError(f"Step 3 model config not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Step 3 model config must be a JSON object: {path}")
    return Step3ModelConfig.from_dict(payload, registry=registry)


def save_step3_model_config(config: Step3ModelConfig, path: Path) -> None:
    """Write ``Step3ModelConfig`` atomically as canonical sorted JSON."""
    _write_json_atomic(config.to_dict(), path)


@dataclass(frozen=True)
class TargetEmpiricalProfile:
    """Empirical 2025 prevalence and >= 120-min escalation profile for one binary target."""

    target_column: TargetName
    threshold_minutes: int
    role: str
    row_count: int
    positive_count: int
    prevalence: float
    ge_120_count: int
    p_ge_120_given_positive: float
    delay_16_to_31_count: int | None = None
    delay_16_to_31_share: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ge_120_count": self.ge_120_count,
            "p_ge_120_given_positive": self.p_ge_120_given_positive,
            "positive_count": self.positive_count,
            "prevalence": self.prevalence,
            "role": self.role,
            "row_count": self.row_count,
            "target_column": self.target_column.value,
            "threshold_minutes": self.threshold_minutes,
        }
        if self.delay_16_to_31_count is not None and self.delay_16_to_31_share is not None:
            payload["delay_16_to_31_count"] = self.delay_16_to_31_count
            payload["delay_16_to_31_share"] = self.delay_16_to_31_share
        return payload


def compute_target_empirical_profiles(
    targets_df: pl.DataFrame,
) -> dict[TargetName, TargetEmpiricalProfile]:
    """Compute exact 2025 empirical prevalence and ``P(>=120 | y=1)`` strictly on 2025 rows.

    Rejects any 2026 holdout rows fail-closed (:class:`SplitLeakageError`) and
    verifies exact parity between stored binary target columns and domain strict
    ``> threshold_minutes`` semantics.
    """
    required = (
        "dep_sched_utc",
        "arr_delay_min",
        TargetName.Y_DEL15.value,
        TargetName.Y_SEV45.value,
        TargetName.Y_SEV60.value,
    )
    missing = [col for col in required if col not in targets_df.columns]
    if missing:
        raise InvalidSnapshotError(
            f"targets_df is missing required column(s) for target profiling: {', '.join(missing)}."
        )

    holdout_rows = targets_df.filter(pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_START_UTC)).height
    if holdout_rows > 0:
        raise SplitLeakageError(
            f"Target profiling received {holdout_rows} 2026 holdout row(s) >= HOLDOUT_START_UTC."
        )

    val_2025 = targets_df.filter(
        (pl.col("dep_sched_utc") >= _utc_lit(VALIDATION_START_UTC))
        & (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_START_UTC))
    )
    n_rows = val_2025.height
    if n_rows == 0:
        raise InvalidSnapshotError("targets_df contains 0 rows in the 2025 validation window.")

    delays = val_2025["arr_delay_min"].cast(pl.Float64).to_numpy()
    if not np.all(np.isfinite(delays)):
        raise InvalidSnapshotError(
            "2025 validation arr_delay_min contains null or non-finite values."
        )

    profiles: dict[TargetName, TargetEmpiricalProfile] = {}
    for target_name in (TargetName.Y_DEL15, TargetName.Y_SEV45, TargetName.Y_SEV60):
        t_def = TARGET_DEFINITIONS[target_name]
        stored_y = val_2025[target_name.value].cast(pl.Int8).to_numpy()
        expected_y = (delays > float(t_def.threshold_minutes)).astype(np.int8)
        if not np.array_equal(stored_y, expected_y):
            raise InvalidSnapshotError(
                f"Target column {target_name.value!r} disagrees with domain rule "
                f"arr_delay_min > {t_def.threshold_minutes}."
            )

        pos_mask = stored_y == 1
        n_pos = int(np.sum(pos_mask))
        if n_pos == 0:
            raise InvalidSnapshotError(
                f"2025 validation window contains 0 positive rows for {target_name.value!r}."
            )
        ge_120 = int(np.sum(pos_mask & (delays >= float(ESCALATION_THRESHOLD_MIN))))

        noise_cnt: int | None = None
        noise_share: float | None = None
        if target_name is TargetName.Y_DEL15:
            noise_cnt = int(
                np.sum(
                    pos_mask
                    & (delays >= float(DEL15_NOISE_LOWER_MIN))
                    & (delays <= float(DEL15_NOISE_UPPER_MIN))
                )
            )
            noise_share = float(noise_cnt) / float(n_pos)

        profiles[target_name] = TargetEmpiricalProfile(
            target_column=target_name,
            threshold_minutes=t_def.threshold_minutes,
            role=t_def.role.value,
            row_count=n_rows,
            positive_count=n_pos,
            prevalence=float(n_pos) / float(n_rows),
            ge_120_count=ge_120,
            p_ge_120_given_positive=float(ge_120) / float(n_pos),
            delay_16_to_31_count=noise_cnt,
            delay_16_to_31_share=noise_share,
        )

    return profiles


def _load_bounded_dev_scheduled(scheduled_path: Path) -> pl.DataFrame:
    if not scheduled_path.is_file():
        raise FileNotFoundError(f"Scheduled VRA Parquet file not found: {scheduled_path}")
    df = (
        pl.scan_parquet(scheduled_path)
        .filter(
            (pl.col("dep_sched_utc") >= _utc_lit(TRAIN_START_UTC))
            & (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_START_UTC))
        )
        .collect()
    )
    leaked = df.filter(
        (pl.col("dep_sched_utc") < _utc_lit(TRAIN_START_UTC))
        | (pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_START_UTC))
    ).height
    if leaked > 0:
        raise SplitLeakageError(f"Scheduled development load leaked {leaked} out-of-window row(s).")
    return df


def build_step1_lagged_development_dataset(
    interim_dir: Path,
    *,
    targets_df: pl.DataFrame,
    feature_columns: Sequence[str],
    history_lag: timedelta = ANAC_VRA_PUBLICATION_LAG,
    target_column: TargetName = TargetName.Y_SEV60,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    feature_matrix_lineage: FeatureMatrixManifestLineage | None = None,
) -> ProcessedDevelopmentDataset:
    """Materialize Step 1 features at ``history_lag`` strictly over 2023-2025 interim tables.

    Never reads 2026 holdout rows, verifies 1-to-1 ``flight_key`` parity against
    ``targets_df`` from ``data/processed/``, and validates fail-closed via
    :func:`validate_development_frames`.
    """
    clean_path = interim_dir / VRA_CLEAN_FILENAME
    sched_path = interim_dir / VRA_SCHEDULED_FILENAME
    aero_path = interim_dir / AERODROMES_BR_FILENAME
    hol_path = interim_dir / HOLIDAYS_BR_FILENAME

    for required in (clean_path, sched_path, aero_path, hol_path):
        if not required.is_file():
            raise FileNotFoundError(
                f"Required interim Parquet file for 27d-lagged Step 1 not found: {required}."
            )

    dev_splits = load_development_splits(clean_path)
    dev_clean = dev_splits.development_df
    dev_sched = _load_bounded_dev_scheduled(sched_path)

    holdout_leaks = (
        dev_clean.filter(pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_START_UTC)).height
        + dev_sched.filter(pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_START_UTC)).height
    )
    if holdout_leaks > 0:
        raise SplitLeakageError(
            f"27d Step 1 builder leaked {holdout_leaks} holdout row(s) >= HOLDOUT_START_UTC."
        )

    if dev_clean.height != targets_df.height:
        raise InvalidSnapshotError(
            f"Interim dev clean row count ({dev_clean.height}) does not match processed "
            f"targets_df ({targets_df.height}). Re-run `make features`."
        )

    aerodromes_df = pl.read_parquet(aero_path)
    holidays_df = pl.read_parquet(hol_path)

    rate_index = build_historical_rate_index(
        dev_clean,
        dev_sched,
        aerodromes_df=aerodromes_df,
    )
    step1_features = assemble_step1_features(
        dev_clean,
        index=rate_index,
        aerodromes_df=aerodromes_df,
        holidays_df=holidays_df,
        history_lag=history_lag,
        include_flight_key=True,
    )

    return validate_development_frames(
        step1_features,
        targets_df,
        feature_columns=feature_columns,
        target_column=target_column,
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        registry=registry,
        feature_matrix_lineage=feature_matrix_lineage,
    )


@dataclass(frozen=True)
class AblationRungResult:
    """Evaluated 12-fold 2025 ablation rung (Step 0 non-ML or Steps 1-3 LightGBM)."""

    rung_id: str
    step_label: str
    description: str
    model_family: str
    target_column: TargetName
    target_role: str
    feature_step: str
    feature_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    history_lag_days: float
    training_label_lag_days: float
    fold_records: tuple[RollingOriginFoldLogRecord, ...]
    fold_dispersion: dict[str, dict[str, float]]
    pooled_metrics: EvaluationMetricBundle
    holdout_rows_accessed: int
    total_elapsed_seconds: float
    mlflow_run: LoggedRunSummary | None = None
    oof: OutOfFoldPredictions | None = None

    def to_deterministic_dict(self) -> dict[str, Any]:
        """Serialize deterministic governance fields (zero row-level or volatile runtime data)."""
        return {
            "categorical_feature_count": len(self.categorical_columns),
            "description": self.description,
            "feature_columns": list(self.feature_columns),
            "feature_count": len(self.feature_columns),
            "feature_step": self.feature_step,
            "fold_dispersion": self.fold_dispersion,
            "history_lag_days": self.history_lag_days,
            "holdout_rows_accessed": self.holdout_rows_accessed,
            "model_family": self.model_family,
            "numeric_feature_count": len(self.feature_columns) - len(self.categorical_columns),
            "per_fold": [_fold_record_to_deterministic_dict(rec) for rec in self.fold_records],
            "pooled_metrics": self.pooled_metrics.to_dict(include_calibration_curves=True),
            "rung_id": self.rung_id,
            "step_label": self.step_label,
            "target_column": self.target_column.value,
            "target_role": self.target_role,
            "training_label_lag_days": self.training_label_lag_days,
        }

    def to_runtime_dict(self) -> dict[str, Any]:
        """Serialize volatile execution metadata for git-ignored local run audit."""
        return {
            "mlflow_run": self.mlflow_run.to_dict() if self.mlflow_run is not None else None,
            "per_fold_train_seconds": {
                rec.fold_label: rec.train_seconds for rec in self.fold_records
            },
            "rung_id": self.rung_id,
            "total_elapsed_seconds": self.total_elapsed_seconds,
        }


def run_step0_baseline_rolling_origin(
    dataset: ProcessedDevelopmentDataset,
    *,
    rung_id: str,
    step_label: str,
    description: str,
    history_lag: timedelta,
    training_label_lag: timedelta,
    experiment_name: str,
    tracking_uri: str | None,
    repo_root: Path,
    manifest_path: Path | None,
    artifact_root: Path | None = None,
    top_fraction: float = DEFAULT_PRECISION_AT_K_FRACTION,
    ece_n_bins: int = DEFAULT_ECE_N_BINS,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    extra_tags: Mapping[str, str] | None = None,
) -> AblationRungResult:
    """Evaluate Step 0 non-ML causal 50/50 route+airline 30d blend across all 12 2025 folds."""
    t0_total = time.perf_counter()
    aligned = dataset.aligned_df
    for req in (_STEP0_ROUTE_COL, _STEP0_AIRLINE_COL):
        if req not in aligned.columns:
            raise InvalidFeatureParameterError(
                f"Step 0 baseline requires column {req!r} in dataset."
            )

    feature_cols = (_STEP0_ROUTE_COL, _STEP0_AIRLINE_COL)
    feature_lineage = build_feature_list_lineage(
        feature_cols,
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        registry=registry,
    )
    git_lineage = resolve_git_lineage(repo_root)
    data_manifest_lineage: DataManifestLineage | None = None
    if tracking_uri is not None:
        resolved_manifest = (
            manifest_path if manifest_path is not None else repo_root / DEFAULT_MANIFEST_REL_PATH
        )
        data_manifest_lineage = load_data_manifest_lineage(resolved_manifest)

    fold_specs = build_2025_rolling_origin_fold_specs()
    assert len(fold_specs) == ROLLING_ORIGIN_FOLD_COUNT

    fold_records: list[RollingOriginFoldLogRecord] = []
    pooled_y_parts: list[npt.NDArray[np.int8]] = []
    pooled_prob_parts: list[npt.NDArray[np.float64]] = []
    pooled_prior_parts: list[npt.NDArray[np.float64]] = []
    pooled_key_parts: list[npt.NDArray[np.str_]] = []
    pooled_day_parts: list[npt.NDArray[np.str_]] = []

    for spec in fold_specs:
        t0_fold = time.perf_counter()
        if training_label_lag > timedelta(0):
            lagged_purge_spec = PurgeWindowSpec(
                eval_start_utc=spec.val_start_utc - training_label_lag,
                departure_purge_horizon=DEFAULT_DEPARTURE_PURGE_HORIZON,
            )
            t_mat = materialize_purged_training_window(
                aligned,
                purge_spec=lagged_purge_spec,
                window_start_utc=spec.train_start_utc,
                label=f"{rung_id}_fold_{spec.fold_index:02d}_{spec.fold_label}",
            )
            fold_train_df = t_mat.train_df
            fold_val_df = aligned.filter(
                (pl.col("dep_sched_utc") >= _utc_lit(spec.val_start_utc))
                & (pl.col("dep_sched_utc") < _utc_lit(spec.val_end_utc))
            )
            dep_cutoff_iso = lagged_purge_spec.departure_cutoff_utc.isoformat()
            arr_cutoff_iso = lagged_purge_spec.arrival_completion_cutoff_utc.isoformat()
        else:
            fold_data = materialize_rolling_origin_fold(aligned, spec)
            t_mat = fold_data.train_materialization
            fold_train_df = fold_data.train_df
            fold_val_df = fold_data.val_df
            dep_cutoff_iso = spec.train_departure_end_utc.isoformat()
            arr_cutoff_iso = spec.train_arrival_cutoff_utc.isoformat()

        if fold_train_df.height == 0 or fold_val_df.height == 0:
            raise SplitLeakageError(
                f"Step 0 fold {spec.fold_label!r} has empty train ({fold_train_df.height}) "
                f"or val ({fold_val_df.height}) split."
            )

        y_train = fold_train_df["_target"].to_numpy().astype(np.float64)
        train_prev = float(np.mean(y_train))

        y_val = fold_val_df["_target"].to_numpy().astype(np.int8)
        r30 = fold_val_df[_STEP0_ROUTE_COL].cast(pl.Float64).to_numpy()
        a30 = fold_val_df[_STEP0_AIRLINE_COL].cast(pl.Float64).to_numpy()
        val_probs = np.clip(0.5 * (r30 + a30), 0.0, 1.0)

        val_keys = fold_val_df[FLIGHT_KEY_COLUMN].to_numpy().astype(np.str_)
        val_days = fold_val_df["_dep_date_brt_str"].to_numpy().astype(np.str_)

        fold_metrics = evaluate_binary_predictions(
            y_val,
            val_probs,
            causal_reference_prevalence=train_prev,
            brt_dates=val_days,
            tie_breaker_keys=val_keys,
            top_fraction=top_fraction,
            ece_n_bins=ece_n_bins,
        )
        fold_elapsed = time.perf_counter() - t0_fold

        fold_records.append(
            RollingOriginFoldLogRecord(
                fold_index=spec.fold_index,
                fold_label=spec.fold_label,
                train_start_utc=spec.train_start_utc.isoformat(),
                departure_cutoff_utc=dep_cutoff_iso,
                arrival_completion_cutoff_utc=arr_cutoff_iso,
                val_start_utc=spec.val_start_utc.isoformat(),
                val_end_utc=spec.val_end_utc.isoformat(),
                train_rows=t_mat.train_count,
                purged_by_departure=t_mat.purged_by_departure_count,
                purged_by_arrival_tail=t_mat.purged_by_arrival_tail_count,
                train_prevalence=train_prev,
                train_seconds=fold_elapsed,
                metrics=fold_metrics,
            )
        )

        pooled_y_parts.append(y_val)
        pooled_prob_parts.append(val_probs)
        pooled_prior_parts.append(np.full(y_val.size, train_prev, dtype=np.float64))
        pooled_key_parts.append(val_keys)
        pooled_day_parts.append(val_days)

    pooled_y = np.concatenate(pooled_y_parts)
    pooled_probs = np.concatenate(pooled_prob_parts)
    pooled_prior = np.concatenate(pooled_prior_parts)
    pooled_keys = np.concatenate(pooled_key_parts)
    pooled_days = np.concatenate(pooled_day_parts)

    pooled_metrics = evaluate_binary_predictions(
        pooled_y,
        pooled_probs,
        causal_reference_prevalence=pooled_prior,
        brt_dates=pooled_days,
        tie_breaker_keys=pooled_keys,
        top_fraction=top_fraction,
        ece_n_bins=ece_n_bins,
    )
    fold_dispersion = compute_fold_dispersion(fold_records)

    hist_lag_days = history_lag.total_seconds() / 86_400.0
    train_lag_days = training_label_lag.total_seconds() / 86_400.0

    mlflow_summary: LoggedRunSummary | None = None
    if tracking_uri is not None:
        assert data_manifest_lineage is not None
        tracker = Mlflow3SqliteTracker(
            tracking_uri,
            base_dir=repo_root,
            artifact_root=artifact_root,
        )
        tags: dict[str, str] = {
            "ablation.history_lag_days": f"{hist_lag_days:g}",
            "ablation.rung_id": rung_id,
            "ablation.step_label": step_label,
            "ablation.target_role": TARGET_DEFINITIONS[dataset.target_column].role.value,
            "ablation.training_label_lag_days": f"{train_lag_days:g}",
        }
        if extra_tags is not None:
            for k, v in extra_tags.items():
                tags[str(k)] = str(v)

        mlflow_summary = log_rolling_origin_run(
            tracker=tracker,
            experiment_name=experiment_name,
            run_name=rung_id,
            model_family="step0_causal_historical_rate",
            target_column=dataset.target_column.value,
            params={
                "arrival_cutoff_hours": CAUSAL_CUTOFF_HOURS,
                "blend_formula": "0.5 * route_sev60_rate_30d + 0.5 * airline_sev60_rate_30d",
                "departure_purge_hours": DEFAULT_DEPARTURE_PURGE_HOURS,
                "history_lag_days": hist_lag_days,
                "training_label_lag_days": train_lag_days,
            },
            fold_records=fold_records,
            pooled_metrics=pooled_metrics,
            feature_lineage=feature_lineage,
            data_manifest_lineage=data_manifest_lineage,
            git_lineage=git_lineage,
            feature_matrix_lineage=dataset.feature_matrix_lineage,
            extra_tags=tags,
            holdout_rows_accessed=0,
        )

    total_elapsed = time.perf_counter() - t0_total
    return AblationRungResult(
        rung_id=rung_id,
        step_label=step_label,
        description=description,
        model_family="step0_causal_historical_rate",
        target_column=dataset.target_column,
        target_role=TARGET_DEFINITIONS[dataset.target_column].role.value,
        feature_step="step_0_historical_rate",
        feature_columns=feature_cols,
        categorical_columns=(),
        history_lag_days=hist_lag_days,
        training_label_lag_days=train_lag_days,
        fold_records=tuple(fold_records),
        fold_dispersion=fold_dispersion,
        pooled_metrics=pooled_metrics,
        holdout_rows_accessed=0,
        total_elapsed_seconds=total_elapsed,
        mlflow_run=mlflow_summary,
        oof=None,
    )


def _rolling_origin_result_to_ablation_rung(
    res: RollingOriginRunResult,
    *,
    rung_id: str,
    step_label: str,
    description: str,
    retain_oof: bool = False,
) -> AblationRungResult:
    return AblationRungResult(
        rung_id=rung_id,
        step_label=step_label,
        description=description,
        model_family="lightgbm_cpu_gbdt",
        target_column=res.config.target_column,
        target_role=TARGET_DEFINITIONS[res.config.target_column].role.value,
        feature_step=res.config.step.value,
        feature_columns=res.config.resolved_feature_columns,
        categorical_columns=res.config.resolved_categorical_columns,
        history_lag_days=res.config.history_lag.total_seconds() / 86_400.0,
        training_label_lag_days=res.config.training_label_lag.total_seconds() / 86_400.0,
        fold_records=res.fold_records,
        fold_dispersion=compute_fold_dispersion(res.fold_records),
        pooled_metrics=res.pooled_metrics,
        holdout_rows_accessed=res.holdout_rows_accessed,
        total_elapsed_seconds=res.total_elapsed_seconds,
        mlflow_run=res.mlflow_run,
        oof=res.oof if retain_oof else None,
    )


def _compute_rung_delta(
    comparison_id: str,
    baseline: AblationRungResult,
    candidate: AblationRungResult,
) -> dict[str, Any]:
    bm = baseline.pooled_metrics
    cm = candidate.pooled_metrics
    return {
        "baseline_rung_id": baseline.rung_id,
        "candidate_rung_id": candidate.rung_id,
        "comparison_id": comparison_id,
        "delta_brier": cm.brier - bm.brier,
        "delta_bss_causal_prior": cm.bss_causal_prior - bm.bss_causal_prior,
        "delta_bss_realized": cm.bss_realized - bm.bss_realized,
        "delta_ece_quantile_10": cm.ece_quantile_10 - bm.ece_quantile_10,
        "delta_ece_uniform_10": cm.ece_uniform_10 - bm.ece_uniform_10,
        "delta_log_loss": cm.log_loss - bm.log_loss,
        "delta_pr_auc": cm.pr_auc - bm.pr_auc,
        "delta_pr_auc_lift": cm.pr_auc_lift - bm.pr_auc_lift,
        "delta_precision_at_5pct_daily_mean": (
            cm.daily_precision.unweighted_mean - bm.daily_precision.unweighted_mean
        ),
        "delta_precision_at_5pct_pooled": (
            cm.precision_at_5pct_pooled - bm.precision_at_5pct_pooled
        ),
        "delta_roc_auc": cm.roc_auc - bm.roc_auc,
    }


@dataclass(frozen=True)
class TargetBenchmarkEntry:
    """Combined 2025 empirical profile and Step 3 predictive metrics for one target."""

    empirical_profile: TargetEmpiricalProfile
    rung: AblationRungResult

    def to_deterministic_dict(self) -> dict[str, Any]:
        return {
            "empirical_profile": self.empirical_profile.to_dict(),
            "fold_dispersion": self.rung.fold_dispersion,
            "per_fold": [_fold_record_to_deterministic_dict(rec) for rec in self.rung.fold_records],
            "pooled_metrics": self.rung.pooled_metrics.to_dict(include_calibration_curves=True),
            "rung_id": self.rung.rung_id,
            "target_column": self.empirical_profile.target_column.value,
        }


def build_checkout_discard_rationale(
    step1_checkout_vs_scope: Mapping[str, Any],
    step3_vs_scope_and_milestones: Mapping[str, Any],
) -> str:
    """Build an honest, metric-grounded checkout-model discard rationale for governance UI."""
    s1 = step1_checkout_vs_scope["measured_step1_checkout_lag27d"]
    s3 = step3_vs_scope_and_milestones["measured_step3_selected"]
    neg_prior_folds = s1.get("negative_bss_causal_prior_folds", [])
    neg_real_folds = s1.get("negative_bss_realized_folds", [])
    bss_p = float(s1["bss_causal_prior"])
    bss_r = float(s1["bss_realized"])
    if bss_p < 0.0 and bss_r < 0.0:
        bss_phrase = (
            f"exhibits negative pooled Brier Skill Score (BSS_prior={bss_p:+.4f}, "
            f"BSS_realized={bss_r:+.4f})"
        )
    else:
        bss_phrase = (
            f"remains near-zero in pooled Brier Skill Score even under heavy H6 regularization "
            f"(BSS_prior={bss_p:+.4f}, BSS_realized={bss_r:+.4f}, vs. Step 3 "
            f"{float(s3['bss_causal_prior']):+.4f}), with negative monthly BSS in "
            f"{len(neg_prior_folds)}/12 causal-prior folds ({', '.join(neg_prior_folds)}) "
            f"and {len(neg_real_folds)}/12 realized-climatology folds "
            f"({', '.join(neg_real_folds)}), while the untuned M1-05 Step 1 full-27d baseline "
            f"reproduces pooled BSS=-0.0061 (-0.0066 realized)"
        )
    return (
        f"step1_checkout_lag27d honors the real ~27-day ANAC VRA publication lag "
        f"(27d history + 27d+48h fold purge) without a live feed, achieves only "
        f"ROC-AUC={float(s1['roc_auc']):.4f} and pooled Precision@5%="
        f"{float(s1['precision_at_5pct_pooled']) * 100.0:.2f}% (vs. Step 3 "
        f"ROC-AUC={float(s3['roc_auc']):.4f} and "
        f"{float(s3['precision_at_5pct_pooled']) * 100.0:.2f}%), and {bss_phrase}, "
        f"confirming docs/SCOPE.md's decision to discard static Checkout prediction "
        f"and concentrate inference at T-2 h (Step 3)."
    )


def build_step1_checkout_vs_scope_summary(
    *,
    pooled_metrics: Mapping[str, Any],
    per_fold: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Construct deterministic Step 1a checkout comparison against SCOPE.md and M1-05 anchor."""
    roc_auc = float(pooled_metrics["roc_auc"])
    p5_pooled = float(pooled_metrics["precision_at_5pct_pooled"])
    p5_daily = float(pooled_metrics["daily_precision"]["unweighted_mean"])
    brier = float(pooled_metrics["brier"])
    bss_prior = float(pooled_metrics["bss_causal_prior"])
    bss_real = float(pooled_metrics["bss_realized"])
    ece_q = float(pooled_metrics["ece_quantile_10"])
    ece_u = float(pooled_metrics["ece_uniform_10"])
    neg_prior_folds = [
        str(f["fold_label"]) for f in per_fold if float(f["metrics"]["bss_causal_prior"]) < 0.0
    ]
    neg_real_folds = [
        str(f["fold_label"]) for f in per_fold if float(f["metrics"]["bss_realized"]) < 0.0
    ]
    return {
        "delta_vs_scope": {
            "bss_causal_prior": bss_prior - SCOPE_STEP1_REFERENCE["bss"],
            "bss_realized": bss_real - SCOPE_STEP1_REFERENCE["bss"],
            "precision_at_5pct_pooled": (
                p5_pooled - SCOPE_STEP1_REFERENCE["precision_at_5pct_pooled"]
            ),
            "roc_auc": roc_auc - SCOPE_STEP1_REFERENCE["roc_auc"],
        },
        "m1_05_untuned_step1_lag27d_anchor": dict(M1_05_UNTUNED_STEP1_LAG27D_ANCHOR),
        "measured_step1_checkout_lag27d": {
            "brier": brier,
            "bss_causal_prior": bss_prior,
            "bss_realized": bss_real,
            "ece_quantile_10": ece_q,
            "ece_uniform_10": ece_u,
            "negative_bss_causal_prior_folds": neg_prior_folds,
            "negative_bss_pooled_confirmed": bss_prior < 0.0 and bss_real < 0.0,
            "negative_bss_realized_folds": neg_real_folds,
            "precision_at_5pct_daily_mean": p5_daily,
            "precision_at_5pct_pooled": p5_pooled,
            "roc_auc": roc_auc,
        },
        "scope_reference": dict(SCOPE_STEP1_REFERENCE),
    }


@dataclass(frozen=True)
class AblationLadderReport:
    """Complete deterministic governance artifact + local runtime audit for ``make train``."""

    selected_model_config: Step3ModelConfig
    ablation_rungs: tuple[AblationRungResult, ...]
    target_comparison: tuple[TargetBenchmarkEntry, ...]
    marginal_deltas: tuple[dict[str, Any], ...]
    step1_checkout_vs_scope: dict[str, Any]
    step3_vs_scope_and_milestones: dict[str, Any]
    data_manifest_sha256: str | None
    feature_matrix_manifest_sha256: str | None
    holdout_rows_accessed: int
    total_elapsed_seconds: float
    step3_oof: OutOfFoldPredictions | None = None

    def get_rung(self, rung_id: str) -> AblationRungResult:
        for rung in self.ablation_rungs:
            if rung.rung_id == rung_id:
                return rung
        raise KeyError(f"Ablation rung {rung_id!r} not found.")

    def to_deterministic_dict(self) -> dict[str, Any]:
        """Serialize 100% deterministic aggregated governance artifact (zero row-level data)."""
        return {
            "ablation_ladder": [r.to_deterministic_dict() for r in self.ablation_rungs],
            "ablation_rung_ids": [r.rung_id for r in self.ablation_rungs],
            "governance_notes": {
                "checkout_model_discard_rationale": build_checkout_discard_rationale(
                    self.step1_checkout_vs_scope,
                    self.step3_vs_scope_and_milestones,
                ),
                "contains_row_level_data": False,
                "dual_step1_persisted": [STEP1_CHECKOUT_RUNG_ID, STEP1_LIVE_RUNG_ID],
            },
            "holdout_rows_accessed": self.holdout_rows_accessed,
            "lineage": {
                "data_manifest_sha256": self.data_manifest_sha256,
                "feature_matrix_manifest_sha256": self.feature_matrix_manifest_sha256,
                "feature_registry_schema_hash": (
                    self.selected_model_config.feature_registry_schema_hash
                ),
                "feature_registry_version": self.selected_model_config.feature_registry_version,
            },
            "marginal_deltas": list(self.marginal_deltas),
            "reference_comparisons": {
                "step1_checkout_vs_scope": self.step1_checkout_vs_scope,
                "step3_vs_scope_and_milestones": self.step3_vs_scope_and_milestones,
            },
            "schema_version": 1,
            "selected_model_config": self.selected_model_config.to_dict(),
            "target_comparison": [t.to_deterministic_dict() for t in self.target_comparison],
            "validation_window": "2025-01..2025-12 BRT (12 expanding monthly folds)",
        }

    def to_runtime_dict(self) -> dict[str, Any]:
        """Serialize volatile execution metadata for git-ignored local run audit."""
        return {
            "ablation_runs": [r.to_runtime_dict() for r in self.ablation_rungs],
            "executed_at_utc": datetime.now(tz=UTC).isoformat(),
            "holdout_rows_accessed": self.holdout_rows_accessed,
            "target_runs": [t.rung.to_runtime_dict() for t in self.target_comparison],
            "total_elapsed_seconds": self.total_elapsed_seconds,
        }

    def format_text(self) -> str:
        """Render concise human-readable tables for Steps 0-3 and target comparison."""
        lines: list[str] = [
            "=== [M1-09] 2025 Rolling-Origin Ablation Ladder & Target Comparison ===",
            (
                f"Config: {self.selected_model_config.config_id} | "
                f"Registry: {self.selected_model_config.feature_registry_version} "
                f"({len(self.selected_model_config.selected_feature_columns)} features) | "
                f"Holdout rows accessed: {self.holdout_rows_accessed} | "
                f"Elapsed: {self.total_elapsed_seconds:.1f}s"
            ),
            "",
            "--- Ablation Ladder (y_sev60, 12 Expanding Monthly 2025 Folds) ---",
            (
                f"  {'Rung':<32} {'Feat':>4} {'Lag':>5} {'ROC-AUC':>8} {'PR-AUC':>8} "
                f"{'Lift':>6} {'Brier':>8} {'BSS(P)':>8} {'BSS(R)':>8} "
                f"{'ECE(Q)':>8} {'ECE(U)':>8} {'P@5%Pl':>7} {'P@5%Dy':>7}"
            ),
        ]
        for r in self.ablation_rungs:
            m = r.pooled_metrics
            lines.append(
                f"  {r.rung_id:<32} {len(r.feature_columns):>4} "
                f"{round(r.history_lag_days):>4}d "
                f"{m.roc_auc:>8.4f} {m.pr_auc:>8.4f} {m.pr_auc_lift:>5.2f}x "
                f"{m.brier:>8.5f} {m.bss_causal_prior:>+8.4f} {m.bss_realized:>+8.4f} "
                f"{m.ece_quantile_10:>8.5f} {m.ece_uniform_10:>8.5f} "
                f"{m.precision_at_5pct_pooled * 100.0:>6.2f}% "
                f"{m.daily_precision.unweighted_mean * 100.0:>6.2f}%"
            )

        if self.target_comparison:
            lines.extend(
                [
                    "",
                    "--- Target Comparison (Step 3 Selected Config, 2025 Rolling-Origin) ---",
                    (
                        f"  {'Target':<10} {'Prev':>8} {'P(>=120|y=1)':>13} {'ROC-AUC':>8} "
                        f"{'PR-AUC':>8} {'Lift':>6} {'Brier':>8} {'BSS(P)':>8} "
                        f"{'ECE(Q)':>8} {'ECE(U)':>8} {'P@5%Pl':>7}"
                    ),
                ]
            )
            for t in self.target_comparison:
                ep = t.empirical_profile
                m = t.rung.pooled_metrics
                lines.append(
                    f"  {ep.target_column.value:<10} {ep.prevalence * 100.0:>7.2f}% "
                    f"{ep.p_ge_120_given_positive * 100.0:>12.2f}% "
                    f"{m.roc_auc:>8.4f} {m.pr_auc:>8.4f} {m.pr_auc_lift:>5.2f}x "
                    f"{m.brier:>8.5f} {m.bss_causal_prior:>+8.4f} "
                    f"{m.ece_quantile_10:>8.5f} {m.ece_uniform_10:>8.5f} "
                    f"{m.precision_at_5pct_pooled * 100.0:>6.2f}%"
                )

        gates = self.step3_vs_scope_and_milestones["milestone_m1_gates"]
        lines.extend(
            [
                "",
                f"--- MILESTONES.md M1 Step 3 Gates: all_passed={gates['all_passed']} ---",
            ]
        )
        return "\n".join(lines)


def run_ablation_ladder_and_targets(
    *,
    model_config: Step3ModelConfig,
    processed_dir: Path,
    interim_dir: Path,
    repo_root: Path,
    manifest_path: Path | None = None,
    tracking_uri: str | None = None,
    artifact_root: Path | None = None,
    include_targets: bool = True,
    output_report_path: Path | None = None,
    output_runtime_path: Path | None = None,
    output_oof_path: Path | None = None,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
) -> AblationLadderReport:
    """Execute the full canonical 2025 ablation ladder (Steps 0-3) and target comparison."""
    t0 = time.perf_counter()
    resolved_root = repo_root.resolve()
    resolved_manifest = (
        manifest_path if manifest_path is not None else resolved_root / DEFAULT_MANIFEST_REL_PATH
    )

    expected_manifest_sha: str | None = None
    if tracking_uri is not None or resolved_manifest.is_file():
        expected_manifest_sha = load_data_manifest_lineage(resolved_manifest).manifest_sha256

    # 1. Load holdout-free 0d processed tables ONCE (0 2026 rows).
    tables: LoadedProcessedTables = load_processed_development_tables(
        processed_dir,
        registry=registry,
        expected_data_manifest_sha256=expected_manifest_sha,
    )
    target_profiles = compute_target_empirical_profiles(tables.targets_df)

    # 2. Build 27d-lagged Step 1 development dataset strictly < HOLDOUT_START_UTC.
    step1_cols = model_config.feature_columns_for_step(FeatureStep.STEP_1_SCHEDULE_HISTORY)
    step2_cols = model_config.feature_columns_for_step(FeatureStep.STEP_2_NETWORK_CASCADE)
    step3_cols = model_config.feature_columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)

    step1_27d_dataset = build_step1_lagged_development_dataset(
        interim_dir,
        targets_df=tables.targets_df,
        feature_columns=step1_cols,
        history_lag=ANAC_VRA_PUBLICATION_LAG,
        target_column=TargetName.Y_SEV60,
        registry=registry,
        feature_matrix_lineage=tables.feature_matrix_lineage,
    )

    # 3. Step 0 (lag=27d and lag=0d) non-ML causal historical-rate baselines.
    step0_lag27d = run_step0_baseline_rolling_origin(
        step1_27d_dataset,
        rung_id=STEP0_LAG27D_RUNG_ID,
        step_label="Step 0 (lag=27d)",
        description=(
            "Non-ML causal 50/50 route+airline 30d y_sev60 rate under 27-day ANAC VRA lag."
        ),
        history_lag=ANAC_VRA_PUBLICATION_LAG,
        training_label_lag=ANAC_VRA_PUBLICATION_LAG,
        experiment_name=model_config.experiment_name,
        tracking_uri=tracking_uri,
        repo_root=resolved_root,
        manifest_path=resolved_manifest,
        artifact_root=artifact_root,
        registry=registry,
        extra_tags={"run_purpose": "m1_09_ablation_ladder"},
    )

    step1_0d_dataset = validate_development_frames(
        tables.features_df,
        tables.targets_df,
        feature_columns=step1_cols,
        target_column=TargetName.Y_SEV60,
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        registry=registry,
        feature_matrix_lineage=tables.feature_matrix_lineage,
    )
    step0_lag0d = run_step0_baseline_rolling_origin(
        step1_0d_dataset,
        rung_id=STEP0_LAG0D_RUNG_ID,
        step_label="Step 0 (lag=0d)",
        description=(
            "Non-ML causal 50/50 route+airline 30d y_sev60 rate under 0-day live status feed."
        ),
        history_lag=LIVE_FEED_LAG,
        training_label_lag=LIVE_FEED_LAG,
        experiment_name=model_config.experiment_name,
        tracking_uri=tracking_uri,
        repo_root=resolved_root,
        manifest_path=resolved_manifest,
        artifact_root=artifact_root,
        registry=registry,
        extra_tags={"run_purpose": "m1_09_ablation_ladder"},
    )

    # 4. Step 1a: Static Checkout / VRA 27-day lag (reconciling BSS < 0 for SCOPE.md & M4-07).
    step1_checkout_res = run_rolling_origin_on_dataset(
        step1_27d_dataset,
        config=RollingOriginConfig(
            target_column=TargetName.Y_SEV60,
            step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
            feature_columns=step1_cols,
            history_lag=ANAC_VRA_PUBLICATION_LAG,
            training_label_lag=ANAC_VRA_PUBLICATION_LAG,
            seed=model_config.seed,
            num_threads=model_config.num_threads,
            num_boost_round=model_config.num_boost_round,
            lgbm_params=model_config.lgbm_params,
            experiment_name=model_config.experiment_name,
            run_name=STEP1_CHECKOUT_RUNG_ID,
            tracking_uri=tracking_uri,
            artifact_root=artifact_root,
            manifest_path=resolved_manifest,
            extra_tags={
                "ablation.config_id": model_config.config_id,
                "ablation.history_lag_days": str(ANAC_VRA_PUBLICATION_LAG_DAYS),
                "ablation.rung_id": STEP1_CHECKOUT_RUNG_ID,
                "ablation.step_label": "Step 1a (checkout lag=27d)",
                "ablation.target_role": "primary",
                "ablation.training_label_lag_days": str(ANAC_VRA_PUBLICATION_LAG_DAYS),
                "run_purpose": "m1_09_ablation_ladder",
            },
            registry=registry,
        ),
        repo_root=resolved_root,
    )
    step1_checkout = _rolling_origin_result_to_ablation_rung(
        step1_checkout_res,
        rung_id=STEP1_CHECKOUT_RUNG_ID,
        step_label="Step 1a (checkout lag=27d)",
        description=(
            "Static Checkout baseline: Step 1 schedule/calendar/history under full 27-day "
            "ANAC VRA publication lag (27d history + 27d+48h fold purge); documents BSS < 0 "
            "discard rationale for docs/SCOPE.md and M4-07 Governance tab."
        ),
    )
    del step1_27d_dataset, step1_checkout_res
    gc.collect()

    # 5. Step 1b: Live-feed 0d Step 1 baseline (apples-to-apples base for Steps 2 and 3).
    step1_live_res = run_rolling_origin_on_dataset(
        step1_0d_dataset,
        config=RollingOriginConfig(
            target_column=TargetName.Y_SEV60,
            step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
            feature_columns=step1_cols,
            history_lag=LIVE_FEED_LAG,
            training_label_lag=LIVE_FEED_LAG,
            seed=model_config.seed,
            num_threads=model_config.num_threads,
            num_boost_round=model_config.num_boost_round,
            lgbm_params=model_config.lgbm_params,
            experiment_name=model_config.experiment_name,
            run_name=STEP1_LIVE_RUNG_ID,
            tracking_uri=tracking_uri,
            artifact_root=artifact_root,
            manifest_path=resolved_manifest,
            extra_tags={
                "ablation.config_id": model_config.config_id,
                "ablation.history_lag_days": "0",
                "ablation.rung_id": STEP1_LIVE_RUNG_ID,
                "ablation.step_label": "Step 1b (live lag=0d)",
                "ablation.target_role": "primary",
                "ablation.training_label_lag_days": "0",
                "run_purpose": "m1_09_ablation_ladder",
            },
            registry=registry,
        ),
        repo_root=resolved_root,
    )
    step1_live = _rolling_origin_result_to_ablation_rung(
        step1_live_res,
        rung_id=STEP1_LIVE_RUNG_ID,
        step_label="Step 1b (live lag=0d)",
        description=(
            "Step 1 schedule, calendar, and 0-day live-feed historical rates (+48h fold purge); "
            "apples-to-apples live-feed baseline isolating incremental Step 2 and Step 3 gains."
        ),
    )
    del step1_0d_dataset, step1_live_res
    gc.collect()

    # 6. Step 2: Step 1b + T-2 h actual-timestamp network cascade.
    step2_dataset = validate_development_frames(
        tables.features_df,
        tables.targets_df,
        feature_columns=step2_cols,
        target_column=TargetName.Y_SEV60,
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        registry=registry,
        feature_matrix_lineage=tables.feature_matrix_lineage,
    )
    step2_res = run_rolling_origin_on_dataset(
        step2_dataset,
        config=RollingOriginConfig(
            target_column=TargetName.Y_SEV60,
            step=FeatureStep.STEP_2_NETWORK_CASCADE,
            feature_columns=step2_cols,
            history_lag=LIVE_FEED_LAG,
            training_label_lag=LIVE_FEED_LAG,
            seed=model_config.seed,
            num_threads=model_config.num_threads,
            num_boost_round=model_config.num_boost_round,
            lgbm_params=model_config.lgbm_params,
            experiment_name=model_config.experiment_name,
            run_name=STEP2_RUNG_ID,
            tracking_uri=tracking_uri,
            artifact_root=artifact_root,
            manifest_path=resolved_manifest,
            extra_tags={
                "ablation.config_id": model_config.config_id,
                "ablation.history_lag_days": "0",
                "ablation.rung_id": STEP2_RUNG_ID,
                "ablation.step_label": "Step 2 (+ network cascade)",
                "ablation.target_role": "primary",
                "ablation.training_label_lag_days": "0",
                "run_purpose": "m1_09_ablation_ladder",
            },
            registry=registry,
        ),
        repo_root=resolved_root,
    )
    step2 = _rolling_origin_result_to_ablation_rung(
        step2_res,
        rung_id=STEP2_RUNG_ID,
        step_label="Step 2 (+ network cascade)",
        description=("Step 1b plus T-2 h actual-timestamp network-cascade propagation features."),
    )
    del step2_dataset, step2_res
    gc.collect()

    # 7. Step 3: Step 2 + backward as-of METAR weather (primary y_sev60 model).
    sev60_profile = target_profiles[TargetName.Y_SEV60]
    step3_dataset = validate_development_frames(
        tables.features_df,
        tables.targets_df,
        feature_columns=step3_cols,
        target_column=TargetName.Y_SEV60,
        step=FeatureStep.STEP_3_WEATHER_METAR,
        registry=registry,
        feature_matrix_lineage=tables.feature_matrix_lineage,
    )
    step3_res = run_rolling_origin_on_dataset(
        step3_dataset,
        config=RollingOriginConfig(
            target_column=TargetName.Y_SEV60,
            step=FeatureStep.STEP_3_WEATHER_METAR,
            feature_columns=step3_cols,
            history_lag=LIVE_FEED_LAG,
            training_label_lag=LIVE_FEED_LAG,
            seed=model_config.seed,
            num_threads=model_config.num_threads,
            num_boost_round=model_config.num_boost_round,
            lgbm_params=model_config.lgbm_params,
            experiment_name=model_config.experiment_name,
            run_name=STEP3_RUNG_ID,
            tracking_uri=tracking_uri,
            artifact_root=artifact_root,
            manifest_path=resolved_manifest,
            extra_tags={
                "ablation.config_id": model_config.config_id,
                "ablation.history_lag_days": "0",
                "ablation.rung_id": STEP3_RUNG_ID,
                "ablation.step_label": "Step 3 (+ METAR weather)",
                "ablation.target_p_ge_120_given_pos": (
                    f"{sev60_profile.p_ge_120_given_positive:.6f}"
                ),
                "ablation.target_prevalence_2025": f"{sev60_profile.prevalence:.6f}",
                "ablation.target_role": "primary",
                "ablation.training_label_lag_days": "0",
                "run_purpose": "m1_09_ablation_ladder",
            },
            registry=registry,
        ),
        repo_root=resolved_root,
    )
    step3 = _rolling_origin_result_to_ablation_rung(
        step3_res,
        rung_id=STEP3_RUNG_ID,
        step_label="Step 3 (+ METAR weather)",
        description=(
            "Step 2 plus backward as-of METAR weather (tolerance=2h); isolates weather gain "
            "and serves as the selected Step 3 y_sev60 model."
        ),
        retain_oof=True,
    )
    del step3_dataset, step3_res
    gc.collect()

    # 8. Target comparison (y_del15, y_sev45, y_sev60) under selected Step 3 config.
    target_entries: list[TargetBenchmarkEntry] = []
    if include_targets:
        for benchmark_target in (TargetName.Y_DEL15, TargetName.Y_SEV45):
            t_prof = target_profiles[benchmark_target]
            t_rung_id = f"step3_target_{benchmark_target.value}"
            t_dataset = validate_development_frames(
                tables.features_df,
                tables.targets_df,
                feature_columns=step3_cols,
                target_column=benchmark_target,
                step=FeatureStep.STEP_3_WEATHER_METAR,
                registry=registry,
                feature_matrix_lineage=tables.feature_matrix_lineage,
            )
            t_tags: dict[str, str] = {
                "ablation.config_id": model_config.config_id,
                "ablation.history_lag_days": "0",
                "ablation.rung_id": t_rung_id,
                "ablation.step_label": f"Step 3 target benchmark ({benchmark_target.value})",
                "ablation.target_p_ge_120_given_pos": f"{t_prof.p_ge_120_given_positive:.6f}",
                "ablation.target_prevalence_2025": f"{t_prof.prevalence:.6f}",
                "ablation.target_role": "benchmark",
                "ablation.training_label_lag_days": "0",
                "run_purpose": "m1_09_target_comparison",
            }
            if t_prof.delay_16_to_31_share is not None:
                t_tags["ablation.target_delay_16_to_31_share"] = (
                    f"{t_prof.delay_16_to_31_share:.6f}"
                )

            t_res = run_rolling_origin_on_dataset(
                t_dataset,
                config=RollingOriginConfig(
                    target_column=benchmark_target,
                    step=FeatureStep.STEP_3_WEATHER_METAR,
                    feature_columns=step3_cols,
                    history_lag=LIVE_FEED_LAG,
                    training_label_lag=LIVE_FEED_LAG,
                    seed=model_config.seed,
                    num_threads=model_config.num_threads,
                    num_boost_round=model_config.num_boost_round,
                    lgbm_params=model_config.lgbm_params,
                    experiment_name=model_config.experiment_name,
                    run_name=t_rung_id,
                    tracking_uri=tracking_uri,
                    artifact_root=artifact_root,
                    manifest_path=resolved_manifest,
                    extra_tags=t_tags,
                    registry=registry,
                ),
                repo_root=resolved_root,
            )
            t_rung = _rolling_origin_result_to_ablation_rung(
                t_res,
                rung_id=t_rung_id,
                step_label=f"Step 3 ({benchmark_target.value})",
                description=(
                    f"Comparative Step 3 benchmark on {benchmark_target.value} "
                    f"(arr_delay_min > {t_prof.threshold_minutes} min)."
                ),
            )
            target_entries.append(TargetBenchmarkEntry(empirical_profile=t_prof, rung=t_rung))
            del t_dataset, t_res
            gc.collect()

        target_entries.append(TargetBenchmarkEntry(empirical_profile=sev60_profile, rung=step3))

    ablation_rungs = (step0_lag27d, step0_lag0d, step1_checkout, step1_live, step2, step3)
    marginal_deltas = (
        _compute_rung_delta("step0_lag0d_vs_lag27d", step0_lag27d, step0_lag0d),
        _compute_rung_delta("step1_live_lag0d_vs_checkout_lag27d", step1_checkout, step1_live),
        _compute_rung_delta("step2_vs_step1_live_lag0d", step1_live, step2),
        _compute_rung_delta("step3_vs_step2", step2, step3),
        _compute_rung_delta("step3_vs_step1_checkout_lag27d", step1_checkout, step3),
    )

    step1_checkout_vs_scope = build_step1_checkout_vs_scope_summary(
        pooled_metrics=step1_checkout.pooled_metrics.to_dict(include_calibration_curves=False),
        per_fold=[_fold_record_to_deterministic_dict(rec) for rec in step1_checkout.fold_records],
    )

    s3m = step3.pooled_metrics
    step3_vs_scope_and_milestones: dict[str, Any] = {
        "delta_vs_scope": {
            "brier": s3m.brier - SCOPE_STEP3_REFERENCE["brier"],
            "bss_causal_prior": s3m.bss_causal_prior - SCOPE_STEP3_REFERENCE["bss"],
            "bss_realized": s3m.bss_realized - SCOPE_STEP3_REFERENCE["bss"],
            "ece_quantile_10": s3m.ece_quantile_10 - SCOPE_STEP3_REFERENCE["ece"],
            "ece_uniform_10": s3m.ece_uniform_10 - SCOPE_STEP3_REFERENCE["ece"],
            "pr_auc": s3m.pr_auc - SCOPE_STEP3_REFERENCE["pr_auc"],
            "pr_auc_lift": s3m.pr_auc_lift - SCOPE_STEP3_REFERENCE["pr_auc_lift"],
            "precision_at_5pct_pooled": (
                s3m.precision_at_5pct_pooled - SCOPE_STEP3_REFERENCE["precision_at_5pct_pooled"]
            ),
            "roc_auc": s3m.roc_auc - SCOPE_STEP3_REFERENCE["roc_auc"],
        },
        "measured_step3_selected": {
            "brier": s3m.brier,
            "bss_causal_prior": s3m.bss_causal_prior,
            "bss_realized": s3m.bss_realized,
            "ece_quantile_10": s3m.ece_quantile_10,
            "ece_uniform_10": s3m.ece_uniform_10,
            "log_loss": s3m.log_loss,
            "pr_auc": s3m.pr_auc,
            "pr_auc_lift": s3m.pr_auc_lift,
            "precision_at_5pct_daily_mean": s3m.daily_precision.unweighted_mean,
            "precision_at_5pct_daily_weighted": s3m.daily_precision.queue_weighted_mean,
            "precision_at_5pct_pooled": s3m.precision_at_5pct_pooled,
            "prevalence": s3m.prevalence,
            "roc_auc": s3m.roc_auc,
        },
        "milestone_m1_gates": evaluate_m1_step3_gates(s3m),
        "milestone_m1_thresholds": dict(MILESTONE_M1_STEP3_GATES),
        "scope_reference": dict(SCOPE_STEP3_REFERENCE),
    }

    report = AblationLadderReport(
        selected_model_config=model_config,
        ablation_rungs=ablation_rungs,
        target_comparison=tuple(target_entries),
        marginal_deltas=marginal_deltas,
        step1_checkout_vs_scope=step1_checkout_vs_scope,
        step3_vs_scope_and_milestones=step3_vs_scope_and_milestones,
        data_manifest_sha256=expected_manifest_sha,
        feature_matrix_manifest_sha256=(
            tables.feature_matrix_lineage.manifest_sha256
            if tables.feature_matrix_lineage is not None
            else None
        ),
        holdout_rows_accessed=0,
        total_elapsed_seconds=time.perf_counter() - t0,
        step3_oof=step3.oof,
    )

    if output_report_path is not None:
        _write_json_atomic(report.to_deterministic_dict(), output_report_path)
    if output_runtime_path is not None:
        _write_json_atomic(report.to_runtime_dict(), output_runtime_path)
    if output_oof_path is not None and report.step3_oof is not None:
        _write_parquet_atomic(report.step3_oof.to_dataframe(), output_oof_path)

    return report


# ---------------------------------------------------------------------------
# Lean Hypothesis-Driven 2025 Step 3 Selection (Hyperparameters + Subsets)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SelectionCandidateOutcome:
    """Evaluated candidate in the M1-09 hyperparameter or feature-subset study."""

    candidate_id: str
    stage: str
    hypothesis: str
    feature_columns: tuple[str, ...]
    num_boost_round: int
    lgbm_params: Mapping[str, Any]
    pooled_metrics: EvaluationMetricBundle
    fold_dispersion: dict[str, dict[str, float]]
    m1_gates: dict[str, bool]
    top_decile_signed_gap: float | None
    elapsed_seconds: float
    mlflow_run: LoggedRunSummary | None = None
    mean_normalized_gain_importance: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "candidate_id": self.candidate_id,
            "elapsed_seconds": self.elapsed_seconds,
            "feature_count": len(self.feature_columns),
            "fold_dispersion": self.fold_dispersion,
            "hypothesis": self.hypothesis,
            "lgbm_params": dict(sorted(self.lgbm_params.items())),
            "m1_gates": dict(self.m1_gates),
            "mlflow_run": self.mlflow_run.to_dict() if self.mlflow_run is not None else None,
            "num_boost_round": self.num_boost_round,
            "pooled_metrics": self.pooled_metrics.to_dict(include_calibration_curves=False),
            "stage": self.stage,
            "top_decile_signed_gap": self.top_decile_signed_gap,
        }
        if self.mean_normalized_gain_importance is not None:
            payload["mean_normalized_gain_importance"] = dict(
                sorted(
                    self.mean_normalized_gain_importance.items(),
                    key=lambda item: (-item[1], item[0]),
                )
            )
        return payload


def _extract_top_decile_signed_gap(metrics: EvaluationMetricBundle) -> float | None:
    non_empty = [b for b in metrics.calibration_curve_quantile.bins if b.count > 0]
    if not non_empty:
        return None
    return non_empty[-1].signed_calibration_gap


def select_best_hyperparam_candidate(
    candidates: Sequence[SelectionCandidateOutcome],
    *,
    baseline_id: str = "H0_default",
) -> tuple[SelectionCandidateOutcome, str]:
    """Apply the pre-registered 2025 selection rule (``docs/EVALUATION.md`` Section 2.3)."""
    if not candidates:
        raise ValueError("candidates must be non-empty.")

    eligible = [c for c in candidates if c.m1_gates.get("all_passed", False)]
    if not eligible:
        raise ValueError(
            "No hyperparameter candidate passed all MILESTONES.md M1 Step 3 hard gates."
        )

    baseline = next((c for c in candidates if c.candidate_id == baseline_id), None)
    best_brier = min(c.pooled_metrics.brier for c in eligible)
    baseline_pr_auc = baseline.pooled_metrics.pr_auc if baseline is not None else 0.0

    guarded = [
        c
        for c in eligible
        if c.pooled_metrics.brier <= best_brier + BRIER_NON_INFERIORITY_TOL
        and c.pooled_metrics.pr_auc >= baseline_pr_auc
    ]
    pool = guarded if guarded else eligible
    winner = min(
        pool,
        key=lambda c: (
            c.pooled_metrics.log_loss,
            c.pooled_metrics.brier,
            c.pooled_metrics.ece_quantile_10,
            c.candidate_id,
        ),
    )
    reason = (
        f"Selected {winner.candidate_id} under pre-registered 2025 rule "
        f"(passed all M1 gates; lowest pooled log_loss={winner.pooled_metrics.log_loss:.5f}, "
        f"brier={winner.pooled_metrics.brier:.5f}, pr_auc={winner.pooled_metrics.pr_auc:.4f}, "
        f"ece_q10={winner.pooled_metrics.ece_quantile_10:.5f}, "
        f"ece_u10={winner.pooled_metrics.ece_uniform_10:.5f})."
    )
    if not guarded:
        reason += " [Note: fallback to full M1-eligible pool because no candidate met both guards.]"
    return winner, reason


def build_feature_subset_candidates(
    full_feature_columns: Sequence[str],
    *,
    mean_normalized_gain: Mapping[str, float] | None = None,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    low_gain_threshold: float = LOW_GAIN_PRUNE_THRESHOLD,
) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    """Construct the pre-registered ``F0``..``F3`` feature-subset hypotheses."""
    full_tuple = tuple(full_feature_columns)
    protected = {
        registry.snapshot_metar_missing_column,
        registry.snapshot_historical_cancellation_rate_column,
    }

    candidates: list[tuple[str, str, tuple[str, ...]]] = [
        ("F0_full_77", "Full FEATURE_REGISTRY_V1 (v1.0.0, 77 causal features).", full_tuple),
    ]

    # F1: Origin-only METAR weather (drop strictly the 9 Step 3 dest_* METAR columns;
    # keep dest_icao, dest_elevation_ft, dest_is_metro_hub, dest_arr_*, dest_dep_*).
    dest_metar_cols = {
        spec.name
        for spec in registry.features
        if spec.step is FeatureStep.STEP_3_WEATHER_METAR and spec.name.startswith("dest_")
    }
    f1_cols = tuple(c for c in full_tuple if c not in dest_metar_cols)
    if len(f1_cols) < len(full_tuple):
        candidates.append(
            (
                "F1_origin_weather_only",
                (
                    f"Drop {len(full_tuple) - len(f1_cols)} destination METAR features "
                    f"({len(f1_cols)} features) to isolate symmetric destination weather gain."
                ),
                f1_cols,
            )
        )

    # F2: Drop 4 historical cancellation rate features from model inputs.
    cancel_cols = {
        spec.name for spec in registry.features if spec.family.value == "historical_cancellation"
    }
    f2_cols = tuple(c for c in full_tuple if c not in cancel_cols)
    if len(f2_cols) < len(full_tuple):
        candidates.append(
            (
                "F2_no_cancel_history",
                (
                    f"Drop {len(full_tuple) - len(f2_cols)} historical cancellation-rate model "
                    f"features ({len(f2_cols)} features) to test signal for operated y_sev60."
                ),
                f2_cols,
            )
        )

    # F3: Prune features whose mean normalized in-fold gain < low_gain_threshold,
    # preserving ContextSnapshot designated columns.
    if mean_normalized_gain is not None:
        f3_cols = tuple(
            c
            for c in full_tuple
            if c in protected or float(mean_normalized_gain.get(c, 0.0)) >= low_gain_threshold
        )
        # Ensure all 3 cumulative steps retain at least one feature.
        has_all_steps = all(
            any(c in set(registry.columns_for_step(step)) for c in f3_cols)
            for step in (
                FeatureStep.STEP_1_SCHEDULE_HISTORY,
                FeatureStep.STEP_2_NETWORK_CASCADE,
                FeatureStep.STEP_3_WEATHER_METAR,
            )
        )
        if has_all_steps and 0 < len(f3_cols) < len(full_tuple):
            dropped_count = len(full_tuple) - len(f3_cols)
            candidates.append(
                (
                    "F3_pruned_low_gain",
                    (
                        f"Drop {dropped_count} low-gain features "
                        f"(mean normalized in-fold gain < {low_gain_threshold:.3f}; "
                        f"{len(f3_cols)} features retained, preserving ContextSnapshot columns)."
                    ),
                    f3_cols,
                )
            )

    return tuple(candidates)


def select_best_feature_subset(
    candidates: Sequence[SelectionCandidateOutcome],
    *,
    baseline_id: str = "F0_full_77",
) -> tuple[SelectionCandidateOutcome, str]:
    """Apply the pre-registered feature-subset parsimony rule (Section 2.3)."""
    if not candidates:
        raise ValueError("Feature-subset candidates must be non-empty.")

    baseline = next((c for c in candidates if c.candidate_id == baseline_id), None)
    if baseline is None:
        raise ValueError(f"Baseline feature-subset candidate {baseline_id!r} not found.")
    if not baseline.m1_gates.get("all_passed", False):
        raise ValueError(f"Baseline {baseline_id!r} failed MILESTONES.md M1 hard gates.")

    bm = baseline.pooled_metrics
    base_count = len(baseline.feature_columns)
    max_parsimonious_count = int(np.floor((1.0 - PARSIMONY_MIN_REDUCTION_FRACTION) * base_count))

    qualifying_pruned: list[SelectionCandidateOutcome] = []
    for cand in candidates:
        if cand.candidate_id == baseline_id:
            continue
        if not cand.m1_gates.get("all_passed", False):
            continue
        if len(cand.feature_columns) >= base_count:
            continue
        cm = cand.pooled_metrics
        strictly_better = (
            cm.log_loss < bm.log_loss
            and cm.brier <= bm.brier
            and cm.pr_auc >= bm.pr_auc
            and cm.ece_quantile_10 <= bm.ece_quantile_10
        )
        parsimony_parity = (
            len(cand.feature_columns) <= max_parsimonious_count
            and (cm.log_loss - bm.log_loss) <= PARSIMONY_MAX_LOG_LOSS_DELTA
            and (cm.brier - bm.brier) <= PARSIMONY_MAX_BRIER_DELTA
            and (cm.pr_auc - bm.pr_auc) >= PARSIMONY_MIN_PR_AUC_DELTA
        )
        if strictly_better or parsimony_parity:
            qualifying_pruned.append(cand)

    if not qualifying_pruned:
        return (
            baseline,
            f"Retained {baseline.candidate_id} ({base_count} features, registry v1.0.0): "
            "no pruned subset met strict-improvement or >=10%-reduction parity criteria.",
        )

    winner = min(
        qualifying_pruned,
        key=lambda c: (
            c.pooled_metrics.log_loss,
            c.pooled_metrics.brier,
            len(c.feature_columns),
            c.candidate_id,
        ),
    )
    return (
        winner,
        f"Selected pruned subset {winner.candidate_id} ({len(winner.feature_columns)}/"
        f"{base_count} features; log_loss={winner.pooled_metrics.log_loss:.5f}, "
        f"brier={winner.pooled_metrics.brier:.5f}, pr_auc={winner.pooled_metrics.pr_auc:.4f}); "
        "requires minting registry v1.1.0.",
    )


@dataclass(frozen=True)
class Step3SelectionStudyReport:
    """Complete output of the lean 2025 Step 3 hyperparameter & feature-subset selection study."""

    hyperparam_outcomes: tuple[SelectionCandidateOutcome, ...]
    selected_hyperparam: SelectionCandidateOutcome
    hyperparam_selection_reason: str
    feature_subset_outcomes: tuple[SelectionCandidateOutcome, ...]
    selected_feature_subset: SelectionCandidateOutcome
    feature_selection_reason: str
    recommended_config: Step3ModelConfig
    requires_new_registry_version: bool
    holdout_rows_accessed: int
    total_elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_selection_reason": self.feature_selection_reason,
            "feature_subset_outcomes": [c.to_dict() for c in self.feature_subset_outcomes],
            "holdout_rows_accessed": self.holdout_rows_accessed,
            "hyperparam_outcomes": [c.to_dict() for c in self.hyperparam_outcomes],
            "hyperparam_selection_reason": self.hyperparam_selection_reason,
            "recommended_config": self.recommended_config.to_dict(),
            "requires_new_registry_version": self.requires_new_registry_version,
            "selected_feature_subset_id": self.selected_feature_subset.candidate_id,
            "selected_hyperparam_id": self.selected_hyperparam.candidate_id,
            "total_elapsed_seconds": self.total_elapsed_seconds,
        }

    def format_text(self) -> str:
        lines: list[str] = [
            "=== [M1-09] Lean 2025 Step 3 Hyperparameter & Feature-Subset Selection ===",
            f"Holdout rows accessed: {self.holdout_rows_accessed} | "
            f"Elapsed: {self.total_elapsed_seconds:.1f}s",
            "",
            "--- Stage 1: Hyperparameter Candidates (77 Features, 2025 OOF y_sev60) ---",
            (
                f"  {'ID':<24} {'ROC':>7} {'PR':>7} {'LogLoss':>8} {'Brier':>8} "
                f"{'BSS(P)':>8} {'ECE(Q)':>8} {'ECE(U)':>8} {'P@5%Pl':>7} "
                f"{'D9Gap':>8} {'Gates':>6}"
            ),
        ]
        for c in self.hyperparam_outcomes:
            m = c.pooled_metrics
            d9 = (
                f"{c.top_decile_signed_gap:>+8.5f}"
                if c.top_decile_signed_gap is not None
                else "n/a"
            )
            lines.append(
                f"  {c.candidate_id:<24} {m.roc_auc:>7.4f} {m.pr_auc:>7.4f} "
                f"{m.log_loss:>8.5f} {m.brier:>8.5f} {m.bss_causal_prior:>+8.4f} "
                f"{m.ece_quantile_10:>8.5f} {m.ece_uniform_10:>8.5f} "
                f"{m.precision_at_5pct_pooled * 100.0:>6.2f}% {d9} "
                f"{'PASS' if c.m1_gates['all_passed'] else 'FAIL':>6}"
            )
        lines.extend(
            [
                f"  -> {self.hyperparam_selection_reason}",
                "",
                "--- Stage 2: Feature-Subset Candidates (Winning Hyperparams, 2025 OOF) ---",
                (
                    f"  {'ID':<24} {'Feat':>4} {'ROC':>7} {'PR':>7} {'LogLoss':>8} "
                    f"{'Brier':>8} {'BSS(P)':>8} {'ECE(Q)':>8} {'ECE(U)':>8} "
                    f"{'P@5%Pl':>7} {'Gates':>6}"
                ),
            ]
        )
        for c in self.feature_subset_outcomes:
            m = c.pooled_metrics
            lines.append(
                f"  {c.candidate_id:<24} {len(c.feature_columns):>4} {m.roc_auc:>7.4f} "
                f"{m.pr_auc:>7.4f} {m.log_loss:>8.5f} {m.brier:>8.5f} "
                f"{m.bss_causal_prior:>+8.4f} {m.ece_quantile_10:>8.5f} "
                f"{m.ece_uniform_10:>8.5f} {m.precision_at_5pct_pooled * 100.0:>6.2f}% "
                f"{'PASS' if c.m1_gates['all_passed'] else 'FAIL':>6}"
            )
        lines.extend(
            [
                f"  -> {self.feature_selection_reason}",
                f"  -> Recommended config_id: {self.recommended_config.config_id} "
                f"(new_registry_required={self.requires_new_registry_version})",
            ]
        )
        return "\n".join(lines)


def run_step3_selection_study(
    *,
    processed_dir: Path,
    repo_root: Path,
    manifest_path: Path | None = None,
    tracking_uri: str | None = None,
    artifact_root: Path | None = None,
    experiment_name: str = DEFAULT_SELECTION_EXPERIMENT_NAME,
    hyperparam_candidates: Sequence[HyperparamCandidateSpec] = STEP3_HYPERPARAM_CANDIDATES,
    seed: int = DEFAULT_ROLLING_ORIGIN_SEED,
    num_threads: int = DEFAULT_ABLATION_THREADS,
    output_json_path: Path | None = None,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    enforce_m1_gates: bool = True,
) -> Step3SelectionStudyReport:
    """Execute the pre-registered 2025 Step 3 hyperparameter & feature-subset selection study."""
    t0 = time.perf_counter()
    resolved_root = repo_root.resolve()
    resolved_manifest = (
        manifest_path if manifest_path is not None else resolved_root / DEFAULT_MANIFEST_REL_PATH
    )

    expected_manifest_sha: str | None = None
    if tracking_uri is not None or resolved_manifest.is_file():
        expected_manifest_sha = load_data_manifest_lineage(resolved_manifest).manifest_sha256

    tables = load_processed_development_tables(
        processed_dir,
        registry=registry,
        expected_data_manifest_sha256=expected_manifest_sha,
    )
    full_cols = registry.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)
    full_dataset = validate_development_frames(
        tables.features_df,
        tables.targets_df,
        feature_columns=full_cols,
        target_column=TargetName.Y_SEV60,
        step=FeatureStep.STEP_3_WEATHER_METAR,
        registry=registry,
        feature_matrix_lineage=tables.feature_matrix_lineage,
    )

    # Stage 1: Evaluate all pre-registered hyperparameter configs on full 77 Step 3 features.
    hp_outcomes: list[SelectionCandidateOutcome] = []
    for spec in hyperparam_candidates:
        res = run_rolling_origin_on_dataset(
            full_dataset,
            config=RollingOriginConfig(
                target_column=TargetName.Y_SEV60,
                step=FeatureStep.STEP_3_WEATHER_METAR,
                feature_columns=full_cols,
                collect_gain_importance=True,
                seed=seed,
                num_threads=num_threads,
                num_boost_round=spec.num_boost_round,
                lgbm_params=spec.lgbm_params,
                experiment_name=experiment_name,
                run_name=spec.candidate_id,
                tracking_uri=tracking_uri,
                artifact_root=artifact_root,
                manifest_path=resolved_manifest,
                extra_tags={
                    "run_purpose": "m1_09_step3_hyperparam_selection",
                    "selection.candidate_id": spec.candidate_id,
                    "selection.stage": "hyperparams",
                },
                registry=registry,
            ),
            repo_root=resolved_root,
        )
        hp_outcomes.append(
            SelectionCandidateOutcome(
                candidate_id=spec.candidate_id,
                stage="hyperparams",
                hypothesis=spec.hypothesis,
                feature_columns=full_cols,
                num_boost_round=spec.num_boost_round,
                lgbm_params=dict(res.config.lgbm_params),
                pooled_metrics=res.pooled_metrics,
                fold_dispersion=compute_fold_dispersion(res.fold_records),
                m1_gates=evaluate_m1_step3_gates(res.pooled_metrics),
                top_decile_signed_gap=_extract_top_decile_signed_gap(res.pooled_metrics),
                elapsed_seconds=res.total_elapsed_seconds,
                mlflow_run=res.mlflow_run,
                mean_normalized_gain_importance=res.mean_normalized_gain_importance,
            )
        )
        gc.collect()

    if enforce_m1_gates:
        selected_hp, hp_reason = select_best_hyperparam_candidate(hp_outcomes)
    else:
        selected_hp = min(
            hp_outcomes,
            key=lambda c: (
                c.pooled_metrics.log_loss,
                c.pooled_metrics.brier,
                c.candidate_id,
            ),
        )
        hp_reason = (
            f"Selected {selected_hp.candidate_id} by lowest log_loss (gate check disabled for "
            "synthetic fixture test)."
        )

    # Stage 2: Evaluate pre-registered feature subsets strictly via feature_columns subsetting.
    subset_specs = build_feature_subset_candidates(
        full_cols,
        mean_normalized_gain=selected_hp.mean_normalized_gain_importance,
        registry=registry,
    )
    f0_outcome = SelectionCandidateOutcome(
        candidate_id="F0_full_77",
        stage="feature_subset",
        hypothesis=subset_specs[0][1],
        feature_columns=full_cols,
        num_boost_round=selected_hp.num_boost_round,
        lgbm_params=selected_hp.lgbm_params,
        pooled_metrics=selected_hp.pooled_metrics,
        fold_dispersion=selected_hp.fold_dispersion,
        m1_gates=selected_hp.m1_gates,
        top_decile_signed_gap=selected_hp.top_decile_signed_gap,
        elapsed_seconds=0.0,
        mlflow_run=selected_hp.mlflow_run,
        mean_normalized_gain_importance=selected_hp.mean_normalized_gain_importance,
    )
    subset_outcomes: list[SelectionCandidateOutcome] = [f0_outcome]

    for sub_id, sub_hyp, sub_cols in subset_specs[1:]:
        sub_dataset = validate_development_frames(
            tables.features_df,
            tables.targets_df,
            feature_columns=sub_cols,
            target_column=TargetName.Y_SEV60,
            step=FeatureStep.STEP_3_WEATHER_METAR,
            registry=registry,
            feature_matrix_lineage=tables.feature_matrix_lineage,
        )
        sub_res = run_rolling_origin_on_dataset(
            sub_dataset,
            config=RollingOriginConfig(
                target_column=TargetName.Y_SEV60,
                step=FeatureStep.STEP_3_WEATHER_METAR,
                feature_columns=sub_cols,
                seed=seed,
                num_threads=num_threads,
                num_boost_round=selected_hp.num_boost_round,
                lgbm_params=selected_hp.lgbm_params,
                experiment_name=experiment_name,
                run_name=f"{selected_hp.candidate_id}__{sub_id}",
                tracking_uri=tracking_uri,
                artifact_root=artifact_root,
                manifest_path=resolved_manifest,
                extra_tags={
                    "run_purpose": "m1_09_step3_feature_selection",
                    "selection.base_hyperparam_id": selected_hp.candidate_id,
                    "selection.candidate_id": sub_id,
                    "selection.stage": "feature_subset",
                },
                registry=registry,
            ),
            repo_root=resolved_root,
        )
        subset_outcomes.append(
            SelectionCandidateOutcome(
                candidate_id=sub_id,
                stage="feature_subset",
                hypothesis=sub_hyp,
                feature_columns=sub_cols,
                num_boost_round=selected_hp.num_boost_round,
                lgbm_params=selected_hp.lgbm_params,
                pooled_metrics=sub_res.pooled_metrics,
                fold_dispersion=compute_fold_dispersion(sub_res.fold_records),
                m1_gates=evaluate_m1_step3_gates(sub_res.pooled_metrics),
                top_decile_signed_gap=_extract_top_decile_signed_gap(sub_res.pooled_metrics),
                elapsed_seconds=sub_res.total_elapsed_seconds,
                mlflow_run=sub_res.mlflow_run,
            )
        )
        del sub_dataset, sub_res
        gc.collect()

    if enforce_m1_gates:
        selected_subset, subset_reason = select_best_feature_subset(subset_outcomes)
    else:
        selected_subset = f0_outcome
        subset_reason = "Retained F0_full_77 (gate check disabled for synthetic fixture test)."

    requires_new_reg = selected_subset.feature_columns != full_cols
    recommended = Step3ModelConfig(
        config_id=f"{selected_hp.candidate_id}__{selected_subset.candidate_id}",
        selected_feature_columns=selected_subset.feature_columns,
        num_boost_round=selected_hp.num_boost_round,
        lgbm_params=selected_hp.lgbm_params,
        seed=seed,
        num_threads=num_threads,
        target_column=TargetName.Y_SEV60,
        feature_registry_version=registry.version,
        feature_registry_schema_hash=registry.schema_hash,
        experiment_name=DEFAULT_ABLATION_EXPERIMENT_NAME,
        selection_rationale=f"{hp_reason} {subset_reason}",
        registry=registry,
    )

    report = Step3SelectionStudyReport(
        hyperparam_outcomes=tuple(hp_outcomes),
        selected_hyperparam=selected_hp,
        hyperparam_selection_reason=hp_reason,
        feature_subset_outcomes=tuple(subset_outcomes),
        selected_feature_subset=selected_subset,
        feature_selection_reason=subset_reason,
        recommended_config=recommended,
        requires_new_registry_version=requires_new_reg,
        holdout_rows_accessed=0,
        total_elapsed_seconds=time.perf_counter() - t0,
    )

    if output_json_path is not None:
        _write_json_atomic(report.to_dict(), output_json_path)

    return report
