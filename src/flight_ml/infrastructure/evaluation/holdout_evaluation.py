"""One-shot blind Jan-Oct/2026 holdout evaluation & governance ledger (`M1-14`).

Measures the frozen ``models:/<model-name>@champion`` artifact exactly once over
the blind out-of-time ``Jan-Oct/2026`` holdout window while enforcing:

1. **Holdout Firewall & Zero Training Coupling:**
   - Loads both ``vra_clean.parquet`` and ``vra_scheduled.parquet`` holdout
     slices exclusively via :func:`load_holdout_for_final_evaluation` with
     explicit ``confirm_final_evaluation=True``.
   - Never imports ``load_holdout_split`` directly and never imports any
     training, calibration, rolling-origin, ablation, or threshold-tuning
     module.
2. **Unified Point-in-Time T-2 h Causality & Encoding Parity:**
   - Filters empirical history (``vra_clean``, ``vra_scheduled``, ``metar_br``)
     strictly to ``< HOLDOUT_END_UTC`` (excluding the audited ``2026-11-01``
     ``GLO 7756`` record) while preserving static reference tables
     (``aerodromes_br``, ``holidays_br``).
   - Computes all 77 features strictly through the single canonical entrypoint
     :func:`build_point_in_time_features`.
   - Scores features in memory-bounded chunks with vectorized Polars->float64
     encoding matching :class:`ServingCategoricalEncoder`, asserting exact
     runtime parity (``<= 1e-12``) against ``bundle.predict_batch_proba``.
3. **Comprehensive Aggregated Metrics & Cancellation Censoring:**
   - Reports overall (calibrated ``@champion`` and uncalibrated raw booster),
     monthly (``2026-01`` .. ``2026-10`` BRT), pre-registered 5-group origin
     airport breakdown, METAR-availability slices, hand-picked crisis replay
     days vs. non-replay days, calibration curves (quantile-10 and uniform-10),
     and read-only out-of-time evaluation of the frozen criticality thresholds
     (``config/decision_thresholds.json``).
   - Reports the cancellation censoring rate (``cancelled / scheduled``) plus
     exact sanitization-exclusion reconciliation right next to every slice.
4. **Two-Tier Re-Run & Blindness Governance:**
   - Inspects both the committed evaluation ledger
     (``docs/reports/holdout_evaluation_2026.json``) and local MLflow 3 SQLite
     (experiment runs and champion model-version tags) to flag repeat runs for
     the same champion version (``is_rerun=True``), block silent post-holdout
     feature/threshold mutations under an existing champion version, and attach
     a mandatory non-blind disclosure whenever a new version is evaluated after
     a prior holdout read.
5. **Zero Row-Level Data Persistence:**
   - Scores and aggregates entirely in memory; commits aggregated JSON/Markdown
     reports only (zero ``flight_key``s, flight numbers, or row-level outputs).
"""

from __future__ import annotations

import json
import logging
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

from common.logging import StructuredLogger
from flight_ml.domain import (
    BRT_UTC_OFFSET,
    CANCELLATION_RESOLUTION_BUFFER,
    CRITICALITY_ORDER,
    FEATURE_REGISTRY_V1,
    FLIGHT_KEY_COLUMN,
    HOLDOUT_END_UTC,
    HOLDOUT_START_UTC,
    LIVE_FEED_LAG,
    METAR_ASOF_TOLERANCE,
    RJ_METRO_ICAOS,
    SEVERE_DELAY_60_THRESHOLD_MIN,
    SP_METRO_ICAOS,
    TRAIN_START_UTC,
    FeatureRegistry,
    FeatureStep,
    HoldoutFirewallError,
    InvalidSnapshotError,
    SplitLeakageError,
    TargetName,
    VersionedThresholdPolicy,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import (
    AERODROMES_BR_FILENAME,
    HOLIDAYS_BR_FILENAME,
    METAR_BR_FILENAME,
    build_aerodrome_code_lookup,
)
from flight_ml.infrastructure.data.holdout_entrypoints import (
    load_holdout_for_final_evaluation,
)
from flight_ml.infrastructure.data.manifest import DEFAULT_MANIFEST_REL_PATH
from flight_ml.infrastructure.data.splits import load_development_splits
from flight_ml.infrastructure.data.vra_sanitizer import (
    VRA_CLEAN_FILENAME,
    VRA_SCHEDULED_FILENAME,
)
from flight_ml.infrastructure.evaluation.metrics import (
    DEFAULT_ECE_N_BINS,
    DEFAULT_PRECISION_AT_K_FRACTION,
    EvaluationMetricBundle,
    ThresholdOperatingPointMetrics,
    brier_skill_score,
    encode_brt_day_indices,
    evaluate_binary_predictions,
    evaluate_threshold_operating_point,
)
from flight_ml.infrastructure.features.point_in_time import (
    build_point_in_time_feature_index,
    build_point_in_time_features,
)
from flight_ml.infrastructure.ml.champion_bundle import (
    AtomicChampionBundle,
    ServingCategoricalEncoder,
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
from flight_ml.infrastructure.mlops.mlflow_tracking import (
    Mlflow3SqliteTracker,
    resolve_default_model_name,
    resolve_default_tracking_uri,
)
from flight_ml.infrastructure.mlops.model_registry import (
    CHAMPION_ALIAS,
    LoadedChampionArtifact,
    RegisteredModelVersionInfo,
    load_atomic_bundle_by_alias,
)

HOLDOUT_REPORT_SCHEMA_VERSION: int = 1
DEFAULT_HOLDOUT_EXPERIMENT_NAME: str = "m1-14-blind-holdout-evaluation"
DEFAULT_HOLDOUT_REPORT_REL_PATH: Path = Path("docs/reports/holdout_evaluation_2026.json")
DEFAULT_LAST_HOLDOUT_RUN_FILENAME: str = "last_holdout_evaluation_run.json"

DEFAULT_HOLDOUT_SCORING_CHUNK_SIZE: int = 100_000
DEFAULT_HOLDOUT_SCORING_THREADS: int = 4
DEFAULT_PARITY_SAMPLE_SIZE: int = 256
DEFAULT_PARITY_TOLERANCE: float = 1e-12

HOLDOUT_WINDOW_LABEL: str = "2026-01-01..2026-10-31 BRT"
HOLDOUT_MONTH_LABELS: tuple[str, ...] = (
    "2026-01",
    "2026-02",
    "2026-03",
    "2026-04",
    "2026-05",
    "2026-06",
    "2026-07",
    "2026-08",
    "2026-09",
    "2026-10",
)

# Pre-registered static origin airport group taxonomy (defined strictly from
# pre-2026 domain rules & OurAirports metadata; zero 2026 data used).
OTHER_MAJOR_HUB_ICAOS: frozenset[str] = frozenset({"SBCF", "SBBR", "SBRF", "SBSV", "SBPA", "SBCT"})
AIRPORT_GROUP_ORDER: tuple[str, ...] = (
    "sp_metro",
    "rj_metro",
    "other_major_hubs",
    "other_large_airports",
    "medium_and_small_regional",
)
AIRPORT_GROUP_LABELS: Mapping[str, str] = {
    "sp_metro": "SP Metro (SBGR/SBSP/SBKP)",
    "rj_metro": "RJ Metro (SBGL/SBRJ)",
    "other_major_hubs": "Other Major Hubs (SBCF/SBBR/SBRF/SBSV/SBPA/SBCT)",
    "other_large_airports": "Other Large Airports (OurAirports large_airport)",
    "medium_and_small_regional": "Medium & Small Regional Airports",
}
AIRPORT_GROUP_DESCRIPTIONS: Mapping[str, str] = {
    "sp_metro": ("Sao Paulo metropolitan multi-airport system (SBGR, SBSP, SBKP; SP_METRO_ICAOS)."),
    "rj_metro": ("Rio de Janeiro metropolitan multi-airport system (SBGL, SBRJ; RJ_METRO_ICAOS)."),
    "other_major_hubs": (
        "Top-6 non-SP/RJ Brazilian trunk connecting hubs (SBCF, SBBR, SBRF, SBSV, SBPA, SBCT)."
    ),
    "other_large_airports": (
        "Remaining Brazilian OurAirports large_airport aerodromes outside SP/RJ and top-6 hubs."
    ),
    "medium_and_small_regional": (
        "Brazilian OurAirports medium_airport, small_airport, and unmapped regional aerodromes."
    ),
}

# Hand-picked 2026 crisis replay windows from SCOPE.md Section 5.
HAND_PICKED_REPLAY_CRISIS_DATES: tuple[str, ...] = (
    "2026-04-09",
    "2026-06-24",
    "2026-06-25",
    "2026-06-26",
    "2026-09-26",
)
REPLAY_CRISIS_SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "scenario_id": "2026-04-09-app-sp-closure",
        "brt_dates": ["2026-04-09"],
        "title": "Sao Paulo airspace closure (APP-SP)",
    },
    {
        "scenario_id": "2026-06-24-to-26-sp-fog",
        "brt_dates": ["2026-06-24", "2026-06-25", "2026-06-26"],
        "title": "Severe fog at Viracopos (SBKP) and Congonhas (SBSP)",
    },
    {
        "scenario_id": "2026-09-26-sp-fog-sbcf-cascade",
        "brt_dates": ["2026-09-26"],
        "title": "Fog in SP with severe network cascade at Confins (SBCF)",
    },
)

REPLAY_CRISIS_DISCLAIMER: str = (
    "The three 2026 operational replay scenarios (2026-04-09 APP-SP airspace closure, "
    "2026-06-24 to 2026-06-26 severe fog at SBKP/SBSP, and 2026-09-26 SP fog with "
    "SBCF cascade) were hand-picked specifically as severe operational crises and do "
    "not represent average day-to-day performance across Jan-Oct/2026."
)

POST_HOLDOUT_CHANGE_GOVERNANCE_POLICY: str = (
    "Any change to the model, hyperparameters, feature registry, calibrator, or "
    "decision thresholds made after reading these Jan-Oct/2026 holdout results "
    "requires registering a new model and/or threshold policy version and publishing "
    "an explicit disclosure that the Jan-Oct/2026 holdout is no longer blind."
)

BLIND_STATUS_FIRST_EVAL: str = "blind_first_evaluation"
BLIND_STATUS_RERUN_SAME_VERSION: str = "rerun_same_champion_version"
BLIND_STATUS_NON_BLIND_NEW_VERSION: str = "non_blind_subsequent_version"

_MAX_MODEL_VERSION_TAG_LEN: int = 250

_MONTHLY_DISPERSION_KEYS: tuple[tuple[str, str], ...] = (
    ("roc_auc", "roc_auc"),
    ("pr_auc", "pr_auc"),
    ("pr_auc_lift", "pr_auc_lift"),
    ("log_loss", "log_loss"),
    ("brier", "brier"),
    ("bss_causal_prior", "bss_causal_prior"),
    ("bss_realized", "bss_realized"),
    ("ece_quantile_10", "ece_quantile_10"),
    ("ece_uniform_10", "ece_uniform_10"),
    ("precision_at_5pct_pooled", "precision_at_5pct_pooled"),
    ("precision_at_5pct_daily_mean", "precision_at_5pct_daily_mean"),
)

_EVAL_LOGGER = StructuredLogger(
    logging.getLogger("flight_disruption.ml_engine.holdout_evaluation"),
    service="ml-engine",
)


def _utc_lit(ts: datetime) -> pl.Expr:
    return pl.lit(ts, dtype=pl.Datetime("us", "UTC"))


def _write_json_atomic(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, path)


def _stable_sigmoid(raw_scores: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Compute numerically stable logistic sigmoid ``1 / (1 + exp(-s))`` in ``[0, 1]``."""
    out = np.empty_like(raw_scores, dtype=np.float64)
    non_neg = raw_scores >= 0.0
    out[non_neg] = 1.0 / (1.0 + np.exp(-raw_scores[non_neg]))
    exp_neg = np.exp(raw_scores[~non_neg])
    out[~non_neg] = exp_neg / (1.0 + exp_neg)
    return np.clip(out, 0.0, 1.0)


@dataclass(frozen=True)
class CensoringSummary:
    """Exact cancellation censoring and sanitization exclusion accounting for one slice."""

    scheduled_flights: int
    cancelled_flights: int
    cancellation_censoring_rate: float
    operated_scheduled_flights: int
    clean_evaluated_flights: int
    operated_sanitization_excluded_flights: int
    total_censored_or_excluded_rate: float

    def __post_init__(self) -> None:
        if (
            self.scheduled_flights < 0
            or self.cancelled_flights < 0
            or self.operated_scheduled_flights < 0
            or self.clean_evaluated_flights < 0
        ):
            raise ValueError("CensoringSummary flight counts must be non-negative.")
        if self.cancelled_flights + self.operated_scheduled_flights != self.scheduled_flights:
            raise ValueError(
                "CensoringSummary invariant violated: cancelled_flights + "
                "operated_scheduled_flights != scheduled_flights."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize censoring summary to a deterministic JSON-compatible dict."""
        return {
            "cancellation_censoring_rate": self.cancellation_censoring_rate,
            "cancelled_flights": self.cancelled_flights,
            "clean_evaluated_flights": self.clean_evaluated_flights,
            "operated_sanitization_excluded_flights": self.operated_sanitization_excluded_flights,
            "operated_scheduled_flights": self.operated_scheduled_flights,
            "scheduled_flights": self.scheduled_flights,
            "total_censored_or_excluded_rate": self.total_censored_or_excluded_rate,
        }


def compute_censoring_summary(
    *,
    scheduled_flights: int,
    cancelled_flights: int,
    clean_evaluated_flights: int,
) -> CensoringSummary:
    """Compute exact cancellation censoring rate and sanitization-exclusion breakdown."""
    if scheduled_flights < 0 or cancelled_flights < 0 or clean_evaluated_flights < 0:
        raise ValueError(
            "Flight counts must be non-negative; got "
            f"scheduled={scheduled_flights}, cancelled={cancelled_flights}, "
            f"clean={clean_evaluated_flights}."
        )
    if cancelled_flights > scheduled_flights:
        raise ValueError(
            f"cancelled_flights ({cancelled_flights}) cannot exceed "
            f"scheduled_flights ({scheduled_flights})."
        )
    operated_scheduled = scheduled_flights - cancelled_flights
    operated_excluded = max(0, operated_scheduled - clean_evaluated_flights)
    cancel_rate = (
        float(cancelled_flights) / float(scheduled_flights) if scheduled_flights > 0 else 0.0
    )
    total_excl_rate = (
        float(max(0, scheduled_flights - clean_evaluated_flights)) / float(scheduled_flights)
        if scheduled_flights > 0
        else 0.0
    )
    return CensoringSummary(
        scheduled_flights=scheduled_flights,
        cancelled_flights=cancelled_flights,
        cancellation_censoring_rate=cancel_rate,
        operated_scheduled_flights=operated_scheduled,
        clean_evaluated_flights=clean_evaluated_flights,
        operated_sanitization_excluded_flights=operated_excluded,
        total_censored_or_excluded_rate=total_excl_rate,
    )


@dataclass(frozen=True)
class HoldoutSliceEvaluation:
    """Aggregated evaluation metrics, calibration curves, and censoring rate for one slice."""

    slice_id: str
    slice_label: str
    description: str
    row_count: int
    positive_count: int
    prevalence: float | None
    censoring: CensoringSummary
    metar_missing_count: int
    metar_missing_rate: float
    metrics: EvaluationMetricBundle | None
    bss_cal_2025_prior: float | None
    metrics_unavailable_reason: str | None = None

    def to_dict(self, *, include_calibration_curves: bool = True) -> dict[str, Any]:
        """Serialize slice evaluation to strictly aggregated JSON (zero row-level data)."""
        metrics_payload = (
            self.metrics.to_dict(include_calibration_curves=include_calibration_curves)
            if self.metrics is not None
            else None
        )
        return {
            "bss_cal_2025_prior": self.bss_cal_2025_prior,
            "censoring": self.censoring.to_dict(),
            "description": self.description,
            "metar_missing_count": self.metar_missing_count,
            "metar_missing_rate": self.metar_missing_rate,
            "metrics": metrics_payload,
            "metrics_unavailable_reason": self.metrics_unavailable_reason,
            "positive_count": self.positive_count,
            "prevalence": self.prevalence,
            "row_count": self.row_count,
            "slice_id": self.slice_id,
            "slice_label": self.slice_label,
        }


@dataclass(frozen=True)
class EvaluationHistoryEntry:
    """Single immutable audit entry in the holdout evaluation ledger."""

    champion_model_name: str
    champion_version: str
    champion_run_id: str | None
    evaluated_at_utc: str
    run_sequence_for_version: int
    is_rerun: bool
    holdout_blind_status: str
    is_holdout_still_blind: bool
    data_manifest_sha256: str
    feature_registry_version: str
    feature_registry_schema_hash: str
    threshold_policy_version: str
    threshold_policy_sha256: str
    mlflow_run_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize history entry to a deterministic JSON-compatible dictionary."""
        return {
            "champion_model_name": self.champion_model_name,
            "champion_run_id": self.champion_run_id,
            "champion_version": self.champion_version,
            "data_manifest_sha256": self.data_manifest_sha256,
            "evaluated_at_utc": self.evaluated_at_utc,
            "feature_registry_schema_hash": self.feature_registry_schema_hash,
            "feature_registry_version": self.feature_registry_version,
            "holdout_blind_status": self.holdout_blind_status,
            "is_holdout_still_blind": self.is_holdout_still_blind,
            "is_rerun": self.is_rerun,
            "mlflow_run_id": self.mlflow_run_id,
            "run_sequence_for_version": self.run_sequence_for_version,
            "threshold_policy_sha256": self.threshold_policy_sha256,
            "threshold_policy_version": self.threshold_policy_version,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> EvaluationHistoryEntry:
        """Deserialize a ledger history entry from JSON."""
        raw_champ_run = payload.get("champion_run_id")
        raw_mlflow_run = payload.get("mlflow_run_id")
        return cls(
            champion_model_name=str(payload["champion_model_name"]),
            champion_version=str(payload["champion_version"]),
            champion_run_id=str(raw_champ_run) if raw_champ_run is not None else None,
            evaluated_at_utc=str(payload["evaluated_at_utc"]),
            run_sequence_for_version=int(payload.get("run_sequence_for_version", 1)),
            is_rerun=bool(payload.get("is_rerun", False)),
            holdout_blind_status=str(payload.get("holdout_blind_status", BLIND_STATUS_FIRST_EVAL)),
            is_holdout_still_blind=bool(payload.get("is_holdout_still_blind", False)),
            data_manifest_sha256=str(payload.get("data_manifest_sha256", "")),
            feature_registry_version=str(payload.get("feature_registry_version", "")),
            feature_registry_schema_hash=str(payload.get("feature_registry_schema_hash", "")),
            threshold_policy_version=str(payload.get("threshold_policy_version", "")),
            threshold_policy_sha256=str(payload.get("threshold_policy_sha256", "")),
            mlflow_run_id=str(raw_mlflow_run) if raw_mlflow_run is not None else None,
        )


@dataclass(frozen=True)
class HoldoutRunGovernance:
    """Complete provenance, manifest hashes, re-run state, and blindness disclosure."""

    champion_model_name: str
    champion_version: str
    champion_run_id: str | None
    champion_model_uri: str
    champion_calibrator_method: str
    champion_feature_registry_version: str
    champion_feature_registry_schema_hash: str
    champion_model_config_id: str
    threshold_policy_version: str
    threshold_policy_sha256: str
    evaluated_at_utc: str
    first_evaluated_at_utc: str
    run_sequence_for_version: int
    is_rerun: bool
    rerun_count: int
    prior_same_version_timestamps_utc: tuple[str, ...]
    prior_evaluated_versions: tuple[str, ...]
    holdout_blind_status: str
    is_holdout_still_blind: bool
    blindness_disclosure: str
    post_change_governance_policy: str
    replay_crisis_disclaimer: str
    manifest_hashes: dict[str, Any]
    git_commit: str
    git_dirty: str
    encoding_parity_sample_count: int
    encoding_parity_max_abs_diff: float
    mlflow_experiment_name: str | None = None
    mlflow_run_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize governance metadata to a deterministic JSON-compatible dict."""
        return {
            "blindness_disclosure": self.blindness_disclosure,
            "champion_calibrator_method": self.champion_calibrator_method,
            "champion_feature_registry_schema_hash": self.champion_feature_registry_schema_hash,
            "champion_feature_registry_version": self.champion_feature_registry_version,
            "champion_model_config_id": self.champion_model_config_id,
            "champion_model_name": self.champion_model_name,
            "champion_model_uri": self.champion_model_uri,
            "champion_run_id": self.champion_run_id,
            "champion_version": self.champion_version,
            "encoding_parity_max_abs_diff": self.encoding_parity_max_abs_diff,
            "encoding_parity_sample_count": self.encoding_parity_sample_count,
            "evaluated_at_utc": self.evaluated_at_utc,
            "first_evaluated_at_utc": self.first_evaluated_at_utc,
            "git_commit": self.git_commit,
            "git_dirty": self.git_dirty,
            "holdout_blind_status": self.holdout_blind_status,
            "is_holdout_still_blind": self.is_holdout_still_blind,
            "is_rerun": self.is_rerun,
            "manifest_hashes": self.manifest_hashes,
            "mlflow_experiment_name": self.mlflow_experiment_name,
            "mlflow_run_id": self.mlflow_run_id,
            "post_change_governance_policy": self.post_change_governance_policy,
            "prior_evaluated_versions": list(self.prior_evaluated_versions),
            "prior_same_version_timestamps_utc": list(self.prior_same_version_timestamps_utc),
            "replay_crisis_disclaimer": self.replay_crisis_disclaimer,
            "rerun_count": self.rerun_count,
            "run_sequence_for_version": self.run_sequence_for_version,
            "threshold_policy_sha256": self.threshold_policy_sha256,
            "threshold_policy_version": self.threshold_policy_version,
        }


@dataclass(frozen=True)
class HoldoutEvaluationReport:
    """Complete aggregated blind Jan-Oct/2026 holdout evaluation report (zero row-level data)."""

    schema_version: int
    target_column: str
    holdout_window: str
    holdout_start_utc: str
    holdout_end_utc: str
    bss_references: dict[str, float]
    governance: HoldoutRunGovernance
    overall_calibrated: HoldoutSliceEvaluation
    overall_raw_uncalibrated: HoldoutSliceEvaluation
    monthly: tuple[HoldoutSliceEvaluation, ...]
    monthly_dispersion: dict[str, dict[str, float]]
    airport_groups: tuple[HoldoutSliceEvaluation, ...]
    metar_availability_slices: tuple[HoldoutSliceEvaluation, ...]
    replay_crisis_comparison: dict[str, Any]
    frozen_threshold_evaluation: dict[str, Any]
    evaluation_history: tuple[EvaluationHistoryEntry, ...]

    def with_mlflow_run(
        self,
        *,
        experiment_name: str,
        run_id: str,
    ) -> HoldoutEvaluationReport:
        """Return a copy stamped with the finalized MLflow experiment and run ID."""
        updated_gov = HoldoutRunGovernance(
            champion_model_name=self.governance.champion_model_name,
            champion_version=self.governance.champion_version,
            champion_run_id=self.governance.champion_run_id,
            champion_model_uri=self.governance.champion_model_uri,
            champion_calibrator_method=self.governance.champion_calibrator_method,
            champion_feature_registry_version=self.governance.champion_feature_registry_version,
            champion_feature_registry_schema_hash=(
                self.governance.champion_feature_registry_schema_hash
            ),
            champion_model_config_id=self.governance.champion_model_config_id,
            threshold_policy_version=self.governance.threshold_policy_version,
            threshold_policy_sha256=self.governance.threshold_policy_sha256,
            evaluated_at_utc=self.governance.evaluated_at_utc,
            first_evaluated_at_utc=self.governance.first_evaluated_at_utc,
            run_sequence_for_version=self.governance.run_sequence_for_version,
            is_rerun=self.governance.is_rerun,
            rerun_count=self.governance.rerun_count,
            prior_same_version_timestamps_utc=self.governance.prior_same_version_timestamps_utc,
            prior_evaluated_versions=self.governance.prior_evaluated_versions,
            holdout_blind_status=self.governance.holdout_blind_status,
            is_holdout_still_blind=self.governance.is_holdout_still_blind,
            blindness_disclosure=self.governance.blindness_disclosure,
            post_change_governance_policy=self.governance.post_change_governance_policy,
            replay_crisis_disclaimer=self.governance.replay_crisis_disclaimer,
            manifest_hashes=self.governance.manifest_hashes,
            git_commit=self.governance.git_commit,
            git_dirty=self.governance.git_dirty,
            encoding_parity_sample_count=self.governance.encoding_parity_sample_count,
            encoding_parity_max_abs_diff=self.governance.encoding_parity_max_abs_diff,
            mlflow_experiment_name=experiment_name,
            mlflow_run_id=run_id,
        )
        updated_history = list(self.evaluation_history)
        if updated_history:
            last = updated_history[-1]
            updated_history[-1] = EvaluationHistoryEntry(
                champion_model_name=last.champion_model_name,
                champion_version=last.champion_version,
                champion_run_id=last.champion_run_id,
                evaluated_at_utc=last.evaluated_at_utc,
                run_sequence_for_version=last.run_sequence_for_version,
                is_rerun=last.is_rerun,
                holdout_blind_status=last.holdout_blind_status,
                is_holdout_still_blind=last.is_holdout_still_blind,
                data_manifest_sha256=last.data_manifest_sha256,
                feature_registry_version=last.feature_registry_version,
                feature_registry_schema_hash=last.feature_registry_schema_hash,
                threshold_policy_version=last.threshold_policy_version,
                threshold_policy_sha256=last.threshold_policy_sha256,
                mlflow_run_id=run_id,
            )
        return HoldoutEvaluationReport(
            schema_version=self.schema_version,
            target_column=self.target_column,
            holdout_window=self.holdout_window,
            holdout_start_utc=self.holdout_start_utc,
            holdout_end_utc=self.holdout_end_utc,
            bss_references=dict(self.bss_references),
            governance=updated_gov,
            overall_calibrated=self.overall_calibrated,
            overall_raw_uncalibrated=self.overall_raw_uncalibrated,
            monthly=self.monthly,
            monthly_dispersion=self.monthly_dispersion,
            airport_groups=self.airport_groups,
            metar_availability_slices=self.metar_availability_slices,
            replay_crisis_comparison=self.replay_crisis_comparison,
            frozen_threshold_evaluation=self.frozen_threshold_evaluation,
            evaluation_history=tuple(updated_history),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete aggregated holdout report (zero row-level data)."""
        return {
            "airport_groups": [
                g.to_dict(include_calibration_curves=True) for g in self.airport_groups
            ],
            "bss_references": dict(sorted(self.bss_references.items())),
            "evaluation_history": [entry.to_dict() for entry in self.evaluation_history],
            "frozen_threshold_evaluation": self.frozen_threshold_evaluation,
            "governance": self.governance.to_dict(),
            "holdout_end_utc": self.holdout_end_utc,
            "holdout_start_utc": self.holdout_start_utc,
            "holdout_window": self.holdout_window,
            "metar_availability_slices": [
                s.to_dict(include_calibration_curves=True) for s in self.metar_availability_slices
            ],
            "monthly": [m.to_dict(include_calibration_curves=True) for m in self.monthly],
            "monthly_dispersion": self.monthly_dispersion,
            "overall_calibrated": self.overall_calibrated.to_dict(include_calibration_curves=True),
            "overall_raw_uncalibrated": self.overall_raw_uncalibrated.to_dict(
                include_calibration_curves=True
            ),
            "replay_crisis_comparison": self.replay_crisis_comparison,
            "schema_version": self.schema_version,
            "target_column": self.target_column,
        }

    def format_text(self) -> str:
        """Render a concise human-readable terminal summary of the blind holdout evaluation."""
        gov = self.governance
        ov = self.overall_calibrated
        ov_raw = self.overall_raw_uncalibrated
        assert ov.metrics is not None
        assert ov_raw.metrics is not None

        lines: list[str] = []
        if gov.is_rerun:
            lines.extend(
                [
                    "!" * 78,
                    (
                        f"WARNING [RE-RUN DETECTED]: Champion {gov.champion_model_name} "
                        f"v{gov.champion_version} was ALREADY evaluated on the blind holdout "
                        f"(run #{gov.run_sequence_for_version}; prior_runs={gov.rerun_count}; "
                        f"first_evaluated_at_utc={gov.first_evaluated_at_utc})."
                    ),
                    "!" * 78,
                ]
            )
        elif not gov.is_holdout_still_blind:
            lines.extend(
                [
                    "!" * 78,
                    f"DISCLOSURE [NON-BLIND HOLDOUT]: {gov.blindness_disclosure}",
                    "!" * 78,
                ]
            )

        lines.extend(
            [
                f"=== M1-14 Blind Holdout Evaluation ({self.holdout_window}) ===",
                (
                    f"Champion:        {gov.champion_model_uri} -> v{gov.champion_version} "
                    f"(config={gov.champion_model_config_id}, "
                    f"calibrator={gov.champion_calibrator_method}, "
                    f"registry={gov.champion_feature_registry_version})"
                ),
                (
                    f"Evaluated at:    {gov.evaluated_at_utc} "
                    f"(status={gov.holdout_blind_status}, is_rerun={gov.is_rerun})"
                ),
                (
                    f"Manifest SHA256: {gov.manifest_hashes['manifest_sha256']} "
                    f"(matches_champion={gov.manifest_hashes['matches_champion_manifest']})"
                ),
                (
                    f"Encoding parity: max_abs_diff={gov.encoding_parity_max_abs_diff:.3e} "
                    f"(sample={gov.encoding_parity_sample_count})"
                ),
                "",
                "--- Overall Jan-Oct/2026 Performance & Cancellation Censoring ---",
                (
                    f"  Scheduled flights:   {ov.censoring.scheduled_flights:>10,} | "
                    f"Cancelled: {ov.censoring.cancelled_flights:>8,} "
                    f"({ov.censoring.cancellation_censoring_rate:.4%} censoring rate)"
                ),
                (
                    f"  Clean evaluated:     {ov.row_count:>10,} | "
                    f"y_sev60 positives: {ov.positive_count:>7,} "
                    f"({(ov.prevalence or 0.0):.4%}) | "
                    f"Sanitization excl.: {ov.censoring.operated_sanitization_excluded_flights:,}"
                ),
                (
                    f"  Calibrated (@champ): ROC-AUC={ov.metrics.roc_auc:.4f} | "
                    f"PR-AUC={ov.metrics.pr_auc:.4f} ({ov.metrics.pr_auc_lift:.2f}x) | "
                    f"LogLoss={ov.metrics.log_loss:.5f} | Brier={ov.metrics.brier:.5f}"
                ),
                (
                    f"                       BSS(train_prior)={ov.metrics.bss_causal_prior:+.4f} | "
                    f"BSS(cal25)={(ov.bss_cal_2025_prior or 0.0):+.4f} | "
                    f"BSS(realized)={ov.metrics.bss_realized:+.4f}"
                ),
                (
                    f"                       ECE(Q10)={ov.metrics.ece_quantile_10:.5f} | "
                    f"ECE(U10)={ov.metrics.ece_uniform_10:.5f} | "
                    f"P@5%(pooled)={ov.metrics.precision_at_5pct_pooled:.2%} | "
                    f"P@5%(daily)={ov.metrics.daily_precision.unweighted_mean:.2%}"
                ),
                (
                    f"  Raw (uncalibrated):  ROC-AUC={ov_raw.metrics.roc_auc:.4f} | "
                    f"PR-AUC={ov_raw.metrics.pr_auc:.4f} | "
                    f"Brier={ov_raw.metrics.brier:.5f} | "
                    f"ECE(Q10)={ov_raw.metrics.ece_quantile_10:.5f} | "
                    f"ECE(U10)={ov_raw.metrics.ece_uniform_10:.5f}"
                ),
                "",
                "--- Monthly Breakdown (BRT) ---",
                (
                    f"  {'Month':<8} {'Clean':>8} {'Prev%':>6} {'Cancel%':>8} "
                    f"{'ROC':>6} {'PR':>6} {'Brier':>7} {'BSS(p)':>8} "
                    f"{'ECE_Q':>7} {'P@5%(p)':>8}"
                ),
            ]
        )
        for m in self.monthly:
            if m.metrics is not None:
                lines.append(
                    f"  {m.slice_id:<8} {m.row_count:>8,} {(m.prevalence or 0.0) * 100:>5.2f}% "
                    f"{m.censoring.cancellation_censoring_rate * 100:>7.2f}% "
                    f"{m.metrics.roc_auc:>6.4f} {m.metrics.pr_auc:>6.4f} "
                    f"{m.metrics.brier:>7.5f} {m.metrics.bss_causal_prior:>+8.4f} "
                    f"{m.metrics.ece_quantile_10:>7.5f} "
                    f"{m.metrics.precision_at_5pct_pooled * 100:>7.2f}%"
                )
            else:
                lines.append(
                    f"  {m.slice_id:<8} {m.row_count:>8,} "
                    f"{'n/a':>6} {m.censoring.cancellation_censoring_rate * 100:>7.2f}% "
                    f"(metrics unavailable: {m.metrics_unavailable_reason})"
                )

        lines.extend(
            [
                "",
                "--- Airport Group Breakdown (Canonical Origin) ---",
                (
                    f"  {'Group':<26} {'Clean':>8} {'Prev%':>6} {'Cancel%':>8} "
                    f"{'METARm%':>8} {'ROC':>6} {'PR':>6} {'ECE_Q':>7} {'P@5%(p)':>8}"
                ),
            ]
        )
        for g in self.airport_groups:
            if g.metrics is not None:
                lines.append(
                    f"  {g.slice_id:<26} {g.row_count:>8,} {(g.prevalence or 0.0) * 100:>5.2f}% "
                    f"{g.censoring.cancellation_censoring_rate * 100:>7.2f}% "
                    f"{g.metar_missing_rate * 100:>7.2f}% "
                    f"{g.metrics.roc_auc:>6.4f} {g.metrics.pr_auc:>6.4f} "
                    f"{g.metrics.ece_quantile_10:>7.5f} "
                    f"{g.metrics.precision_at_5pct_pooled * 100:>7.2f}%"
                )
            else:
                lines.append(
                    f"  {g.slice_id:<26} {g.row_count:>8,} "
                    f"{'n/a':>6} {g.censoring.cancellation_censoring_rate * 100:>7.2f}% "
                    f"{g.metar_missing_rate * 100:>7.2f}% "
                    f"(metrics unavailable: {g.metrics_unavailable_reason})"
                )

        lines.extend(
            [
                "",
                f"Replay Crisis Note: {gov.replay_crisis_disclaimer}",
                f"Governance Policy:  {gov.post_change_governance_policy}",
            ]
        )
        return "\n".join(lines)


@dataclass(frozen=True)
class HoldoutEvaluationRunResult:
    """Result bundle returned by :func:`run_blind_holdout_evaluation_from_interim`."""

    report: HoldoutEvaluationReport
    elapsed_seconds: float
    report_path: Path | None
    last_run_path: Path | None

    def to_local_audit_dict(self) -> dict[str, Any]:
        """Serialize local git-ignored run audit metadata (zero row-level data)."""
        gov = self.report.governance
        ov = self.report.overall_calibrated
        assert ov.metrics is not None
        return {
            "champion_model_name": gov.champion_model_name,
            "champion_run_id": gov.champion_run_id,
            "champion_version": gov.champion_version,
            "clean_evaluated_flights": ov.row_count,
            "data_manifest_sha256": gov.manifest_hashes["manifest_sha256"],
            "elapsed_seconds": self.elapsed_seconds,
            "evaluated_at_utc": gov.evaluated_at_utc,
            "holdout_blind_status": gov.holdout_blind_status,
            "is_holdout_still_blind": gov.is_holdout_still_blind,
            "is_rerun": gov.is_rerun,
            "mlflow_experiment_name": gov.mlflow_experiment_name,
            "mlflow_run_id": gov.mlflow_run_id,
            "overall_summary": {
                "brier": ov.metrics.brier,
                "bss_causal_prior": ov.metrics.bss_causal_prior,
                "cancellation_censoring_rate": ov.censoring.cancellation_censoring_rate,
                "ece_quantile_10": ov.metrics.ece_quantile_10,
                "ece_uniform_10": ov.metrics.ece_uniform_10,
                "pr_auc": ov.metrics.pr_auc,
                "precision_at_5pct_pooled": ov.metrics.precision_at_5pct_pooled,
                "roc_auc": ov.metrics.roc_auc,
            },
            "report_path": str(self.report_path) if self.report_path is not None else None,
            "rerun_count": gov.rerun_count,
            "scheduled_flights": ov.censoring.scheduled_flights,
            "threshold_policy_sha256": gov.threshold_policy_sha256,
            "threshold_policy_version": gov.threshold_policy_version,
        }


def classify_origin_airport_group(
    canonical_icao: str,
    airport_type: str | None,
) -> str:
    """Map one canonical Brazilian origin ICAO + OurAirports type to its pre-registered group."""
    code = canonical_icao.strip().upper()
    if code in SP_METRO_ICAOS:
        return "sp_metro"
    if code in RJ_METRO_ICAOS:
        return "rj_metro"
    if code in OTHER_MAJOR_HUB_ICAOS:
        return "other_major_hubs"
    if airport_type is not None and airport_type.strip().lower() == "large_airport":
        return "other_large_airports"
    return "medium_and_small_regional"


def build_origin_airport_group_lookup(aerodromes_df: pl.DataFrame) -> dict[str, str]:
    """Build deterministic origin-code -> airport-group lookup from ``aerodromes_br``."""
    required = ("canonical_icao", "airport_type")
    missing = [c for c in required if c not in aerodromes_df.columns]
    if missing:
        raise ValueError(f"aerodromes_df missing required column(s): {', '.join(missing)}")

    code_lookup = build_aerodrome_code_lookup(aerodromes_df)
    sort_cols = [c for c in ("canonical_icao", "ident", "airport_id") if c in aerodromes_df.columns]
    unique_aero = (
        aerodromes_df.sort(sort_cols, nulls_last=True)
        .unique(subset=["canonical_icao"], keep="first", maintain_order=True)
        .select(["canonical_icao", "airport_type"])
    )
    canonical_to_type: dict[str, str | None] = {
        str(row["canonical_icao"]).strip().upper(): (
            str(row["airport_type"]) if row["airport_type"] is not None else None
        )
        for row in unique_aero.iter_rows(named=True)
    }

    code_to_group: dict[str, str] = {}
    for canonical, aero_type in canonical_to_type.items():
        code_to_group[canonical] = classify_origin_airport_group(canonical, aero_type)
    for raw_code, match in code_lookup.items():
        canonical = match.canonical_icao.strip().upper()
        aero_type = canonical_to_type.get(canonical)
        code_to_group[raw_code.strip().upper()] = classify_origin_airport_group(
            canonical, aero_type
        )
    return code_to_group


def assign_origin_airport_groups(
    origin_series: pl.Series,
    code_to_group: Mapping[str, str],
) -> npt.NDArray[np.str_]:
    """Vectorized origin-ICAO -> airport-group assignment matching pre-registered taxonomy."""
    normalized = origin_series.cast(pl.String).str.strip_chars().str.to_uppercase()
    mapping_dict = dict(code_to_group)
    # Unknown codes outside OurAirports still honor static SP/RJ/major-hub ICAOs
    # before falling back to medium_and_small_regional.
    for code in SP_METRO_ICAOS:
        mapping_dict.setdefault(code, "sp_metro")
    for code in RJ_METRO_ICAOS:
        mapping_dict.setdefault(code, "rj_metro")
    for code in OTHER_MAJOR_HUB_ICAOS:
        mapping_dict.setdefault(code, "other_major_hubs")

    mapped = normalized.replace_strict(
        mapping_dict,
        default="medium_and_small_regional",
        return_dtype=pl.String,
    )
    return np.asarray(mapped.to_list(), dtype=np.str_)


def encode_polars_features_for_bundle(
    features_df: pl.DataFrame,
    encoder: ServingCategoricalEncoder,
) -> npt.NDArray[np.float64]:
    """Vectorized Polars->float64 encoding matching :class:`ServingCategoricalEncoder`."""
    n_rows = features_df.height
    n_features = len(encoder.feature_columns)
    matrix = np.empty((n_rows, n_features), dtype=np.float64)
    cat_set = frozenset(encoder.categorical_columns)

    for col_idx, col_name in enumerate(encoder.feature_columns):
        if col_name not in features_df.columns:
            raise KeyError(f"Feature matrix is missing required column {col_name!r}.")
        if col_name in cat_set:
            float_map = {
                token: float(code) for token, code in encoder.vocabularies[col_name].items()
            }
            if float_map:
                encoded = (
                    features_df.select(
                        pl.col(col_name)
                        .cast(pl.String)
                        .replace_strict(
                            float_map,
                            default=None,
                            return_dtype=pl.Float64,
                        )
                    )[col_name]
                    .fill_null(float("nan"))
                    .to_numpy()
                )
            else:
                encoded = np.full(n_rows, float("nan"), dtype=np.float64)
            matrix[:, col_idx] = encoded
        else:
            matrix[:, col_idx] = (
                features_df[col_name].cast(pl.Float64).fill_null(float("nan")).to_numpy()
            )
    return matrix


def score_holdout_features_chunked(
    features_df: pl.DataFrame,
    bundle: AtomicChampionBundle,
    *,
    chunk_size: int = DEFAULT_HOLDOUT_SCORING_CHUNK_SIZE,
    num_threads: int = DEFAULT_HOLDOUT_SCORING_THREADS,
    parity_sample_size: int = DEFAULT_PARITY_SAMPLE_SIZE,
    parity_tolerance: float = DEFAULT_PARITY_TOLERANCE,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64], int, float]:
    """Score ``features_df`` in memory-bounded chunks and verify serving-encoder parity.

    Returns:
        ``(raw_scores, raw_probs, calibrated_probs, parity_sample_count, parity_max_abs_diff)``.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive; got {chunk_size}.")
    if num_threads <= 0:
        raise ValueError(f"num_threads must be positive; got {num_threads}.")
    if features_df.height == 0:
        raise ValueError("Cannot score an empty holdout feature matrix.")

    n_rows = features_df.height
    raw_scores = np.empty(n_rows, dtype=np.float64)
    raw_probs = np.empty(n_rows, dtype=np.float64)
    cal_probs = np.empty(n_rows, dtype=np.float64)

    for offset in range(0, n_rows, chunk_size):
        length = min(chunk_size, n_rows - offset)
        chunk = features_df.slice(offset, length)
        x_chunk = encode_polars_features_for_bundle(chunk, bundle.encoder)
        chunk_raw = bundle.predict_raw_scores_from_encoded(x_chunk, num_threads=num_threads)
        chunk_cal = bundle.calibrator.predict_proba(chunk_raw)
        raw_scores[offset : offset + length] = chunk_raw
        raw_probs[offset : offset + length] = _stable_sigmoid(chunk_raw)
        cal_probs[offset : offset + length] = chunk_cal

    # Deterministic strided sample checking bit-level parity against ServingCategoricalEncoder.
    actual_sample = min(parity_sample_size, n_rows)
    if actual_sample > 0:
        sample_indices = np.linspace(0, n_rows - 1, num=actual_sample, dtype=np.int64)
        sample_indices = np.unique(sample_indices)
        actual_sample = int(sample_indices.size)
        sample_df = features_df.select(list(bundle.encoder.feature_columns))[
            sample_indices.tolist()
        ]
        sample_rows = sample_df.to_dicts()
        serving_probs = bundle.predict_batch_proba(sample_rows, num_threads=num_threads)
        max_abs_diff = float(np.max(np.abs(cal_probs[sample_indices] - serving_probs)))
        if not np.isfinite(max_abs_diff) or max_abs_diff > parity_tolerance:
            raise RuntimeError(
                f"Holdout chunked encoding parity check failed: max_abs_diff={max_abs_diff:.3e} "
                f"exceeds tolerance={parity_tolerance:.3e}."
            )
    else:
        max_abs_diff = 0.0

    return raw_scores, raw_probs, cal_probs, actual_sample, max_abs_diff


def _evaluate_slice(
    *,
    slice_id: str,
    slice_label: str,
    description: str,
    y_true: npt.NDArray[np.int8],
    y_prob: npt.NDArray[np.float64],
    brt_dates: npt.NDArray[np.str_],
    flight_keys: npt.NDArray[np.str_],
    metar_missing: npt.NDArray[np.int8],
    scheduled_flights: int,
    cancelled_flights: int,
    causal_prior_prevalence: float,
    cal_2025_prevalence: float,
    require_both_classes: bool = False,
    top_fraction: float = DEFAULT_PRECISION_AT_K_FRACTION,
    ece_n_bins: int = DEFAULT_ECE_N_BINS,
) -> HoldoutSliceEvaluation:
    """Evaluate one holdout slice (overall, monthly, airport group, METAR, or crisis)."""
    n_rows = int(y_true.size)
    censoring = compute_censoring_summary(
        scheduled_flights=scheduled_flights,
        cancelled_flights=cancelled_flights,
        clean_evaluated_flights=n_rows,
    )
    metar_miss_count = int(np.sum(metar_missing == 1)) if n_rows > 0 else 0
    metar_miss_rate = float(metar_miss_count) / float(n_rows) if n_rows > 0 else 0.0

    if n_rows == 0:
        if require_both_classes:
            raise ValueError(f"Required holdout slice {slice_id!r} has 0 evaluated rows.")
        return HoldoutSliceEvaluation(
            slice_id=slice_id,
            slice_label=slice_label,
            description=description,
            row_count=0,
            positive_count=0,
            prevalence=None,
            censoring=censoring,
            metar_missing_count=0,
            metar_missing_rate=0.0,
            metrics=None,
            bss_cal_2025_prior=None,
            metrics_unavailable_reason="empty_slice",
        )

    n_pos = int(np.sum(y_true == 1))
    prevalence = float(n_pos) / float(n_rows)
    if n_pos == 0 or n_pos == n_rows:
        if require_both_classes:
            raise ValueError(
                f"Required holdout slice {slice_id!r} is single-class "
                f"(row_count={n_rows}, positive_count={n_pos})."
            )
        return HoldoutSliceEvaluation(
            slice_id=slice_id,
            slice_label=slice_label,
            description=description,
            row_count=n_rows,
            positive_count=n_pos,
            prevalence=prevalence,
            censoring=censoring,
            metar_missing_count=metar_miss_count,
            metar_missing_rate=metar_miss_rate,
            metrics=None,
            bss_cal_2025_prior=None,
            metrics_unavailable_reason=f"single_class_slice (n_pos={n_pos}, n_rows={n_rows})",
        )

    bundle_metrics = evaluate_binary_predictions(
        y_true,
        y_prob,
        causal_reference_prevalence=causal_prior_prevalence,
        brt_dates=brt_dates,
        tie_breaker_keys=flight_keys,
        top_fraction=top_fraction,
        ece_n_bins=ece_n_bins,
    )
    bss_cal_2025 = brier_skill_score(
        y_true,
        y_prob,
        reference_prevalence=cal_2025_prevalence,
    )
    return HoldoutSliceEvaluation(
        slice_id=slice_id,
        slice_label=slice_label,
        description=description,
        row_count=n_rows,
        positive_count=n_pos,
        prevalence=prevalence,
        censoring=censoring,
        metar_missing_count=metar_miss_count,
        metar_missing_rate=metar_miss_rate,
        metrics=bundle_metrics,
        bss_cal_2025_prior=bss_cal_2025,
        metrics_unavailable_reason=None,
    )


def _compute_monthly_dispersion(
    monthly_slices: Sequence[HoldoutSliceEvaluation],
) -> dict[str, dict[str, float]]:
    """Compute mean/std/min/max dispersion across monthly slices with valid metrics."""
    valid = [m for m in monthly_slices if m.metrics is not None]
    if not valid:
        return {}

    summary: dict[str, dict[str, float]] = {}
    for flat_key, out_name in _MONTHLY_DISPERSION_KEYS:
        vals = np.array(
            [m.metrics.to_flat_metrics()[flat_key] for m in valid if m.metrics is not None],
            dtype=np.float64,
        )
        summary[out_name] = {
            "max": float(np.max(vals)),
            "mean": float(np.mean(vals)),
            "min": float(np.min(vals)),
            "std": float(np.std(vals, ddof=0)),
        }

    cancel_vals = np.array(
        [m.censoring.cancellation_censoring_rate for m in valid],
        dtype=np.float64,
    )
    summary["cancellation_censoring_rate"] = {
        "max": float(np.max(cancel_vals)),
        "mean": float(np.mean(cancel_vals)),
        "min": float(np.min(cancel_vals)),
        "std": float(np.std(cancel_vals, ddof=0)),
    }
    return summary


def _load_existing_ledger_entries(report_path: Path | None) -> list[EvaluationHistoryEntry]:
    """Read prior evaluation ledger entries from an existing holdout report JSON if present."""
    if report_path is None or not report_path.is_file():
        return []
    try:
        raw = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Existing holdout report ledger {report_path} could not be parsed: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        return []

    entries: list[EvaluationHistoryEntry] = []
    raw_history = raw.get("evaluation_history")
    if isinstance(raw_history, list) and raw_history:
        for item in raw_history:
            if isinstance(item, Mapping):
                entries.append(EvaluationHistoryEntry.from_dict(item))
        return entries

    # Fallback if a legacy report has governance without evaluation_history.
    gov = raw.get("governance")
    if isinstance(gov, Mapping) and "champion_version" in gov and "evaluated_at_utc" in gov:
        manifest_obj = gov.get("manifest_hashes", {})
        manifest_sha = (
            str(manifest_obj.get("manifest_sha256", ""))
            if isinstance(manifest_obj, Mapping)
            else ""
        )
        entries.append(
            EvaluationHistoryEntry(
                champion_model_name=str(gov.get("champion_model_name", "")),
                champion_version=str(gov["champion_version"]),
                champion_run_id=(
                    str(gov["champion_run_id"]) if gov.get("champion_run_id") is not None else None
                ),
                evaluated_at_utc=str(gov["evaluated_at_utc"]),
                run_sequence_for_version=int(gov.get("run_sequence_for_version", 1)),
                is_rerun=bool(gov.get("is_rerun", False)),
                holdout_blind_status=str(gov.get("holdout_blind_status", BLIND_STATUS_FIRST_EVAL)),
                is_holdout_still_blind=bool(gov.get("is_holdout_still_blind", False)),
                data_manifest_sha256=manifest_sha,
                feature_registry_version=str(gov.get("champion_feature_registry_version", "")),
                feature_registry_schema_hash=str(
                    gov.get("champion_feature_registry_schema_hash", "")
                ),
                threshold_policy_version=str(gov.get("threshold_policy_version", "")),
                threshold_policy_sha256=str(gov.get("threshold_policy_sha256", "")),
                mlflow_run_id=(
                    str(gov["mlflow_run_id"]) if gov.get("mlflow_run_id") is not None else None
                ),
            )
        )
    return entries


def _load_mlflow_prior_entries(
    *,
    tracker: Mlflow3SqliteTracker | None,
    experiment_name: str,
    model_name: str,
    version_info: RegisteredModelVersionInfo,
) -> list[EvaluationHistoryEntry]:
    """Read prior holdout evaluation records from local MLflow 3 runs and model version tags."""
    entries: list[EvaluationHistoryEntry] = []
    seen_run_ids: set[str] = set()

    if tracker is not None:
        exp = tracker.client.get_experiment_by_name(experiment_name)
        if exp is not None and str(getattr(exp, "lifecycle_stage", "")) == "active":
            runs = tracker.client.search_runs(
                experiment_ids=[str(exp.experiment_id)],
                filter_string="attributes.status = 'FINISHED'",
            )
            for run in runs:
                tags = dict(getattr(run.data, "tags", {}) or {})
                if tags.get("holdout.model_name") != model_name:
                    continue
                champ_ver = tags.get("holdout.champion_version", "").strip()
                eval_ts = tags.get("holdout.evaluated_at_utc", "").strip()
                if not champ_ver or not eval_ts:
                    continue
                run_id = str(run.info.run_id)
                seen_run_ids.add(run_id)
                entries.append(
                    EvaluationHistoryEntry(
                        champion_model_name=model_name,
                        champion_version=champ_ver,
                        champion_run_id=tags.get("holdout.champion_run_id") or None,
                        evaluated_at_utc=eval_ts,
                        run_sequence_for_version=int(
                            tags.get("holdout.run_sequence_for_version", "1")
                        ),
                        is_rerun=tags.get("holdout.is_rerun", "false").lower() == "true",
                        holdout_blind_status=tags.get(
                            "holdout.blind_status", BLIND_STATUS_FIRST_EVAL
                        ),
                        is_holdout_still_blind=(
                            tags.get("holdout.is_still_blind", "false").lower() == "true"
                        ),
                        data_manifest_sha256=tags.get("lineage.data_manifest_sha256", ""),
                        feature_registry_version=tags.get("lineage.feature_registry_version", ""),
                        feature_registry_schema_hash=tags.get(
                            "lineage.feature_registry_schema_hash", ""
                        ),
                        threshold_policy_version=tags.get("holdout.threshold_policy_version", ""),
                        threshold_policy_sha256=tags.get("holdout.threshold_policy_sha256", ""),
                        mlflow_run_id=run_id,
                    )
                )

    # Also honor model-version tags directly in case an experiment was renamed.
    tag_eval_count_raw = version_info.tags.get("holdout.evaluated_count", "0").strip()
    tag_eval_count = int(tag_eval_count_raw) if tag_eval_count_raw.isdigit() else 0
    if tag_eval_count > 0:
        first_run_id = version_info.tags.get("holdout.first_run_id", "").strip() or None
        last_run_id = version_info.tags.get("holdout.last_run_id", "").strip() or None
        first_ts = version_info.tags.get("holdout.first_evaluated_at_utc", "").strip()
        last_ts = version_info.tags.get("holdout.last_evaluated_at_utc", "").strip() or first_ts
        if first_ts and (first_run_id is None or first_run_id not in seen_run_ids):
            entries.append(
                EvaluationHistoryEntry(
                    champion_model_name=model_name,
                    champion_version=version_info.version,
                    champion_run_id=version_info.run_id,
                    evaluated_at_utc=first_ts,
                    run_sequence_for_version=1,
                    is_rerun=False,
                    holdout_blind_status=version_info.tags.get(
                        "holdout.blind_status", BLIND_STATUS_FIRST_EVAL
                    ),
                    is_holdout_still_blind=False,
                    data_manifest_sha256=version_info.tags.get("holdout.data_manifest_sha256", ""),
                    feature_registry_version=version_info.tags.get(
                        "lineage.feature_registry_version", ""
                    ),
                    feature_registry_schema_hash=version_info.tags.get(
                        "lineage.feature_registry_schema_hash", ""
                    ),
                    threshold_policy_version=version_info.tags.get(
                        "holdout.threshold_policy_version", ""
                    ),
                    threshold_policy_sha256=version_info.tags.get(
                        "holdout.threshold_policy_sha256", ""
                    ),
                    mlflow_run_id=first_run_id,
                )
            )
        if (
            tag_eval_count > 1
            and last_ts
            and last_ts != first_ts
            and (last_run_id is None or last_run_id not in seen_run_ids)
        ):
            entries.append(
                EvaluationHistoryEntry(
                    champion_model_name=model_name,
                    champion_version=version_info.version,
                    champion_run_id=version_info.run_id,
                    evaluated_at_utc=last_ts,
                    run_sequence_for_version=tag_eval_count,
                    is_rerun=True,
                    holdout_blind_status=BLIND_STATUS_RERUN_SAME_VERSION,
                    is_holdout_still_blind=False,
                    data_manifest_sha256=version_info.tags.get("holdout.data_manifest_sha256", ""),
                    feature_registry_version=version_info.tags.get(
                        "lineage.feature_registry_version", ""
                    ),
                    feature_registry_schema_hash=version_info.tags.get(
                        "lineage.feature_registry_schema_hash", ""
                    ),
                    threshold_policy_version=version_info.tags.get(
                        "holdout.threshold_policy_version", ""
                    ),
                    threshold_policy_sha256=version_info.tags.get(
                        "holdout.threshold_policy_sha256", ""
                    ),
                    mlflow_run_id=last_run_id,
                )
            )

    return entries


def _merge_and_deduplicate_history(
    ledger_entries: Sequence[EvaluationHistoryEntry],
    mlflow_entries: Sequence[EvaluationHistoryEntry],
    *,
    model_name: str,
) -> tuple[EvaluationHistoryEntry, ...]:
    """Merge ledger and MLflow history entries without double-counting identical runs."""
    merged: list[EvaluationHistoryEntry] = []
    seen_run_ids: set[str] = set()
    seen_version_ts: set[tuple[str, str]] = set()

    for entry in (*ledger_entries, *mlflow_entries):
        if entry.champion_model_name and entry.champion_model_name != model_name:
            continue
        if entry.mlflow_run_id is not None and entry.mlflow_run_id in seen_run_ids:
            continue
        ver_ts_key = (entry.champion_version, entry.evaluated_at_utc)
        if ver_ts_key in seen_version_ts:
            continue
        if entry.mlflow_run_id is not None:
            seen_run_ids.add(entry.mlflow_run_id)
        seen_version_ts.add(ver_ts_key)
        merged.append(entry)

    merged.sort(key=lambda item: (item.evaluated_at_utc, item.champion_version))
    return tuple(merged)


def inspect_prior_holdout_evaluations(
    *,
    model_name: str,
    version_info: RegisteredModelVersionInfo,
    bundle: AtomicChampionBundle,
    threshold_policy: VersionedThresholdPolicy,
    existing_report_path: Path | None = None,
    tracker: Mlflow3SqliteTracker | None = None,
    experiment_name: str = DEFAULT_HOLDOUT_EXPERIMENT_NAME,
    evaluated_at_utc: str | None = None,
    fail_on_rerun: bool = False,
) -> tuple[
    bool,
    int,
    int,
    str,
    str,
    bool,
    str,
    tuple[str, ...],
    tuple[str, ...],
    tuple[EvaluationHistoryEntry, ...],
]:
    """Inspect ledger + MLflow history, enforce anti-mutation rules, and classify run status.

    Returns:
        ``(is_rerun, rerun_count, run_sequence_for_version, first_evaluated_at_utc,
        holdout_blind_status, is_holdout_still_blind, blindness_disclosure,
        prior_same_version_timestamps, prior_evaluated_versions, prior_history)``.

    Raises:
        HoldoutFirewallError: If a prior evaluation exists for the same
            ``champion_version`` with a mutated feature registry, champion run,
            or threshold policy (post-holdout changes require a new version),
            or if ``fail_on_rerun=True`` and a repeat run is detected.
    """
    now_ts = evaluated_at_utc or datetime.now(UTC).isoformat()
    ledger_entries = _load_existing_ledger_entries(existing_report_path)
    mlflow_entries = _load_mlflow_prior_entries(
        tracker=tracker,
        experiment_name=experiment_name,
        model_name=model_name,
        version_info=version_info,
    )
    prior_history = _merge_and_deduplicate_history(
        ledger_entries,
        mlflow_entries,
        model_name=model_name,
    )

    policy_sha = threshold_policy.canonical_sha256()
    same_version = [e for e in prior_history if e.champion_version == version_info.version]
    prior_versions = tuple(sorted({e.champion_version for e in prior_history}))
    prior_same_ts = tuple(e.evaluated_at_utc for e in same_version)

    # Anti-silent-mutation gate: changing model run, feature schema, or thresholds
    # after reading holdout results MUST produce a new version, never reuse the old one.
    for prev in same_version:
        if (
            prev.feature_registry_schema_hash
            and prev.feature_registry_schema_hash != bundle.metadata.feature_registry_schema_hash
        ):
            raise HoldoutFirewallError(
                f"Feature registry hash changed after holdout evaluation of champion "
                f"v{version_info.version} (prior={prev.feature_registry_schema_hash[:16]}..., "
                f"current={bundle.metadata.feature_registry_schema_hash[:16]}...). "
                "Any feature change after reading holdout results requires a new champion "
                "version and an explicit non-blind disclosure."
            )
        if prev.threshold_policy_sha256 and prev.threshold_policy_sha256 != policy_sha:
            raise HoldoutFirewallError(
                f"Decision threshold policy changed after holdout evaluation of champion "
                f"v{version_info.version} (prior_policy={prev.threshold_policy_version} "
                f"[{prev.threshold_policy_sha256[:16]}...], current="
                f"{threshold_policy.policy_version} [{policy_sha[:16]}...]). "
                "Any threshold change after reading holdout results requires a new champion "
                "version and an explicit non-blind disclosure."
            )
        if (
            prev.champion_run_id is not None
            and version_info.run_id is not None
            and prev.champion_run_id != version_info.run_id
        ):
            raise HoldoutFirewallError(
                f"Champion run_id changed under the same version v{version_info.version} "
                f"(prior={prev.champion_run_id}, current={version_info.run_id}). "
                "Register a new champion version with a non-blind disclosure."
            )

    if same_version:
        is_rerun = True
        rerun_count = len(same_version)
        run_seq = rerun_count + 1
        first_ts = prior_same_ts[0]
        blind_status = BLIND_STATUS_RERUN_SAME_VERSION
        is_blind = False
        disclosure = (
            f"RE-RUN DETECTED: Champion {model_name} v{version_info.version} was previously "
            f"evaluated on the Jan-Oct/2026 holdout ({rerun_count} prior run(s); first at "
            f"{first_ts}). This invocation is run #{run_seq} for v{version_info.version}; "
            "the holdout is no longer blind."
        )
        if fail_on_rerun:
            raise HoldoutFirewallError(disclosure)
    elif prior_history:
        is_rerun = False
        rerun_count = 0
        run_seq = 1
        first_ts = now_ts
        blind_status = BLIND_STATUS_NON_BLIND_NEW_VERSION
        is_blind = False
        prev_vers_label = ", ".join(f"v{v}" for v in prior_versions)
        disclosure = (
            f"NON-BLIND HOLDOUT DISCLOSURE: The Jan-Oct/2026 holdout was previously "
            f"evaluated on champion version(s) {prev_vers_label}. This first evaluation of "
            f"{model_name} v{version_info.version} is NOT blind and must be reported as a "
            "post-holdout iteration."
        )
    else:
        is_rerun = False
        rerun_count = 0
        run_seq = 1
        first_ts = now_ts
        blind_status = BLIND_STATUS_FIRST_EVAL
        is_blind = True
        disclosure = (
            f"FIRST BLIND EVALUATION: Frozen champion {model_name} v{version_info.version} "
            f"(with frozen threshold policy {threshold_policy.policy_version}) evaluated once "
            "on the untouched Jan-Oct/2026 blind holdout."
        )

    return (
        is_rerun,
        rerun_count,
        run_seq,
        first_ts,
        blind_status,
        is_blind,
        disclosure,
        prior_same_ts,
        prior_versions,
        prior_history,
    )


def _validate_champion_artifact_for_holdout(
    *,
    loaded_champion: LoadedChampionArtifact,
    data_manifest_lineage: DataManifestLineage,
    registry: FeatureRegistry,
    require_manifest_match: bool,
) -> bool:
    """Validate frozen champion schema, aliases-only state, zero-leakage tags, and manifest."""
    bundle = loaded_champion.bundle
    v_info = loaded_champion.version_info

    if v_info.current_stage != "None":
        raise ValueError(
            f"Champion {v_info.model_name} v{v_info.version} has non-None stage "
            f"{v_info.current_stage!r}; MLflow 3 aliases-only policy forbids stages."
        )

    schema_issues = bundle.validate_schema_compatibility(registry=registry)
    if schema_issues:
        raise ValueError(
            f"Champion {v_info.model_name} v{v_info.version} failed schema compatibility "
            f"against registry {registry.version}: {'; '.join(schema_issues)}"
        )

    if bundle.metadata.target_column != TargetName.Y_SEV60.value:
        raise ValueError(
            f"Blind holdout evaluation expects primary target {TargetName.Y_SEV60.value!r}; "
            f"champion v{v_info.version} targets {bundle.metadata.target_column!r}."
        )

    manifest_matches = data_manifest_lineage.manifest_sha256 == bundle.metadata.data_manifest_sha256
    if require_manifest_match and not manifest_matches:
        raise ValueError(
            f"data/manifest.json SHA-256 ({data_manifest_lineage.manifest_sha256}) does not "
            f"match frozen champion v{v_info.version}'s recorded lineage "
            f"({bundle.metadata.data_manifest_sha256})."
        )
    return manifest_matches


def _validate_holdout_and_dev_disjointness(
    *,
    dev_clean: pl.DataFrame,
    holdout_clean: pl.DataFrame,
    dev_sched: pl.DataFrame,
    holdout_sched: pl.DataFrame,
) -> None:
    """Fail-closed checks enforcing exact holdout window membership and zero overlap."""
    if holdout_clean.height == 0:
        raise InvalidSnapshotError(
            "Holdout clean VRA table is empty for Jan-Oct/2026; cannot evaluate."
        )
    if holdout_sched.height == 0:
        raise InvalidSnapshotError(
            "Holdout scheduled VRA table is empty for Jan-Oct/2026; cannot evaluate."
        )

    for label, df in (("holdout_clean", holdout_clean), ("holdout_scheduled", holdout_sched)):
        oob = int(
            df.filter(
                (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_START_UTC))
                | (pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_END_UTC))
            ).height
        )
        if oob > 0:
            raise SplitLeakageError(
                f"{label} contains {oob} row(s) outside [{HOLDOUT_START_UTC.isoformat()}, "
                f"{HOLDOUT_END_UTC.isoformat()})."
            )
        if df[FLIGHT_KEY_COLUMN].n_unique() != df.height:
            raise InvalidSnapshotError(
                f"{label} contains {df.height - df[FLIGHT_KEY_COLUMN].n_unique()} duplicate "
                f"{FLIGHT_KEY_COLUMN!r} row(s)."
            )

    clean_overlap = (
        dev_clean.select(FLIGHT_KEY_COLUMN)
        .join(holdout_clean.select(FLIGHT_KEY_COLUMN), on=FLIGHT_KEY_COLUMN, how="inner")
        .height
    )
    if clean_overlap > 0:
        raise SplitLeakageError(
            f"dev_clean and holdout_clean share {clean_overlap} duplicate flight_key(s)."
        )

    sched_overlap = (
        dev_sched.select(FLIGHT_KEY_COLUMN)
        .join(holdout_sched.select(FLIGHT_KEY_COLUMN), on=FLIGHT_KEY_COLUMN, how="inner")
        .height
    )
    if sched_overlap > 0:
        raise SplitLeakageError(
            f"dev_scheduled and holdout_scheduled share {sched_overlap} duplicate flight_key(s)."
        )


def evaluate_blind_holdout_frames(
    *,
    dev_clean: pl.DataFrame,
    holdout_clean: pl.DataFrame,
    dev_scheduled: pl.DataFrame,
    holdout_scheduled: pl.DataFrame,
    metar_df: pl.DataFrame,
    aerodromes_df: pl.DataFrame,
    holidays_df: pl.DataFrame,
    loaded_champion: LoadedChampionArtifact,
    threshold_policy: VersionedThresholdPolicy,
    data_manifest_lineage: DataManifestLineage,
    git_lineage: GitLineage,
    causal_prior_train_prevalence: float,
    cal_2025_prevalence: float,
    confirm_final_evaluation: bool = False,
    existing_report_path: Path | None = None,
    tracker: Mlflow3SqliteTracker | None = None,
    experiment_name: str = DEFAULT_HOLDOUT_EXPERIMENT_NAME,
    evaluated_at_utc: str | None = None,
    fail_on_rerun: bool = False,
    require_manifest_match: bool = True,
    chunk_size: int = DEFAULT_HOLDOUT_SCORING_CHUNK_SIZE,
    num_threads: int = DEFAULT_HOLDOUT_SCORING_THREADS,
    parity_sample_size: int = DEFAULT_PARITY_SAMPLE_SIZE,
    parity_tolerance: float = DEFAULT_PARITY_TOLERANCE,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
) -> HoldoutEvaluationReport:
    """Run causal T-2 h feature assembly and blind holdout scoring on validated tables."""
    if not isinstance(confirm_final_evaluation, bool) or not confirm_final_evaluation:
        raise HoldoutFirewallError(
            "Blind holdout evaluation requires explicit confirmation "
            "(confirm_final_evaluation=True)."
        )

    manifest_matches = _validate_champion_artifact_for_holdout(
        loaded_champion=loaded_champion,
        data_manifest_lineage=data_manifest_lineage,
        registry=registry,
        require_manifest_match=require_manifest_match,
    )
    bundle = loaded_champion.bundle
    v_info = loaded_champion.version_info

    eval_ts = evaluated_at_utc or datetime.now(UTC).isoformat()
    (
        is_rerun,
        rerun_count,
        run_seq,
        first_eval_ts,
        blind_status,
        is_blind,
        blindness_disclosure,
        prior_same_ts,
        prior_versions,
        prior_history,
    ) = inspect_prior_holdout_evaluations(
        model_name=v_info.model_name,
        version_info=v_info,
        bundle=bundle,
        threshold_policy=threshold_policy,
        existing_report_path=existing_report_path,
        tracker=tracker,
        experiment_name=experiment_name,
        evaluated_at_utc=eval_ts,
        fail_on_rerun=fail_on_rerun,
    )

    if is_rerun:
        _EVAL_LOGGER.warning(
            "holdout_evaluation_rerun_detected",
            champion_model_name=v_info.model_name,
            champion_version=v_info.version,
            run_sequence_for_version=run_seq,
            rerun_count=rerun_count,
            first_evaluated_at_utc=first_eval_ts,
            evaluated_at_utc=eval_ts,
        )
    elif not is_blind:
        _EVAL_LOGGER.warning(
            "holdout_evaluation_non_blind_version",
            champion_model_name=v_info.model_name,
            champion_version=v_info.version,
            prior_evaluated_versions=list(prior_versions),
            evaluated_at_utc=eval_ts,
        )

    _validate_holdout_and_dev_disjointness(
        dev_clean=dev_clean,
        holdout_clean=holdout_clean,
        dev_sched=dev_scheduled,
        holdout_sched=holdout_scheduled,
    )

    # Filter empirical METAR strictly below HOLDOUT_END_UTC so post-Oct/2026 observations
    # cannot enter the index; keep static aerodromes_br and holidays_br intact.
    metar_in_window = metar_df.filter(pl.col("valid_utc") < _utc_lit(HOLDOUT_END_UTC))
    history_clean = pl.concat([dev_clean, holdout_clean], how="vertical_relaxed")
    history_scheduled = pl.concat([dev_scheduled, holdout_scheduled], how="vertical_relaxed")

    # Sort holdout_clean deterministically by (dep_sched_utc, flight_key).
    holdout_clean_sorted = holdout_clean.sort(["dep_sched_utc", FLIGHT_KEY_COLUMN])

    # Single canonical point-in-time feature engine (identical to training & serving).
    feature_index = build_point_in_time_feature_index(
        history_clean=history_clean,
        history_scheduled=history_scheduled,
        metar_df=metar_in_window,
        aerodromes_df=aerodromes_df,
        holidays_df=holidays_df,
        registry=registry,
    )
    holdout_features = build_point_in_time_features(
        holdout_clean_sorted,
        index=feature_index,
        step=FeatureStep.STEP_3_WEATHER_METAR,
        history_lag=LIVE_FEED_LAG,
        min_cancel_buffer=CANCELLATION_RESOLUTION_BUFFER,
        metar_tolerance=METAR_ASOF_TOLERANCE,
        include_flight_key=True,
    )
    if holdout_features.height != holdout_clean_sorted.height or not holdout_features[
        FLIGHT_KEY_COLUMN
    ].equals(holdout_clean_sorted[FLIGHT_KEY_COLUMN]):
        raise InvalidSnapshotError(
            "Point-in-time holdout feature matrix failed exact flight_key alignment check."
        )

    # Score in memory-bounded chunks and assert runtime serving parity.
    _, raw_probs, cal_probs, parity_n, parity_diff = score_holdout_features_chunked(
        holdout_features,
        bundle,
        chunk_size=chunk_size,
        num_threads=num_threads,
        parity_sample_size=parity_sample_size,
        parity_tolerance=parity_tolerance,
    )

    # Derive ground-truth primary target y_sev60 strictly from domain threshold (> 60 min).
    y_true = (
        (
            holdout_clean_sorted["arr_delay_min"].cast(pl.Float64)
            > float(SEVERE_DELAY_60_THRESHOLD_MIN)
        )
        .cast(pl.Int8)
        .to_numpy()
        .astype(np.int8, copy=False)
    )
    flight_keys = np.asarray(holdout_clean_sorted[FLIGHT_KEY_COLUMN].to_list(), dtype=np.str_)
    metar_missing_arr = holdout_features["metar_missing"].to_numpy().astype(np.int8, copy=False)

    brt_offset_sec = int(BRT_UTC_OFFSET.total_seconds())
    clean_brt = holdout_clean_sorted.select(
        (pl.col("dep_sched_utc") + pl.duration(seconds=brt_offset_sec))
        .dt.strftime("%Y-%m-%d")
        .alias("dep_date_brt"),
        (pl.col("dep_sched_utc") + pl.duration(seconds=brt_offset_sec))
        .dt.strftime("%Y-%m")
        .alias("dep_month_brt"),
    )
    clean_dates = np.asarray(clean_brt["dep_date_brt"].to_list(), dtype=np.str_)
    clean_months = np.asarray(clean_brt["dep_month_brt"].to_list(), dtype=np.str_)

    sched_brt = holdout_scheduled.select(
        pl.col("origin_icao"),
        pl.col("is_cancelled").cast(pl.Boolean).alias("is_cancelled"),
        (pl.col("dep_sched_utc") + pl.duration(seconds=brt_offset_sec))
        .dt.strftime("%Y-%m-%d")
        .alias("dep_date_brt"),
        (pl.col("dep_sched_utc") + pl.duration(seconds=brt_offset_sec))
        .dt.strftime("%Y-%m")
        .alias("dep_month_brt"),
    )
    sched_dates = np.asarray(sched_brt["dep_date_brt"].to_list(), dtype=np.str_)
    sched_months = np.asarray(sched_brt["dep_month_brt"].to_list(), dtype=np.str_)
    sched_cancelled = sched_brt["is_cancelled"].to_numpy().astype(np.bool_, copy=False)

    # Canonical origin airport group assignment for both clean and scheduled holdout tables.
    group_lookup = build_origin_airport_group_lookup(aerodromes_df)
    clean_groups = assign_origin_airport_groups(holdout_clean_sorted["origin_icao"], group_lookup)
    sched_groups = assign_origin_airport_groups(sched_brt["origin_icao"], group_lookup)

    total_sched = int(sched_cancelled.size)
    total_cancelled = int(np.sum(sched_cancelled))

    # 1. Overall calibrated (@champion) and overall raw uncalibrated booster.
    overall_cal = _evaluate_slice(
        slice_id="overall_2026_calibrated",
        slice_label="Overall Jan-Oct/2026 (Calibrated @champion)",
        description=(
            f"All clean operated domestic flights in {HOLDOUT_WINDOW_LABEL} scored by "
            f"frozen {v_info.model_name} v{v_info.version} ({bundle.calibrator.method} calibrator)."
        ),
        y_true=y_true,
        y_prob=cal_probs,
        brt_dates=clean_dates,
        flight_keys=flight_keys,
        metar_missing=metar_missing_arr,
        scheduled_flights=total_sched,
        cancelled_flights=total_cancelled,
        causal_prior_prevalence=causal_prior_train_prevalence,
        cal_2025_prevalence=cal_2025_prevalence,
        require_both_classes=True,
    )
    overall_raw = _evaluate_slice(
        slice_id="overall_2026_raw_uncalibrated",
        slice_label="Overall Jan-Oct/2026 (Raw Uncalibrated Booster)",
        description=(
            "Diagnostic comparison using uncalibrated sigmoid(raw_score) from the same "
            f"frozen {v_info.model_name} v{v_info.version} booster."
        ),
        y_true=y_true,
        y_prob=raw_probs,
        brt_dates=clean_dates,
        flight_keys=flight_keys,
        metar_missing=metar_missing_arr,
        scheduled_flights=total_sched,
        cancelled_flights=total_cancelled,
        causal_prior_prevalence=causal_prior_train_prevalence,
        cal_2025_prevalence=cal_2025_prevalence,
        require_both_classes=True,
    )

    # 2. Monthly breakdown (2026-01 .. 2026-10 BRT, strictly by dep_sched_utc).
    observed_months = sorted(set(clean_months.tolist()) | set(sched_months.tolist()))
    unexpected_months = [m for m in observed_months if m not in HOLDOUT_MONTH_LABELS]
    if unexpected_months:
        raise SplitLeakageError(
            f"Holdout contains unexpected BRT month(s) outside 2026-01..2026-10: "
            f"{unexpected_months}."
        )

    monthly_list: list[HoldoutSliceEvaluation] = []
    for month_label in HOLDOUT_MONTH_LABELS:
        c_mask = clean_months == month_label
        s_mask = sched_months == month_label
        if not np.any(c_mask) and not np.any(s_mask):
            continue
        monthly_list.append(
            _evaluate_slice(
                slice_id=month_label,
                slice_label=f"{month_label} (BRT)",
                description=f"Blind holdout calendar month {month_label} (BRT dep_sched_utc).",
                y_true=y_true[c_mask],
                y_prob=cal_probs[c_mask],
                brt_dates=clean_dates[c_mask],
                flight_keys=flight_keys[c_mask],
                metar_missing=metar_missing_arr[c_mask],
                scheduled_flights=int(np.sum(s_mask)),
                cancelled_flights=int(np.sum(sched_cancelled[s_mask])),
                causal_prior_prevalence=causal_prior_train_prevalence,
                cal_2025_prevalence=cal_2025_prevalence,
                require_both_classes=False,
            )
        )
    monthly_tuple = tuple(monthly_list)
    monthly_dispersion = _compute_monthly_dispersion(monthly_tuple)

    # Exact row conservation check across monthly slices.
    if sum(m.row_count for m in monthly_tuple) != overall_cal.row_count:
        raise InvalidSnapshotError("Monthly clean flight counts failed conservation check.")
    if sum(m.censoring.scheduled_flights for m in monthly_tuple) != total_sched:
        raise InvalidSnapshotError("Monthly scheduled flight counts failed conservation check.")

    # 3. Airport group breakdown (5 pre-registered static canonical-origin groups).
    group_list: list[HoldoutSliceEvaluation] = []
    for group_id in AIRPORT_GROUP_ORDER:
        c_mask = clean_groups == group_id
        s_mask = sched_groups == group_id
        group_list.append(
            _evaluate_slice(
                slice_id=group_id,
                slice_label=AIRPORT_GROUP_LABELS[group_id],
                description=AIRPORT_GROUP_DESCRIPTIONS[group_id],
                y_true=y_true[c_mask],
                y_prob=cal_probs[c_mask],
                brt_dates=clean_dates[c_mask],
                flight_keys=flight_keys[c_mask],
                metar_missing=metar_missing_arr[c_mask],
                scheduled_flights=int(np.sum(s_mask)),
                cancelled_flights=int(np.sum(sched_cancelled[s_mask])),
                causal_prior_prevalence=causal_prior_train_prevalence,
                cal_2025_prevalence=cal_2025_prevalence,
                require_both_classes=False,
            )
        )
    airport_groups_tuple = tuple(group_list)

    if sum(g.row_count for g in airport_groups_tuple) != overall_cal.row_count:
        raise InvalidSnapshotError("Airport-group clean flight counts failed conservation check.")
    if sum(g.censoring.scheduled_flights for g in airport_groups_tuple) != total_sched:
        raise InvalidSnapshotError(
            "Airport-group scheduled flight counts failed conservation check."
        )

    # 4. METAR availability companion slice (metar_missing == 0 vs. metar_missing == 1).
    metar_slices: list[HoldoutSliceEvaluation] = []
    for flag_val, s_id, s_lbl, desc in (
        (
            0,
            "metar_present",
            "Both Origin & Dest METAR Present (metar_missing == 0)",
            "Holdout flights with valid backward 2h METAR at both origin and destination.",
        ),
        (
            1,
            "metar_missing",
            "Origin or Dest METAR Missing (metar_missing == 1)",
            "Holdout flights lacking a valid 2h METAR at origin, destination, or both.",
        ),
    ):
        m_mask = metar_missing_arr == flag_val
        # Note: metar_missing is computed on clean operated target rows; report clean
        # count as both scheduled and clean for this feature-conditioned diagnostic slice.
        m_count = int(np.sum(m_mask))
        metar_slices.append(
            _evaluate_slice(
                slice_id=s_id,
                slice_label=s_lbl,
                description=desc,
                y_true=y_true[m_mask],
                y_prob=cal_probs[m_mask],
                brt_dates=clean_dates[m_mask],
                flight_keys=flight_keys[m_mask],
                metar_missing=metar_missing_arr[m_mask],
                scheduled_flights=m_count,
                cancelled_flights=0,
                causal_prior_prevalence=causal_prior_train_prevalence,
                cal_2025_prevalence=cal_2025_prevalence,
                require_both_classes=False,
            )
        )

    # 5. Hand-picked crisis replay windows vs. remaining non-replay days (diagnostic only).
    crisis_set = set(HAND_PICKED_REPLAY_CRISIS_DATES)
    c_crisis_mask = np.isin(clean_dates, list(crisis_set))
    s_crisis_mask = np.isin(sched_dates, list(crisis_set))

    crisis_slice = _evaluate_slice(
        slice_id="hand_picked_replay_crisis_days",
        slice_label="Hand-Picked Replay Crisis Days (5 BRT Dates — Non-Representative)",
        description=REPLAY_CRISIS_DISCLAIMER,
        y_true=y_true[c_crisis_mask],
        y_prob=cal_probs[c_crisis_mask],
        brt_dates=clean_dates[c_crisis_mask],
        flight_keys=flight_keys[c_crisis_mask],
        metar_missing=metar_missing_arr[c_crisis_mask],
        scheduled_flights=int(np.sum(s_crisis_mask)),
        cancelled_flights=int(np.sum(sched_cancelled[s_crisis_mask])),
        causal_prior_prevalence=causal_prior_train_prevalence,
        cal_2025_prevalence=cal_2025_prevalence,
        require_both_classes=False,
    )
    non_replay_slice = _evaluate_slice(
        slice_id="non_replay_days",
        slice_label="Remaining Non-Replay Days in Jan-Oct/2026",
        description="All Jan-Oct/2026 BRT dates excluding the 5 hand-picked crisis replay dates.",
        y_true=y_true[~c_crisis_mask],
        y_prob=cal_probs[~c_crisis_mask],
        brt_dates=clean_dates[~c_crisis_mask],
        flight_keys=flight_keys[~c_crisis_mask],
        metar_missing=metar_missing_arr[~c_crisis_mask],
        scheduled_flights=int(np.sum(~s_crisis_mask)),
        cancelled_flights=int(np.sum(sched_cancelled[~s_crisis_mask])),
        causal_prior_prevalence=causal_prior_train_prevalence,
        cal_2025_prevalence=cal_2025_prevalence,
        require_both_classes=False,
    )
    replay_crisis_comparison: dict[str, Any] = {
        "disclaimer": REPLAY_CRISIS_DISCLAIMER,
        "hand_picked_brt_dates": list(HAND_PICKED_REPLAY_CRISIS_DATES),
        "hand_picked_day_count": len(HAND_PICKED_REPLAY_CRISIS_DATES),
        "is_representative_of_average_performance": False,
        "non_replay_days": non_replay_slice.to_dict(include_calibration_curves=True),
        "replay_crisis_days": crisis_slice.to_dict(include_calibration_curves=True),
        "scenarios": list(REPLAY_CRISIS_SCENARIOS),
    }

    # 6. Read-only out-of-time evaluation of the frozen M1-13 criticality thresholds.
    day_idx_all, active_days_all = encode_brt_day_indices(clean_dates)
    threshold_levels_payload: dict[str, dict[str, Any]] = {}
    for level in CRITICALITY_ORDER:
        lvl_cfg = threshold_policy.level_config(level)
        op_metrics: ThresholdOperatingPointMetrics = evaluate_threshold_operating_point(
            y_true,
            cal_probs,
            day_idx_all,
            active_brt_days=active_days_all,
            costs=lvl_cfg.threshold.costs,
            is_selected=True,
        )
        threshold_levels_payload[level.value] = op_metrics.to_dict()

    frozen_threshold_evaluation: dict[str, Any] = {
        "active_brt_days": active_days_all,
        "cost_unit": threshold_policy.cost_unit,
        "levels": threshold_levels_payload,
        "note": (
            "Read-only out-of-time evaluation of frozen 2025-tuned thresholds "
            "(config/decision_thresholds.json); zero threshold retuning on 2026."
        ),
        "policy_sha256": threshold_policy.canonical_sha256(),
        "policy_version": threshold_policy.policy_version,
        "tuned_on_holdout": False,
    }

    manifest_summary: dict[str, Any] = {
        "anac_vra_sha256": data_manifest_lineage.vra_aggregate_sha256,
        "champion_recorded_manifest_sha256": bundle.metadata.data_manifest_sha256,
        "counts": {
            "anac_vra": data_manifest_lineage.vra_files_count,
            "iem_asos_metar": data_manifest_lineage.metar_files_count,
            "ourairports": data_manifest_lineage.ourairports_files_count,
            "total_files": data_manifest_lineage.files_count,
        },
        "holiday_calendar": dict(sorted(data_manifest_lineage.holiday_calendar.items())),
        "iem_asos_metar_sha256": data_manifest_lineage.metar_aggregate_sha256,
        "manifest_sha256": data_manifest_lineage.manifest_sha256,
        "matches_champion_manifest": manifest_matches,
        "ourairports_sha256": data_manifest_lineage.ourairports_sha256,
    }

    governance = HoldoutRunGovernance(
        champion_model_name=v_info.model_name,
        champion_version=v_info.version,
        champion_run_id=v_info.run_id,
        champion_model_uri=loaded_champion.loaded_uri,
        champion_calibrator_method=bundle.calibrator.method,
        champion_feature_registry_version=bundle.metadata.feature_registry_version,
        champion_feature_registry_schema_hash=bundle.metadata.feature_registry_schema_hash,
        champion_model_config_id=bundle.metadata.model_config_id,
        threshold_policy_version=threshold_policy.policy_version,
        threshold_policy_sha256=threshold_policy.canonical_sha256(),
        evaluated_at_utc=eval_ts,
        first_evaluated_at_utc=first_eval_ts,
        run_sequence_for_version=run_seq,
        is_rerun=is_rerun,
        rerun_count=rerun_count,
        prior_same_version_timestamps_utc=prior_same_ts,
        prior_evaluated_versions=prior_versions,
        holdout_blind_status=blind_status,
        is_holdout_still_blind=is_blind,
        blindness_disclosure=blindness_disclosure,
        post_change_governance_policy=POST_HOLDOUT_CHANGE_GOVERNANCE_POLICY,
        replay_crisis_disclaimer=REPLAY_CRISIS_DISCLAIMER,
        manifest_hashes=manifest_summary,
        git_commit=git_lineage.commit,
        git_dirty=git_lineage.dirty,
        encoding_parity_sample_count=parity_n,
        encoding_parity_max_abs_diff=parity_diff,
    )

    current_history_entry = EvaluationHistoryEntry(
        champion_model_name=v_info.model_name,
        champion_version=v_info.version,
        champion_run_id=v_info.run_id,
        evaluated_at_utc=eval_ts,
        run_sequence_for_version=run_seq,
        is_rerun=is_rerun,
        holdout_blind_status=blind_status,
        is_holdout_still_blind=is_blind,
        data_manifest_sha256=data_manifest_lineage.manifest_sha256,
        feature_registry_version=bundle.metadata.feature_registry_version,
        feature_registry_schema_hash=bundle.metadata.feature_registry_schema_hash,
        threshold_policy_version=threshold_policy.policy_version,
        threshold_policy_sha256=threshold_policy.canonical_sha256(),
        mlflow_run_id=None,
    )
    updated_history = (*prior_history, current_history_entry)

    assert overall_cal.prevalence is not None
    return HoldoutEvaluationReport(
        schema_version=HOLDOUT_REPORT_SCHEMA_VERSION,
        target_column=TargetName.Y_SEV60.value,
        holdout_window=HOLDOUT_WINDOW_LABEL,
        holdout_start_utc=HOLDOUT_START_UTC.isoformat(),
        holdout_end_utc=HOLDOUT_END_UTC.isoformat(),
        bss_references={
            "cal_2025_purged_prevalence": float(cal_2025_prevalence),
            "causal_prior_train_2023_2024_prevalence": float(causal_prior_train_prevalence),
            "realized_holdout_2026_prevalence": float(overall_cal.prevalence),
        },
        governance=governance,
        overall_calibrated=overall_cal,
        overall_raw_uncalibrated=overall_raw,
        monthly=monthly_tuple,
        monthly_dispersion=monthly_dispersion,
        airport_groups=airport_groups_tuple,
        metar_availability_slices=tuple(metar_slices),
        replay_crisis_comparison=replay_crisis_comparison,
        frozen_threshold_evaluation=frozen_threshold_evaluation,
        evaluation_history=updated_history,
    )


def _set_model_version_tags_checked(
    tracker: Mlflow3SqliteTracker,
    *,
    model_name: str,
    version: str,
    tags: Mapping[str, str],
) -> None:
    for key in sorted(tags.keys()):
        val_str = str(tags[key])
        if len(key) > _MAX_MODEL_VERSION_TAG_LEN or len(val_str) > _MAX_MODEL_VERSION_TAG_LEN:
            raise ValueError(f"MLflow model version tag {key!r} exceeds 250 characters.")
        tracker.client.set_model_version_tag(
            name=model_name,
            version=str(version),
            key=key,
            value=val_str,
        )


def _log_holdout_evaluation_to_mlflow(
    *,
    tracker: Mlflow3SqliteTracker,
    experiment_name: str,
    report: HoldoutEvaluationReport,
    version_info: RegisteredModelVersionInfo,
    data_manifest_lineage: DataManifestLineage,
    git_lineage: GitLineage,
) -> HoldoutEvaluationReport:
    """Log aggregated holdout evaluation metrics/artifacts and stamp champion version tags."""
    gov = report.governance
    ov = report.overall_calibrated
    ov_raw = report.overall_raw_uncalibrated
    assert ov.metrics is not None
    assert ov_raw.metrics is not None

    params: dict[str, Any] = {
        "cal_2025_purged_prevalence": report.bss_references["cal_2025_purged_prevalence"],
        "causal_prior_train_prevalence": report.bss_references[
            "causal_prior_train_2023_2024_prevalence"
        ],
        "champion_calibrator_method": gov.champion_calibrator_method,
        "champion_feature_registry_schema_hash": gov.champion_feature_registry_schema_hash,
        "champion_feature_registry_version": gov.champion_feature_registry_version,
        "champion_model_config_id": gov.champion_model_config_id,
        "champion_model_name": gov.champion_model_name,
        "champion_run_id": gov.champion_run_id or "none",
        "champion_version": gov.champion_version,
        "holdout_blind_status": gov.holdout_blind_status,
        "holdout_window": report.holdout_window,
        "is_holdout_still_blind": gov.is_holdout_still_blind,
        "is_rerun": gov.is_rerun,
        "run_sequence_for_version": gov.run_sequence_for_version,
        "target_column": report.target_column,
        "threshold_policy_sha256": gov.threshold_policy_sha256,
        "threshold_policy_version": gov.threshold_policy_version,
    }

    run_tags: dict[str, str] = {
        "holdout.blind_status": gov.holdout_blind_status,
        "holdout.champion_run_id": gov.champion_run_id or "none",
        "holdout.champion_version": gov.champion_version,
        "holdout.evaluated_at_utc": gov.evaluated_at_utc,
        "holdout.first_evaluated_at_utc": gov.first_evaluated_at_utc,
        "holdout.is_rerun": "true" if gov.is_rerun else "false",
        "holdout.is_still_blind": "true" if gov.is_holdout_still_blind else "false",
        "holdout.model_name": gov.champion_model_name,
        "holdout.rerun_count": str(gov.rerun_count),
        "holdout.run_sequence_for_version": str(gov.run_sequence_for_version),
        "holdout.threshold_policy_sha256": gov.threshold_policy_sha256,
        "holdout.threshold_policy_version": gov.threshold_policy_version,
        "issue": "M1-14",
        "lineage.feature_registry_schema_hash": gov.champion_feature_registry_schema_hash,
        "lineage.feature_registry_version": gov.champion_feature_registry_version,
        "purpose": "blind_holdout_evaluation",
        **data_manifest_lineage.to_tags(),
        **git_lineage.to_tags(),
    }

    scalar_metrics: dict[str, float] = {
        **ov.metrics.to_flat_metrics(prefix="overall"),
        **ov_raw.metrics.to_flat_metrics(prefix="overall_raw"),
        "censoring/cancellation_censoring_rate": ov.censoring.cancellation_censoring_rate,
        "censoring/cancelled_flights": float(ov.censoring.cancelled_flights),
        "censoring/clean_evaluated_flights": float(ov.censoring.clean_evaluated_flights),
        "censoring/operated_sanitization_excluded_flights": float(
            ov.censoring.operated_sanitization_excluded_flights
        ),
        "censoring/scheduled_flights": float(ov.censoring.scheduled_flights),
        "censoring/total_censored_or_excluded_rate": ov.censoring.total_censored_or_excluded_rate,
        "overall/bss_cal_2025_prior": float(ov.bss_cal_2025_prior or 0.0),
        "overall/encoding_parity_max_abs_diff": gov.encoding_parity_max_abs_diff,
        "overall/is_rerun": 1.0 if gov.is_rerun else 0.0,
        "overall/metar_missing_rate": ov.metar_missing_rate,
    }
    for level_key, lvl_dict in report.frozen_threshold_evaluation["levels"].items():
        scalar_metrics[f"gate/{level_key}/share_discarded"] = float(lvl_dict["share_discarded"])
        scalar_metrics[f"gate/{level_key}/precision"] = float(lvl_dict["precision"])
        scalar_metrics[f"gate/{level_key}/recall"] = float(lvl_dict["recall"])
        scalar_metrics[f"gate/{level_key}/alerts_per_day_mean"] = float(
            lvl_dict["alerts_per_day_mean"]
        )
        scalar_metrics[f"gate/{level_key}/expected_cost_reduction_vs_trivial"] = float(
            lvl_dict["expected_cost_reduction_vs_trivial"]
        )

    run_name = f"m1_14_holdout_v{gov.champion_version}_run{gov.run_sequence_for_version}" + (
        "_rerun" if gov.is_rerun else "_blind" if gov.is_holdout_still_blind else "_nonblind"
    )

    with tracker.start_run(
        experiment_name=experiment_name,
        run_name=run_name,
        tags=run_tags,
    ) as (_, run_id):
        finalized_report = report.with_mlflow_run(
            experiment_name=experiment_name,
            run_id=run_id,
        )
        tracker.log_params(run_id, params)
        tracker.log_metrics(run_id, scalar_metrics, step=0)

        for step_idx, m_slice in enumerate(finalized_report.monthly, start=1):
            if m_slice.metrics is not None:
                m_flat = m_slice.metrics.to_flat_metrics(prefix="monthly")
                m_flat["monthly/cancellation_censoring_rate"] = (
                    m_slice.censoring.cancellation_censoring_rate
                )
                m_flat["monthly/metar_missing_rate"] = m_slice.metar_missing_rate
                tracker.log_metrics(run_id, m_flat, step=step_idx)

        tracker.log_json_artifact(
            run_id,
            finalized_report.to_dict(),
            "evaluation/holdout_evaluation_2026.json",
        )
        tracker.log_json_artifact(
            run_id,
            ov.metrics.calibration_curve_quantile.to_dict(),
            "calibration/holdout_calibration_curve_quantile.json",
        )
        tracker.log_json_artifact(
            run_id,
            ov.metrics.calibration_curve_uniform.to_dict(),
            "calibration/holdout_calibration_curve_uniform.json",
        )
        tracker.log_json_artifact(
            run_id,
            data_manifest_lineage.to_artifact_dict(),
            "lineage/data_manifest_hashes.json",
        )

    # Stamp immutable first-eval tags + latest eval tags on the registered champion version.
    version_tags: dict[str, str] = {
        "holdout.blind_status": gov.holdout_blind_status,
        "holdout.data_manifest_sha256": data_manifest_lineage.manifest_sha256,
        "holdout.evaluated_count": str(gov.run_sequence_for_version),
        "holdout.is_rerun": "true" if gov.is_rerun else "false",
        "holdout.last_evaluated_at_utc": gov.evaluated_at_utc,
        "holdout.last_run_id": finalized_report.governance.mlflow_run_id or "",
        "holdout.threshold_policy_sha256": gov.threshold_policy_sha256,
        "holdout.threshold_policy_version": gov.threshold_policy_version,
    }
    if "holdout.first_evaluated_at_utc" not in version_info.tags:
        version_tags["holdout.first_evaluated_at_utc"] = gov.first_evaluated_at_utc
    if "holdout.first_run_id" not in version_info.tags:
        version_tags["holdout.first_run_id"] = finalized_report.governance.mlflow_run_id or ""

    _set_model_version_tags_checked(
        tracker,
        model_name=version_info.model_name,
        version=version_info.version,
        tags=version_tags,
    )
    return finalized_report


def run_blind_holdout_evaluation_from_interim(
    *,
    repo_root: Path,
    confirm_final_evaluation: bool = False,
    interim_dir: Path | None = None,
    processed_dir: Path | None = None,
    manifest_path: Path | None = None,
    policy_path: Path | None = None,
    tracking_uri: str | None = None,
    artifact_root: Path | None = None,
    model_name: str | None = None,
    champion_alias: str = CHAMPION_ALIAS,
    experiment_name: str = DEFAULT_HOLDOUT_EXPERIMENT_NAME,
    output_report_path: Path | None = None,
    write_report: bool = True,
    write_last_run: bool = True,
    log_to_mlflow: bool = True,
    fail_on_rerun: bool = False,
    require_manifest_match: bool = True,
    chunk_size: int = DEFAULT_HOLDOUT_SCORING_CHUNK_SIZE,
    num_threads: int = DEFAULT_HOLDOUT_SCORING_THREADS,
) -> HoldoutEvaluationRunResult:
    """End-to-end ``make evaluate-holdout`` pipeline from interim data and MLflow ``@champion``."""
    if not isinstance(confirm_final_evaluation, bool) or not confirm_final_evaluation:
        raise HoldoutFirewallError(
            "Blind holdout evaluation requires explicit confirmation "
            "(confirm_final_evaluation=True / --confirm-final-evaluation)."
        )

    t0 = time.perf_counter()
    resolved_root = repo_root.resolve()
    resolved_interim = (
        interim_dir.resolve() if interim_dir is not None else resolved_root / "data" / "interim"
    )
    resolved_processed = (
        processed_dir.resolve()
        if processed_dir is not None
        else resolved_root / "data" / "processed"
    )
    resolved_manifest = (
        manifest_path.resolve()
        if manifest_path is not None
        else resolved_root / DEFAULT_MANIFEST_REL_PATH
    )
    resolved_policy = (
        policy_path.resolve()
        if policy_path is not None
        else resolved_root / DEFAULT_DECISION_THRESHOLDS_REL_PATH
    )
    resolved_report_path = (
        output_report_path.resolve()
        if output_report_path is not None
        else resolved_root / DEFAULT_HOLDOUT_REPORT_REL_PATH
    )
    resolved_tracking_uri = (
        str(tracking_uri)
        if tracking_uri is not None
        else resolve_default_tracking_uri(repo_root=resolved_root)
    )
    resolved_model_name = (
        str(model_name)
        if model_name is not None
        else resolve_default_model_name(repo_root=resolved_root)
    )

    clean_path = resolved_interim / VRA_CLEAN_FILENAME
    sched_path = resolved_interim / VRA_SCHEDULED_FILENAME
    metar_path = resolved_interim / METAR_BR_FILENAME
    aero_path = resolved_interim / AERODROMES_BR_FILENAME
    hol_path = resolved_interim / HOLIDAYS_BR_FILENAME
    for req_file in (clean_path, sched_path, metar_path, aero_path, hol_path):
        if not req_file.is_file():
            raise FileNotFoundError(f"Required interim Parquet file not found: {req_file}")

    data_manifest_lineage = load_data_manifest_lineage(resolved_manifest)
    git_lineage = resolve_git_lineage(resolved_root)
    threshold_policy = load_versioned_threshold_policy(resolved_policy)

    tracker = Mlflow3SqliteTracker(
        resolved_tracking_uri,
        base_dir=resolved_root,
        artifact_root=artifact_root,
    )
    loaded_champion = load_atomic_bundle_by_alias(
        tracker,
        resolved_model_name,
        alias=champion_alias,
    )

    # Fail-closed pre-flight governance checks BEFORE touching any 2026 holdout file on disk.
    _validate_champion_artifact_for_holdout(
        loaded_champion=loaded_champion,
        data_manifest_lineage=data_manifest_lineage,
        registry=FEATURE_REGISTRY_V1,
        require_manifest_match=require_manifest_match,
    )
    inspect_prior_holdout_evaluations(
        model_name=loaded_champion.version_info.model_name,
        version_info=loaded_champion.version_info,
        bundle=loaded_champion.bundle,
        threshold_policy=threshold_policy,
        existing_report_path=resolved_report_path,
        tracker=tracker,
        experiment_name=experiment_name,
        fail_on_rerun=fail_on_rerun,
    )

    # 1. Load 2023-2025 development splits & compute pre-specified BSS prior prevalences.
    dev_splits = load_development_splits(clean_path)
    dev_clean = dev_splits.development_df

    init_train_df = dev_splits.initial_train_df
    cal_2025_df = dev_splits.calibration_2025_purged.train_df
    if init_train_df.height == 0 or cal_2025_df.height == 0:
        raise InvalidSnapshotError(
            "Development splits must have non-empty initial_train and calibration_2025_purged."
        )
    causal_prior_train_prev = float(
        (
            init_train_df["arr_delay_min"].cast(pl.Float64) > float(SEVERE_DELAY_60_THRESHOLD_MIN)
        ).mean()  # type: ignore[arg-type]
    )
    cal_2025_prev = float(
        (
            cal_2025_df["arr_delay_min"].cast(pl.Float64) > float(SEVERE_DELAY_60_THRESHOLD_MIN)
        ).mean()  # type: ignore[arg-type]
    )

    dev_scheduled = (
        pl.scan_parquet(sched_path)
        .filter(
            (pl.col("dep_sched_utc") >= _utc_lit(TRAIN_START_UTC))
            & (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_START_UTC))
        )
        .collect()
    )
    metar_df = (
        pl.scan_parquet(metar_path)
        .filter(pl.col("valid_utc") < _utc_lit(HOLDOUT_END_UTC))
        .collect()
    )
    aerodromes_df = pl.read_parquet(aero_path)
    holidays_df = pl.read_parquet(hol_path)

    # 2. Load Jan-Oct/2026 holdout strictly through the authorized final-evaluation entrypoint.
    holdout_clean = load_holdout_for_final_evaluation(
        clean_path,
        confirm_final_evaluation=True,
    )
    holdout_scheduled = load_holdout_for_final_evaluation(
        sched_path,
        confirm_final_evaluation=True,
    )

    # 3. Compute T-2 h features, score frozen @champion, and aggregate all holdout views.
    report = evaluate_blind_holdout_frames(
        dev_clean=dev_clean,
        holdout_clean=holdout_clean,
        dev_scheduled=dev_scheduled,
        holdout_scheduled=holdout_scheduled,
        metar_df=metar_df,
        aerodromes_df=aerodromes_df,
        holidays_df=holidays_df,
        loaded_champion=loaded_champion,
        threshold_policy=threshold_policy,
        data_manifest_lineage=data_manifest_lineage,
        git_lineage=git_lineage,
        causal_prior_train_prevalence=causal_prior_train_prev,
        cal_2025_prevalence=cal_2025_prev,
        confirm_final_evaluation=True,
        existing_report_path=resolved_report_path,
        tracker=tracker,
        experiment_name=experiment_name,
        fail_on_rerun=fail_on_rerun,
        require_manifest_match=require_manifest_match,
        chunk_size=chunk_size,
        num_threads=num_threads,
    )

    # 4. Log aggregated metrics/artifacts and stamp version tags in MLflow 3 SQLite.
    if log_to_mlflow:
        report = _log_holdout_evaluation_to_mlflow(
            tracker=tracker,
            experiment_name=experiment_name,
            report=report,
            version_info=loaded_champion.version_info,
            data_manifest_lineage=data_manifest_lineage,
            git_lineage=git_lineage,
        )

    # 5. Persist strictly aggregated report JSON and git-ignored local run metadata.
    written_report_path: Path | None = None
    if write_report:
        _write_json_atomic(report.to_dict(), resolved_report_path)
        written_report_path = resolved_report_path

    elapsed = time.perf_counter() - t0
    result = HoldoutEvaluationRunResult(
        report=report,
        elapsed_seconds=elapsed,
        report_path=written_report_path,
        last_run_path=None,
    )
    if write_last_run:
        target_last_run = resolved_processed / DEFAULT_LAST_HOLDOUT_RUN_FILENAME
        _write_json_atomic(result.to_local_audit_dict(), target_last_run)
        result = HoldoutEvaluationRunResult(
            report=report,
            elapsed_seconds=elapsed,
            report_path=written_report_path,
            last_run_path=target_last_run,
        )

    return result
