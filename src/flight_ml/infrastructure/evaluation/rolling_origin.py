"""Deterministic CPU LightGBM 2025 rolling-origin validation harness (`M1-08`).

Trains and evaluates CPU-only LightGBM models over the 12 expanding monthly
BRT validation folds covering Jan-Dec/2025 (``2025-01`` .. ``2025-12``) while
strictly enforcing:

1. **Zero 2026 holdout access (fail-closed):** reads exclusively from the
   holdout-free ``2023-2025`` matrices in ``data/processed/`` (never imports
   ``holdout_entrypoints`` or ``load_holdout_split``) and raises
   :class:`SplitLeakageError` immediately if any row has
   ``dep_sched_utc >= HOLDOUT_START_UTC``, ``dep_sched_utc < TRAIN_START_UTC``,
   or ``split_partition == "holdout"``.
2. **Stale-matrix protection:** when ``feature_matrix_manifest.json`` is
   present, verifies ``holdout_rows_accessed == 0``, matching
   ``FEATURE_REGISTRY_V1`` version/schema hash, and matching
   ``data/manifest.json`` SHA-256 before loading any row.
3. **Dual-condition per-fold purge (`M1-04`):** every fold materializes via
   :func:`materialize_rolling_origin_fold` enforcing both 48-hour scheduled
   departure purge and ``arr_act_utc <= val_start_utc - 2h`` arrival cutoff.
4. **Fold-scoped serializable categorical encoding:** :class:`CategoricalVocabEncoder`
   fits vocabularies strictly on each fold's dual-purged training set, maps
   unseen validation categories to ``np.nan``, and supports JSON round-trip
   (``to_dict`` / ``from_dict``) for ``M1-12`` / ``M2-02`` champion packaging.
5. **Fixed-seed CPU determinism & zero validation peeking:** fixed seeds across
   all LightGBM RNGs, ``device_type="cpu"``, ``deterministic=True``,
   ``force_col_wise=True``, fixed positive ``num_threads >= 1``, fixed
   ``num_boost_round``, and zero ``valid_sets`` early stopping.
6. **Decoupled MLflow 3 SQLite logging:** delegates run recording to
   :func:`flight_ml.infrastructure.mlops.log_rolling_origin_run` so ``M1-09``
   Step 0 non-ML baselines and Steps 1-3 LightGBM runs share one exact contract.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import polars as pl

from flight_ml.domain import (
    DEFAULT_DEPARTURE_PURGE_HORIZON,
    DEFAULT_DEPARTURE_PURGE_HOURS,
    FEATURE_REGISTRY_V1,
    FLIGHT_KEY_COLUMN,
    HOLDOUT_START_UTC,
    LIVE_FEED_LAG,
    ROLLING_ORIGIN_FOLD_COUNT,
    TRAIN_START_UTC,
    VALIDATION_START_UTC,
    FeatureRegistry,
    FeatureStep,
    InvalidFeatureParameterError,
    InvalidSnapshotError,
    PurgeWindowSpec,
    RollingOriginFoldSpec,
    SplitLeakageError,
    SplitPartition,
    TargetName,
    build_2025_rolling_origin_fold_specs,
    validate_history_lag,
)
from flight_ml.domain.cutoff import CAUSAL_CUTOFF_HOURS
from flight_ml.infrastructure.data.manifest import DEFAULT_MANIFEST_REL_PATH
from flight_ml.infrastructure.data.splits import (
    materialize_purged_training_window,
    materialize_rolling_origin_fold,
)
from flight_ml.infrastructure.evaluation.metrics import (
    DEFAULT_ECE_N_BINS,
    DEFAULT_PRECISION_AT_K_FRACTION,
    EvaluationMetricBundle,
    evaluate_binary_predictions,
)
from flight_ml.infrastructure.features.materializer import (
    FEATURE_MATRIX_MANIFEST_FILENAME,
    FEATURES_BRIDGE_FILENAME,
    FEATURES_TRAIN_FILENAME,
    FEATURES_VAL_2025_FILENAME,
    TARGETS_DEV_FILENAME,
)
from flight_ml.infrastructure.mlops.lineage import (
    DataManifestLineage,
    FeatureListLineage,
    FeatureMatrixManifestLineage,
    GitLineage,
    build_feature_list_lineage,
    load_data_manifest_lineage,
    resolve_git_lineage,
    verify_feature_matrix_manifest,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import (
    LoggedRunSummary,
    Mlflow3SqliteTracker,
    RollingOriginFoldLogRecord,
    log_rolling_origin_run,
)

DEFAULT_ROLLING_ORIGIN_SEED: int = 20261226
DEFAULT_ROLLING_ORIGIN_THREADS: int = 4
DEFAULT_ROLLING_ORIGIN_BOOST_ROUNDS: int = 200
DEFAULT_HARNESS_EXPERIMENT_NAME: str = "m1-08-harness-verification"

DEFAULT_LGBM_HYPERPARAMS: dict[str, Any] = {
    "boosting": "gbdt",
    "learning_rate": 0.05,
    "min_data_in_leaf": 50,
    "num_leaves": 31,
}

_FORBIDDEN_LGBM_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "early_stopping",
        "early_stopping_round",
        "early_stopping_rounds",
        "valid_sets",
    }
)

_UTC_TO_BRT_OFFSET = "-3h"


def _utc_lit(ts: Any) -> pl.Expr:
    return pl.lit(ts, dtype=pl.Datetime("us", "UTC"))


@dataclass(frozen=True)
class CategoricalVocabEncoder:
    """Fold-scoped, JSON-serializable categorical encoder for LightGBM ``float64`` matrices.

    Fits sorted integer codebooks strictly on a training DataFrame and maps
    unseen categories and nulls deterministically to ``np.nan`` (LightGBM native
    missing-category handling). Designed for direct reuse in ``M1-12`` / ``M2-02``
    atomic champion model packaging.
    """

    feature_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    vocabularies: dict[str, dict[str, int]]

    def __post_init__(self) -> None:
        if not self.feature_columns:
            raise ValueError("CategoricalVocabEncoder.feature_columns must be non-empty.")
        cat_set = set(self.categorical_columns)
        feat_set = set(self.feature_columns)
        unknown_cats = cat_set - feat_set
        if unknown_cats:
            raise ValueError(
                f"categorical_columns contain columns not in feature_columns: "
                f"{sorted(unknown_cats)}"
            )
        missing_vocabs = cat_set - set(self.vocabularies.keys())
        extra_vocabs = set(self.vocabularies.keys()) - cat_set
        if missing_vocabs or extra_vocabs:
            raise ValueError(
                f"vocabularies keys must match categorical_columns exactly "
                f"(missing={sorted(missing_vocabs)}, extra={sorted(extra_vocabs)})."
            )

    @classmethod
    def fit(
        cls,
        train_df: pl.DataFrame,
        *,
        feature_columns: Sequence[str],
        categorical_columns: Sequence[str],
    ) -> CategoricalVocabEncoder:
        """Fit sorted categorical vocabularies strictly from ``train_df``."""
        feat_tuple = tuple(feature_columns)
        cat_tuple = tuple(categorical_columns)
        vocabs: dict[str, dict[str, int]] = {}
        for col_name in cat_tuple:
            tokens = (
                train_df.select(pl.col(col_name))
                .filter(pl.col(col_name).is_not_null())
                .unique()
                .sort(col_name)[col_name]
                .to_list()
            )
            vocabs[col_name] = {str(token): idx for idx, token in enumerate(tokens)}
        return cls(
            feature_columns=feat_tuple,
            categorical_columns=cat_tuple,
            vocabularies=vocabs,
        )

    def transform(self, df: pl.DataFrame) -> npt.NDArray[np.float64]:
        """Encode ``df`` into a ``float64`` NumPy matrix matching ``feature_columns`` order."""
        n_rows = df.height
        n_features = len(self.feature_columns)
        matrix = np.empty((n_rows, n_features), dtype=np.float64)
        cat_set = frozenset(self.categorical_columns)

        for col_idx, col_name in enumerate(self.feature_columns):
            if col_name in cat_set:
                float_map = {
                    token: float(code) for token, code in self.vocabularies[col_name].items()
                }
                if float_map:
                    encoded = (
                        df.select(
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
                    df[col_name].cast(pl.Float64).fill_null(float("nan")).to_numpy()
                )
        return matrix

    def transform_row(self, row: Mapping[str, Any]) -> npt.NDArray[np.float64]:
        """Encode a single raw feature mapping into a contiguous ``(1, F)`` ``float64`` matrix.

        Avoids per-request Polars DataFrame construction in single-flight serving
        while maintaining bit-identical encoding with :meth:`transform`.
        """
        n_features = len(self.feature_columns)
        matrix = np.empty((1, n_features), dtype=np.float64)
        nan_val = float("nan")
        vocabs = self.vocabularies

        for col_idx, col_name in enumerate(self.feature_columns):
            if col_name not in row:
                raise KeyError(
                    f"Missing required feature {col_name!r} in single-row feature mapping."
                )
            raw_val = row[col_name]
            vocab = vocabs.get(col_name)
            if vocab is not None:
                if raw_val is None:
                    matrix[0, col_idx] = nan_val
                else:
                    code = vocab.get(str(raw_val))
                    matrix[0, col_idx] = float(code) if code is not None else nan_val
            elif raw_val is None:
                matrix[0, col_idx] = nan_val
            else:
                matrix[0, col_idx] = float(raw_val)
        return matrix

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "categorical_columns": list(self.categorical_columns),
            "feature_columns": list(self.feature_columns),
            "vocabularies": {
                col: dict(sorted(self.vocabularies[col].items()))
                for col in self.categorical_columns
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CategoricalVocabEncoder:
        """Deserialize from a dictionary produced by :meth:`to_dict`."""
        feature_columns = tuple(str(c) for c in payload["feature_columns"])
        categorical_columns = tuple(str(c) for c in payload["categorical_columns"])
        raw_vocabs = payload["vocabularies"]
        if not isinstance(raw_vocabs, Mapping):
            raise ValueError("vocabularies must be a mapping.")
        vocabularies = {
            str(col): {str(tok): int(code) for tok, code in mapping.items()}
            for col, mapping in raw_vocabs.items()
        }
        return cls(
            feature_columns=feature_columns,
            categorical_columns=categorical_columns,
            vocabularies=vocabularies,
        )


@dataclass(frozen=True)
class RollingOriginConfig:
    """Immutable configuration for CPU LightGBM 2025 rolling-origin validation."""

    target_column: TargetName = TargetName.Y_SEV60
    step: FeatureStep = FeatureStep.STEP_3_WEATHER_METAR
    feature_columns: tuple[str, ...] | None = None
    history_lag: timedelta = LIVE_FEED_LAG
    training_label_lag: timedelta = LIVE_FEED_LAG
    collect_gain_importance: bool = False
    seed: int = DEFAULT_ROLLING_ORIGIN_SEED
    num_threads: int = DEFAULT_ROLLING_ORIGIN_THREADS
    num_boost_round: int = DEFAULT_ROLLING_ORIGIN_BOOST_ROUNDS
    lgbm_params: Mapping[str, Any] = field(default_factory=lambda: dict(DEFAULT_LGBM_HYPERPARAMS))
    top_fraction: float = DEFAULT_PRECISION_AT_K_FRACTION
    ece_n_bins: int = DEFAULT_ECE_N_BINS
    experiment_name: str = DEFAULT_HARNESS_EXPERIMENT_NAME
    run_name: str | None = None
    tracking_uri: str | None = None
    artifact_root: Path | None = None
    manifest_path: Path | None = None
    extra_tags: Mapping[str, str] = field(default_factory=dict)
    registry: FeatureRegistry = FEATURE_REGISTRY_V1

    def __post_init__(self) -> None:
        raw_target: object = self.target_column
        if isinstance(raw_target, str) and not isinstance(raw_target, TargetName):
            object.__setattr__(self, "target_column", TargetName(raw_target))
        if not isinstance(self.target_column, TargetName):
            raise ValueError(
                f"target_column must be a TargetName; got {type(self.target_column).__name__}."
            )
        if not isinstance(self.step, FeatureStep):
            raise ValueError(f"step must be a FeatureStep; got {type(self.step).__name__}.")
        validated_hist_lag = validate_history_lag(self.history_lag, field_name="history_lag")
        validated_train_lag = validate_history_lag(
            self.training_label_lag,
            field_name="training_label_lag",
        )
        if not isinstance(self.collect_gain_importance, bool):
            raise ValueError(
                "collect_gain_importance must be a bool; "
                f"got {type(self.collect_gain_importance).__name__}."
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative integer; got {self.seed!r}.")
        if (
            isinstance(self.num_threads, bool)
            or not isinstance(self.num_threads, int)
            or self.num_threads < 1
        ):
            raise ValueError(
                "num_threads must be a fixed positive integer >= 1 (0/auto is forbidden for "
                f"deterministic CPU validation); got {self.num_threads!r}."
            )
        if (
            isinstance(self.num_boost_round, bool)
            or not isinstance(self.num_boost_round, int)
            or self.num_boost_round < 1
        ):
            raise ValueError(
                f"num_boost_round must be a positive integer >= 1; got {self.num_boost_round!r}."
            )
        if (
            isinstance(self.ece_n_bins, bool)
            or not isinstance(self.ece_n_bins, int)
            or self.ece_n_bins < 1
        ):
            raise ValueError(f"ece_n_bins must be an integer >= 1; got {self.ece_n_bins!r}.")
        if not isinstance(self.experiment_name, str) or not self.experiment_name.strip():
            raise ValueError("experiment_name must be a non-empty string.")

        # Validate custom lgbm_params against anti-peeking & CPU-determinism invariants.
        clean_lgbm: dict[str, Any] = dict(DEFAULT_LGBM_HYPERPARAMS)
        for key, val in self.lgbm_params.items():
            key_str = str(key).strip()
            if key_str in _FORBIDDEN_LGBM_PARAM_KEYS:
                raise ValueError(
                    f"LightGBM parameter {key_str!r} is forbidden in rolling-origin validation "
                    "(validation folds must never drive early stopping)."
                )
            if key_str in {"device", "device_type"} and str(val).lower() != "cpu":
                raise ValueError(
                    f"Rolling-origin harness is strictly CPU-only; got {key_str}={val!r}."
                )
            if key_str == "deterministic" and val is not True:
                raise ValueError("LightGBM deterministic=True cannot be disabled.")
            if key_str in {"num_threads", "n_jobs", "num_thread"}:
                if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                    raise ValueError(
                        f"LightGBM {key_str} must be a positive integer >= 1; got {val!r}."
                    )
                if val != self.num_threads:
                    raise ValueError(
                        f"Conflicting thread counts: num_threads={self.num_threads} vs "
                        f"lgbm_params[{key_str!r}]={val}."
                    )
                continue
            clean_lgbm[key_str] = val

        # Validate feature columns (either step default or validated subset override).
        resolved_cols = (
            tuple(self.feature_columns)
            if self.feature_columns is not None
            else self.registry.columns_for_step(self.step)
        )
        build_feature_list_lineage(resolved_cols, step=self.step, registry=self.registry)

        object.__setattr__(self, "feature_columns", resolved_cols)
        object.__setattr__(self, "history_lag", validated_hist_lag)
        object.__setattr__(self, "training_label_lag", validated_train_lag)
        object.__setattr__(self, "lgbm_params", clean_lgbm)
        object.__setattr__(self, "experiment_name", self.experiment_name.strip())
        object.__setattr__(
            self,
            "extra_tags",
            {str(k): str(v) for k, v in self.extra_tags.items()},
        )

    @property
    def resolved_feature_columns(self) -> tuple[str, ...]:
        """Ordered tuple of validated model feature column names."""
        assert self.feature_columns is not None
        return self.feature_columns

    @property
    def resolved_categorical_columns(self) -> tuple[str, ...]:
        """Ordered tuple of categorical columns within ``resolved_feature_columns``."""
        return tuple(
            col for col in self.resolved_feature_columns if self.registry.get(col).is_categorical
        )

    def build_lgbm_train_params(self, *, train_rows: int) -> dict[str, Any]:
        """Build final deterministic CPU LightGBM parameter dict for a fold."""
        params: dict[str, Any] = dict(self.lgbm_params)
        base_min_leaf = int(params.get("min_data_in_leaf", 50))
        base_num_leaves = int(params.get("num_leaves", 31))

        # Scale leaf bounds down only for tiny synthetic CI fixtures (< 150 rows);
        # real 2023-2025 folds (1.5M..2.2M rows) always use exact configured values.
        if train_rows < 150:
            params["min_data_in_leaf"] = max(1, min(base_min_leaf, train_rows // 4))
            params["num_leaves"] = max(2, min(base_num_leaves, train_rows // 2))

        params.update(
            {
                "bagging_seed": self.seed,
                "data_random_seed": self.seed,
                "deterministic": True,
                "device_type": "cpu",
                "drop_seed": self.seed,
                "feature_fraction_seed": self.seed,
                "force_col_wise": True,
                "num_threads": self.num_threads,
                "objective": "binary",
                "seed": self.seed,
                "verbose": -1,
            }
        )
        return params


@dataclass(frozen=True)
class OutOfFoldPredictions:
    """2025 out-of-fold predictions preserved for calibration (`M1-10`) and diagnostics."""

    flight_keys: npt.NDArray[np.str_]
    fold_indices: npt.NDArray[np.int16]
    fold_labels: npt.NDArray[np.str_]
    dep_sched_utc: pl.Series
    arr_act_utc: pl.Series
    dep_date_brt: npt.NDArray[np.str_]
    y_true: npt.NDArray[np.int8]
    raw_prob: npt.NDArray[np.float64]
    raw_score: npt.NDArray[np.float64]
    prior_train_prevalence: npt.NDArray[np.float64]

    @property
    def row_count(self) -> int:
        return int(self.y_true.size)

    def to_dataframe(self) -> pl.DataFrame:
        """Convert to a UTC-typed Polars DataFrame consumable by ``M1-10`` calibration purges."""
        return pl.DataFrame(
            {
                FLIGHT_KEY_COLUMN: pl.Series(
                    FLIGHT_KEY_COLUMN, self.flight_keys.tolist(), dtype=pl.String
                ),
                "fold_index": pl.Series("fold_index", self.fold_indices, dtype=pl.Int16),
                "fold_label": pl.Series("fold_label", self.fold_labels.tolist(), dtype=pl.String),
                "dep_sched_utc": self.dep_sched_utc.alias("dep_sched_utc"),
                "arr_act_utc": self.arr_act_utc.alias("arr_act_utc"),
                "dep_date_brt": pl.Series(
                    "dep_date_brt", self.dep_date_brt.tolist(), dtype=pl.String
                ),
                "y_true": pl.Series("y_true", self.y_true, dtype=pl.Int8),
                "raw_prob": pl.Series("raw_prob", self.raw_prob, dtype=pl.Float64),
                "raw_score": pl.Series("raw_score", self.raw_score, dtype=pl.Float64),
                "prior_train_prevalence": pl.Series(
                    "prior_train_prevalence",
                    self.prior_train_prevalence,
                    dtype=pl.Float64,
                ),
            }
        )


@dataclass(frozen=True)
class ProcessedDevelopmentDataset:
    """Holdout-free, aligned 2023-2025 development table ready for rolling-origin folds."""

    aligned_df: pl.DataFrame
    target_column: TargetName
    feature_columns: tuple[str, ...]
    feature_matrix_lineage: FeatureMatrixManifestLineage | None
    holdout_rows_accessed: int = 0


@dataclass(frozen=True)
class RollingOriginRunResult:
    """Complete output of a 12-fold 2025 CPU LightGBM rolling-origin validation run."""

    config: RollingOriginConfig
    feature_lineage: FeatureListLineage
    data_manifest_lineage: DataManifestLineage | None
    feature_matrix_lineage: FeatureMatrixManifestLineage | None
    git_lineage: GitLineage
    fold_records: tuple[RollingOriginFoldLogRecord, ...]
    pooled_metrics: EvaluationMetricBundle
    oof: OutOfFoldPredictions
    holdout_rows_accessed: int
    total_elapsed_seconds: float
    mlflow_run: LoggedRunSummary | None = None
    mean_normalized_gain_importance: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize run summary (excluding row-level OOF arrays) to JSON-compatible dict."""
        payload: dict[str, Any] = {
            "config": {
                "ece_n_bins": self.config.ece_n_bins,
                "experiment_name": self.config.experiment_name,
                "feature_count": len(self.config.resolved_feature_columns),
                "history_lag_days": self.config.history_lag.total_seconds() / 86_400.0,
                "lgbm_params": dict(sorted(self.config.lgbm_params.items())),
                "num_boost_round": self.config.num_boost_round,
                "num_threads": self.config.num_threads,
                "seed": self.config.seed,
                "step": self.config.step.value,
                "target_column": self.config.target_column.value,
                "top_fraction": self.config.top_fraction,
                "training_label_lag_days": (
                    self.config.training_label_lag.total_seconds() / 86_400.0
                ),
            },
            "data_manifest_sha256": (
                self.data_manifest_lineage.manifest_sha256
                if self.data_manifest_lineage is not None
                else None
            ),
            "feature_registry_schema_hash": self.feature_lineage.registry_schema_hash,
            "feature_registry_version": self.feature_lineage.registry_version,
            "folds": [rec.to_dict() for rec in self.fold_records],
            "git_commit": self.git_lineage.commit,
            "git_dirty": self.git_lineage.dirty,
            "holdout_rows_accessed": self.holdout_rows_accessed,
            "mlflow_run": self.mlflow_run.to_dict() if self.mlflow_run is not None else None,
            "pooled_metrics": self.pooled_metrics.to_dict(include_calibration_curves=False),
            "total_elapsed_seconds": self.total_elapsed_seconds,
        }
        if self.mean_normalized_gain_importance is not None:
            payload["mean_normalized_gain_importance"] = dict(
                sorted(
                    self.mean_normalized_gain_importance.items(),
                    key=lambda item: (-item[1], item[0]),
                )
            )
        return payload

    def format_text(self) -> str:
        """Render a concise tabular summary of pooled and per-fold 2025 validation results."""
        pm = self.pooled_metrics
        lines: list[str] = [
            "=== CPU LightGBM 2025 Rolling-Origin Validation Harness ===",
            (
                f"Target: {self.config.target_column.value} | Step: {self.config.step.value} "
                f"({len(self.config.resolved_feature_columns)} features, "
                f"{len(self.config.resolved_categorical_columns)} categorical)"
            ),
            (
                f"Determinism: device=cpu | seed={self.config.seed} | "
                f"num_threads={self.config.num_threads} | "
                f"num_boost_round={self.config.num_boost_round} | "
                f"holdout_rows_accessed={self.holdout_rows_accessed}"
            ),
            (
                f"2025 Pooled ({len(self.fold_records)} folds): rows={pm.row_count:,} | "
                f"positives={pm.positive_count:,} ({pm.prevalence * 100.0:.4f}%) | "
                f"elapsed={self.total_elapsed_seconds:.2f}s"
            ),
            "",
            "--- Pooled 2025 Out-of-Fold Metrics ---",
            (
                f"  ROC-AUC={pm.roc_auc:.4f} | PR-AUC={pm.pr_auc:.4f} "
                f"({pm.pr_auc_lift:.2f}x lift) | LogLoss={pm.log_loss:.5f}"
            ),
            (
                f"  Brier={pm.brier:.5f} | BSS(causal_prior)={pm.bss_causal_prior:+.4f} | "
                f"BSS(realized)={pm.bss_realized:+.4f}"
            ),
            (
                f"  ECE(quantile-10)={pm.ece_quantile_10:.5f} "
                f"(MCE={pm.mce_quantile_10:.5f}) | "
                f"ECE(uniform-10)={pm.ece_uniform_10:.5f} (MCE={pm.mce_uniform_10:.5f})"
            ),
            (
                f"  Precision@5%(pooled)={pm.precision_at_5pct_pooled * 100.0:.2f}% "
                f"(Recall@5%={pm.recall_at_5pct_pooled * 100.0:.2f}%, K={pm.top_k_count:,})"
            ),
            (
                "  Precision@5%(daily BRT): "
                f"mean={pm.daily_precision.unweighted_mean * 100.0:.2f}% "
                f"| weighted={pm.daily_precision.queue_weighted_mean * 100.0:.2f}% "
                f"| median={pm.daily_precision.median * 100.0:.2f}% "
                f"| p10..p90={pm.daily_precision.p10 * 100.0:.2f}%.."
                f"{pm.daily_precision.p90 * 100.0:.2f}% "
                f"| days={pm.daily_precision.day_count} "
                f"(avg queue={pm.daily_precision.mean_daily_queue_size:.1f}/day)"
            ),
            "",
            "--- Per-Fold Metrics (2025-01 .. 2025-12 BRT) ---",
            (
                f"  {'Fold':<8} {'Train':>9} {'Val':>7} {'ROC':>7} {'PR':>7} "
                f"{'Brier':>8} {'BSS(P)':>8} {'ECE(Q)':>8} {'ECE(U)':>8} "
                f"{'P@5%Pl':>7} {'P@5%Dy':>7} {'Time':>6}"
            ),
        ]
        for rec in self.fold_records:
            m = rec.metrics
            lines.append(
                f"  {rec.fold_label:<8} {rec.train_rows:>9,} {m.row_count:>7,} "
                f"{m.roc_auc:>7.4f} {m.pr_auc:>7.4f} {m.brier:>8.5f} "
                f"{m.bss_causal_prior:>+8.4f} {m.ece_quantile_10:>8.5f} "
                f"{m.ece_uniform_10:>8.5f} "
                f"{m.precision_at_5pct_pooled * 100.0:>6.2f}% "
                f"{m.daily_precision.unweighted_mean * 100.0:>6.2f}% "
                f"{rec.train_seconds:>5.1f}s"
            )
        if self.mlflow_run is not None:
            lines.extend(
                [
                    "",
                    "--- MLflow 3 SQLite Run ---",
                    f"  Experiment:   {self.mlflow_run.experiment_name} "
                    f"(id={self.mlflow_run.experiment_id})",
                    f"  Run ID:       {self.mlflow_run.run_id} ({self.mlflow_run.run_name})",
                    f"  Tracking URI: {self.mlflow_run.tracking_uri}",
                    f"  Artifact URI: {self.mlflow_run.artifact_uri}",
                ]
            )
        return "\n".join(lines)


def _validate_target_timestamps_fail_closed(targets_df: pl.DataFrame, target_col: str) -> None:
    """Reject any pre-2023, 2026+ holdout, or null timestamp row fail-closed."""
    required_cols = (FLIGHT_KEY_COLUMN, "dep_sched_utc", "arr_act_utc", target_col)
    missing = [col for col in required_cols if col not in targets_df.columns]
    if missing:
        raise InvalidSnapshotError(
            f"targets_df is missing required column(s): {', '.join(missing)}."
        )

    for ts_col in ("dep_sched_utc", "arr_act_utc"):
        dtype = targets_df.schema[ts_col]
        if not isinstance(dtype, pl.Datetime) or dtype.time_zone != "UTC":
            raise SplitLeakageError(
                f"Target column {ts_col!r} must have dtype Datetime(_, 'UTC'); got {dtype!r}."
            )
        null_cnt = targets_df[ts_col].null_count()
        if null_cnt > 0:
            raise SplitLeakageError(f"targets_df contains {null_cnt} null value(s) in {ts_col!r}.")

    if targets_df[target_col].null_count() > 0:
        raise InvalidSnapshotError(
            f"Target column {target_col!r} contains null values in development targets table."
        )

    if targets_df[FLIGHT_KEY_COLUMN].null_count() > 0:
        raise InvalidSnapshotError("targets_df contains null flight_key values.")

    if targets_df[FLIGHT_KEY_COLUMN].n_unique() != targets_df.height:
        raise InvalidSnapshotError("targets_df contains duplicate flight_key entries.")

    holdout_rows = targets_df.filter(pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_START_UTC)).height
    if holdout_rows > 0:
        max_dep = targets_df["dep_sched_utc"].max()
        raise SplitLeakageError(
            f"Holdout firewall violation: development targets contain {holdout_rows} row(s) "
            f"with dep_sched_utc >= HOLDOUT_START_UTC ({HOLDOUT_START_UTC.isoformat()}); "
            f"max={max_dep!r}. Rolling-origin validation must never read 2026 rows."
        )

    pre_2023_rows = targets_df.filter(pl.col("dep_sched_utc") < _utc_lit(TRAIN_START_UTC)).height
    if pre_2023_rows > 0:
        min_dep = targets_df["dep_sched_utc"].min()
        raise SplitLeakageError(
            f"Development targets contain {pre_2023_rows} pre-2023 row(s) with "
            f"dep_sched_utc < TRAIN_START_UTC ({TRAIN_START_UTC.isoformat()}); min={min_dep!r}."
        )

    if "split_partition" in targets_df.columns:
        forbidden_parts = [
            SplitPartition.HOLDOUT.value,
            SplitPartition.OUT_OF_SCOPE_PRE_2023.value,
            SplitPartition.OUT_OF_SCOPE_POST_HOLDOUT.value,
        ]
        bad_part_rows = targets_df.filter(pl.col("split_partition").is_in(forbidden_parts)).height
        if bad_part_rows > 0:
            raise SplitLeakageError(
                f"Development targets contain {bad_part_rows} row(s) labeled with forbidden "
                f"split_partition in {forbidden_parts}."
            )


def validate_development_frames(
    features_df: pl.DataFrame,
    targets_df: pl.DataFrame,
    *,
    feature_columns: Sequence[str],
    target_column: TargetName,
    step: FeatureStep = FeatureStep.STEP_3_WEATHER_METAR,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    feature_matrix_lineage: FeatureMatrixManifestLineage | None = None,
) -> ProcessedDevelopmentDataset:
    """Validate in-memory feature and target frames fail-closed and align 1-to-1 on ``flight_key``.

    Rejects forbidden post-cutoff/target/helper columns inside ``features_df``
    (:class:`PostCutoffFeatureError`), any 2026 holdout or pre-2023 rows in
    ``targets_df`` (:class:`SplitLeakageError`), and key mismatches.
    """
    # 1. Validate feature_columns belong to registry & contain no forbidden/helper columns.
    feat_lineage = build_feature_list_lineage(feature_columns, step=step, registry=registry)
    feat_cols = feat_lineage.feature_columns

    # 2. Validate features_df columns contain ZERO forbidden target/outcome/helper columns.
    if FLIGHT_KEY_COLUMN not in features_df.columns:
        raise InvalidSnapshotError(f"features_df is missing join key {FLIGHT_KEY_COLUMN!r}.")
    non_key_cols = [c for c in features_df.columns if c != FLIGHT_KEY_COLUMN]
    # Check against registry forbidden/helper denylists before projecting.
    build_feature_list_lineage(
        non_key_cols,
        step=FeatureStep.STEP_3_WEATHER_METAR,
        registry=registry,
    )
    missing_feats = [c for c in feat_cols if c not in features_df.columns]
    if missing_feats:
        raise InvalidFeatureParameterError(
            f"features_df is missing requested feature column(s): {', '.join(missing_feats)}."
        )

    if features_df[FLIGHT_KEY_COLUMN].null_count() > 0:
        raise InvalidSnapshotError("features_df contains null flight_key values.")
    if features_df[FLIGHT_KEY_COLUMN].n_unique() != features_df.height:
        raise InvalidSnapshotError("features_df contains duplicate flight_key entries.")

    # 3. Validate targets_df strictly below HOLDOUT_START_UTC (zero 2026 rows).
    target_col = target_column.value
    _validate_target_timestamps_fail_closed(targets_df, target_col)

    if features_df.height != targets_df.height:
        raise InvalidSnapshotError(
            f"Row count mismatch between features_df ({features_df.height}) and "
            f"targets_df ({targets_df.height})."
        )

    # 4. Project strictly requested feature columns and align 1-to-1 on flight_key.
    projected_features = features_df.select([FLIGHT_KEY_COLUMN, *feat_cols])
    projected_targets = targets_df.select(
        [
            pl.col(FLIGHT_KEY_COLUMN).cast(pl.String),
            pl.col("dep_sched_utc").cast(pl.Datetime("us", "UTC")),
            pl.col("arr_act_utc").cast(pl.Datetime("us", "UTC")),
            pl.col(target_col).cast(pl.Int8).alias("_target"),
            pl.col("dep_sched_utc")
            .dt.replace_time_zone(None)
            .dt.offset_by(_UTC_TO_BRT_OFFSET)
            .dt.date()
            .dt.to_string("%Y-%m-%d")
            .alias("_dep_date_brt_str"),
        ]
    )

    aligned = projected_targets.join(
        projected_features,
        on=FLIGHT_KEY_COLUMN,
        how="inner",
        maintain_order="left",
    ).rechunk()

    if aligned.height != targets_df.height:
        raise InvalidSnapshotError(
            f"flight_key alignment mismatch: targets_df has {targets_df.height} rows, "
            f"but inner join with features_df matched only {aligned.height} rows."
        )

    return ProcessedDevelopmentDataset(
        aligned_df=aligned,
        target_column=target_column,
        feature_columns=feat_cols,
        feature_matrix_lineage=feature_matrix_lineage,
        holdout_rows_accessed=0,
    )


@dataclass(frozen=True)
class LoadedProcessedTables:
    """Validated, holdout-free 2023-2025 feature & target tables cached across multi-rung sweeps."""

    features_df: pl.DataFrame
    targets_df: pl.DataFrame
    feature_matrix_lineage: FeatureMatrixManifestLineage | None
    holdout_rows_accessed: int = 0


def load_processed_development_tables(
    processed_dir: Path,
    *,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    expected_data_manifest_sha256: str | None = None,
) -> LoadedProcessedTables:
    """Load full validated 2023-2025 ``data/processed/`` tables once for multi-rung reuse.

    Reads zero 2026 holdout rows, verifies ``feature_matrix_manifest.json`` when
    present, checks every feature Parquet header against ``registry`` before
    reading, and validates ``targets_dev_2023_2025.parquet`` fail-closed across
    all three domain targets (``y_sev60``, ``y_sev45``, ``y_del15``).
    """
    train_path = processed_dir / FEATURES_TRAIN_FILENAME
    bridge_path = processed_dir / FEATURES_BRIDGE_FILENAME
    val_path = processed_dir / FEATURES_VAL_2025_FILENAME
    targets_path = processed_dir / TARGETS_DEV_FILENAME
    matrix_manifest_path = processed_dir / FEATURE_MATRIX_MANIFEST_FILENAME

    for required in (train_path, bridge_path, val_path, targets_path):
        if not required.is_file():
            raise FileNotFoundError(
                f"Required processed Parquet artifact not found: {required}. "
                "Run `make features` first."
            )

    matrix_lineage: FeatureMatrixManifestLineage | None = None
    if matrix_manifest_path.is_file():
        matrix_lineage = verify_feature_matrix_manifest(
            matrix_manifest_path,
            expected_data_manifest_sha256=expected_data_manifest_sha256,
            expected_registry_version=registry.version,
            expected_registry_schema_hash=registry.schema_hash,
        )

    all_feature_cols = [
        FLIGHT_KEY_COLUMN,
        *registry.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR),
    ]
    feature_parts: list[pl.DataFrame] = []
    for path in (train_path, bridge_path, val_path):
        lf = pl.scan_parquet(path)
        schema_names = lf.collect_schema().names()
        registry.validate_column_names(
            schema_names,
            step=FeatureStep.STEP_3_WEATHER_METAR,
            allow_flight_key=True,
        )
        feature_parts.append(lf.select(all_feature_cols).collect())

    features_df = pl.concat(feature_parts, how="vertical").rechunk()

    targets_df = pl.read_parquet(targets_path)
    for tgt in TargetName:
        _validate_target_timestamps_fail_closed(targets_df, tgt.value)

    if features_df.height != targets_df.height:
        raise InvalidSnapshotError(
            f"Row count mismatch between processed features ({features_df.height}) and "
            f"targets ({targets_df.height})."
        )

    return LoadedProcessedTables(
        features_df=features_df,
        targets_df=targets_df,
        feature_matrix_lineage=matrix_lineage,
        holdout_rows_accessed=0,
    )


def load_processed_development_dataset(
    processed_dir: Path,
    *,
    feature_columns: Sequence[str],
    target_column: TargetName = TargetName.Y_SEV60,
    step: FeatureStep = FeatureStep.STEP_3_WEATHER_METAR,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    expected_data_manifest_sha256: str | None = None,
) -> ProcessedDevelopmentDataset:
    """Load holdout-free 2023-2025 matrices from ``data/processed/`` with column projection.

    Validates ``feature_matrix_manifest.json`` (when present) against
    ``expected_data_manifest_sha256`` and ``registry`` schema hash, checks full
    Parquet schemas against forbidden/target columns before projecting strictly
    the requested feature columns via ``pl.scan_parquet(...)``, and rejects any
    2026 holdout row fail-closed.
    """
    train_path = processed_dir / FEATURES_TRAIN_FILENAME
    bridge_path = processed_dir / FEATURES_BRIDGE_FILENAME
    val_path = processed_dir / FEATURES_VAL_2025_FILENAME
    targets_path = processed_dir / TARGETS_DEV_FILENAME
    matrix_manifest_path = processed_dir / FEATURE_MATRIX_MANIFEST_FILENAME

    for required in (train_path, bridge_path, val_path, targets_path):
        if not required.is_file():
            raise FileNotFoundError(
                f"Required processed Parquet artifact not found: {required}. "
                "Run `make features` first."
            )

    matrix_lineage: FeatureMatrixManifestLineage | None = None
    if matrix_manifest_path.is_file():
        matrix_lineage = verify_feature_matrix_manifest(
            matrix_manifest_path,
            expected_data_manifest_sha256=expected_data_manifest_sha256,
            expected_registry_version=registry.version,
            expected_registry_schema_hash=registry.schema_hash,
        )

    feat_lineage = build_feature_list_lineage(feature_columns, step=step, registry=registry)
    feat_cols = feat_lineage.feature_columns

    # Validate full Parquet column headers before projection so forbidden columns
    # can never hide uninspected inside a feature Parquet file.
    feature_parts: list[pl.DataFrame] = []
    projected_feature_cols = [FLIGHT_KEY_COLUMN, *feat_cols]
    for path in (train_path, bridge_path, val_path):
        lf = pl.scan_parquet(path)
        schema_names = lf.collect_schema().names()
        registry.validate_column_names(
            schema_names,
            step=FeatureStep.STEP_3_WEATHER_METAR,
            allow_flight_key=True,
        )
        feature_parts.append(lf.select(projected_feature_cols).collect())

    features_df = pl.concat(feature_parts, how="vertical").rechunk()

    target_lf = pl.scan_parquet(targets_path)
    target_schema_names = target_lf.collect_schema().names()
    target_select = [FLIGHT_KEY_COLUMN, "dep_sched_utc", "arr_act_utc", target_column.value]
    if "split_partition" in target_schema_names:
        target_select.append("split_partition")
    missing_target_cols = [c for c in target_select if c not in target_schema_names]
    if missing_target_cols:
        raise InvalidSnapshotError(
            f"Targets Parquet {targets_path} is missing column(s): "
            f"{', '.join(missing_target_cols)}."
        )
    targets_df = target_lf.select(target_select).collect()

    return validate_development_frames(
        features_df,
        targets_df,
        feature_columns=feat_cols,
        target_column=target_column,
        step=step,
        registry=registry,
        feature_matrix_lineage=matrix_lineage,
    )


def evaluate_rolling_origin_oof(
    oof: OutOfFoldPredictions,
    *,
    top_fraction: float = DEFAULT_PRECISION_AT_K_FRACTION,
    ece_n_bins: int = DEFAULT_ECE_N_BINS,
) -> EvaluationMetricBundle:
    """Evaluate pooled 2025 out-of-fold predictions using the canonical metric protocol."""
    return evaluate_binary_predictions(
        oof.y_true,
        oof.raw_prob,
        causal_reference_prevalence=oof.prior_train_prevalence,
        brt_dates=oof.dep_date_brt,
        tie_breaker_keys=oof.flight_keys,
        top_fraction=top_fraction,
        ece_n_bins=ece_n_bins,
    )


def _train_and_score_single_fold(
    aligned_df: pl.DataFrame,
    fold_spec: RollingOriginFoldSpec,
    *,
    config: RollingOriginConfig,
) -> tuple[RollingOriginFoldLogRecord, dict[str, Any], npt.NDArray[np.float64] | None]:
    """Train one dual-purged CPU LightGBM fold and return metrics, OOF payload, and gain."""
    t0 = time.perf_counter()
    if config.training_label_lag > timedelta(0):
        lagged_purge_spec = PurgeWindowSpec(
            eval_start_utc=fold_spec.val_start_utc - config.training_label_lag,
            departure_purge_horizon=DEFAULT_DEPARTURE_PURGE_HORIZON,
        )
        t_mat = materialize_purged_training_window(
            aligned_df,
            purge_spec=lagged_purge_spec,
            window_start_utc=fold_spec.train_start_utc,
            label=f"lagged_fold_{fold_spec.fold_index:02d}_{fold_spec.fold_label}",
        )
        fold_train_df = t_mat.train_df
        fold_val_df = aligned_df.filter(
            (pl.col("dep_sched_utc") >= _utc_lit(fold_spec.val_start_utc))
            & (pl.col("dep_sched_utc") < _utc_lit(fold_spec.val_end_utc))
        )
        dep_cutoff_iso = lagged_purge_spec.departure_cutoff_utc.isoformat()
        arr_cutoff_iso = lagged_purge_spec.arrival_completion_cutoff_utc.isoformat()
    else:
        fold_data = materialize_rolling_origin_fold(aligned_df, fold_spec)
        t_mat = fold_data.train_materialization
        fold_train_df = fold_data.train_df
        fold_val_df = fold_data.val_df
        dep_cutoff_iso = fold_spec.train_departure_end_utc.isoformat()
        arr_cutoff_iso = fold_spec.train_arrival_cutoff_utc.isoformat()

    if fold_train_df.height == 0:
        raise SplitLeakageError(
            f"Rolling-origin fold {fold_spec.fold_label!r} has 0 causally eligible training rows."
        )
    if fold_val_df.height == 0:
        raise SplitLeakageError(
            f"Rolling-origin fold {fold_spec.fold_label!r} has 0 validation rows."
        )

    # Hard check: zero key overlap and zero 2026 rows in validation fold.
    val_holdout_leaks = fold_val_df.filter(
        pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_START_UTC)
    ).height
    if val_holdout_leaks > 0:
        raise SplitLeakageError(
            f"Fold {fold_spec.fold_label!r} validation split leaked {val_holdout_leaks} "
            "holdout row(s) >= HOLDOUT_START_UTC."
        )

    y_train = fold_train_df["_target"].to_numpy().astype(np.int32)
    y_val = fold_val_df["_target"].to_numpy().astype(np.int8)
    train_prevalence = float(np.mean(y_train.astype(np.float64)))

    feat_cols = config.resolved_feature_columns
    cat_cols = config.resolved_categorical_columns

    # Fold-scoped categorical vocabulary fitted strictly on fold_train_df.
    encoder = CategoricalVocabEncoder.fit(
        fold_train_df,
        feature_columns=feat_cols,
        categorical_columns=cat_cols,
    )
    x_train = encoder.transform(fold_train_df)
    x_val = encoder.transform(fold_val_df)

    lgbm_train_params = config.build_lgbm_train_params(train_rows=fold_train_df.height)

    train_dataset = lgb.Dataset(
        x_train,
        label=y_train,
        feature_name=list(feat_cols),
        categorical_feature=list(cat_cols),
        free_raw_data=True,
    )
    # Never pass valid_sets: zero validation-fold early stopping / peeking.
    booster = lgb.train(
        lgbm_train_params,
        train_dataset,
        num_boost_round=config.num_boost_round,
    )

    fold_gain: npt.NDArray[np.float64] | None = None
    if config.collect_gain_importance:
        raw_gain = np.asarray(
            booster.feature_importance(importance_type="gain"),
            dtype=np.float64,
        )
        total_gain = float(np.sum(raw_gain))
        fold_gain = raw_gain / total_gain if total_gain > 0.0 else np.zeros_like(raw_gain)

    val_raw_scores = np.asarray(booster.predict(x_val, raw_score=True), dtype=np.float64)
    val_probs = np.clip(np.asarray(booster.predict(x_val), dtype=np.float64), 0.0, 1.0)
    train_seconds = time.perf_counter() - t0

    val_keys = fold_val_df[FLIGHT_KEY_COLUMN].to_numpy().astype(np.str_)
    val_days = fold_val_df["_dep_date_brt_str"].to_numpy().astype(np.str_)
    val_dep_utc = fold_val_df["dep_sched_utc"]
    val_arr_utc = fold_val_df["arr_act_utc"]

    fold_metrics = evaluate_binary_predictions(
        y_val,
        val_probs,
        causal_reference_prevalence=train_prevalence,
        brt_dates=val_days,
        tie_breaker_keys=val_keys,
        top_fraction=config.top_fraction,
        ece_n_bins=config.ece_n_bins,
    )

    record = RollingOriginFoldLogRecord(
        fold_index=fold_spec.fold_index,
        fold_label=fold_spec.fold_label,
        train_start_utc=fold_spec.train_start_utc.isoformat(),
        departure_cutoff_utc=dep_cutoff_iso,
        arrival_completion_cutoff_utc=arr_cutoff_iso,
        val_start_utc=fold_spec.val_start_utc.isoformat(),
        val_end_utc=fold_spec.val_end_utc.isoformat(),
        train_rows=t_mat.train_count,
        purged_by_departure=t_mat.purged_by_departure_count,
        purged_by_arrival_tail=t_mat.purged_by_arrival_tail_count,
        train_prevalence=train_prevalence,
        train_seconds=train_seconds,
        metrics=fold_metrics,
    )

    oof_chunk: dict[str, Any] = {
        "arr_act_utc": val_arr_utc,
        "dep_date_brt": val_days,
        "dep_sched_utc": val_dep_utc,
        "flight_keys": val_keys,
        "fold_indices": np.full(y_val.size, fold_spec.fold_index, dtype=np.int16),
        "fold_labels": np.repeat(
            np.array([fold_spec.fold_label], dtype=np.str_),
            y_val.size,
        ),
        "prior_train_prevalence": np.full(y_val.size, train_prevalence, dtype=np.float64),
        "raw_prob": val_probs,
        "raw_score": val_raw_scores,
        "y_true": y_val,
    }
    return record, oof_chunk, fold_gain


def run_rolling_origin_validation(
    features_df: pl.DataFrame,
    targets_df: pl.DataFrame,
    *,
    config: RollingOriginConfig,
    feature_matrix_lineage: FeatureMatrixManifestLineage | None = None,
    repo_root: Path | None = None,
) -> RollingOriginRunResult:
    """Execute 12-fold 2025 CPU LightGBM rolling-origin validation on validated frames."""
    resolved_root = (repo_root if repo_root is not None else Path.cwd()).resolve()
    dataset = validate_development_frames(
        features_df,
        targets_df,
        feature_columns=config.resolved_feature_columns,
        target_column=config.target_column,
        step=config.step,
        registry=config.registry,
        feature_matrix_lineage=feature_matrix_lineage,
    )
    return _run_rolling_origin_on_dataset(
        dataset,
        config=config,
        repo_root=resolved_root,
    )


def run_rolling_origin_from_processed(
    processed_dir: Path,
    *,
    config: RollingOriginConfig,
    repo_root: Path | None = None,
) -> RollingOriginRunResult:
    """Load ``data/processed/`` fail-closed and execute the 12-fold 2025 harness."""
    resolved_root = (repo_root if repo_root is not None else Path.cwd()).resolve()
    manifest_path = (
        config.manifest_path
        if config.manifest_path is not None
        else resolved_root / DEFAULT_MANIFEST_REL_PATH
    )

    expected_manifest_sha: str | None = None
    if config.tracking_uri is not None or manifest_path.is_file():
        expected_manifest_sha = load_data_manifest_lineage(manifest_path).manifest_sha256

    dataset = load_processed_development_dataset(
        processed_dir,
        feature_columns=config.resolved_feature_columns,
        target_column=config.target_column,
        step=config.step,
        registry=config.registry,
        expected_data_manifest_sha256=expected_manifest_sha,
    )

    # Split aligned_df back cleanly to pass through run_rolling_origin_validation?
    # Better: avoid redundant join by calling shared core directly!
    return _run_rolling_origin_on_dataset(
        dataset,
        config=config,
        repo_root=resolved_root,
    )


def run_rolling_origin_on_dataset(
    dataset: ProcessedDevelopmentDataset,
    *,
    config: RollingOriginConfig,
    repo_root: Path | None = None,
) -> RollingOriginRunResult:
    """Execute 12-fold 2025 rolling-origin validation over an already-validated dataset."""
    resolved_root = (repo_root if repo_root is not None else Path.cwd()).resolve()
    return _run_rolling_origin_on_dataset(
        dataset,
        config=config,
        repo_root=resolved_root,
    )


def _run_rolling_origin_on_dataset(
    dataset: ProcessedDevelopmentDataset,
    *,
    config: RollingOriginConfig,
    repo_root: Path,
) -> RollingOriginRunResult:
    """Shared internal runner over an already-validated ``ProcessedDevelopmentDataset``."""
    total_start = time.perf_counter()

    feature_lineage = build_feature_list_lineage(
        config.resolved_feature_columns,
        step=config.step,
        registry=config.registry,
    )
    git_lineage = resolve_git_lineage(repo_root)

    data_manifest_lineage: DataManifestLineage | None = None
    if config.tracking_uri is not None:
        manifest_path = (
            config.manifest_path
            if config.manifest_path is not None
            else repo_root / DEFAULT_MANIFEST_REL_PATH
        )
        data_manifest_lineage = load_data_manifest_lineage(manifest_path)
    elif config.manifest_path is not None and config.manifest_path.is_file():
        data_manifest_lineage = load_data_manifest_lineage(config.manifest_path)

    fold_specs = build_2025_rolling_origin_fold_specs()
    assert len(fold_specs) == ROLLING_ORIGIN_FOLD_COUNT

    fold_records: list[RollingOriginFoldLogRecord] = []
    oof_chunks: list[dict[str, Any]] = []
    fold_gains: list[npt.NDArray[np.float64]] = []

    for spec in fold_specs:
        record, chunk, fold_gain = _train_and_score_single_fold(
            dataset.aligned_df,
            spec,
            config=config,
        )
        fold_records.append(record)
        oof_chunks.append(chunk)
        if fold_gain is not None:
            fold_gains.append(fold_gain)
        gc.collect()

    mean_gain_map: dict[str, float] | None = None
    if fold_gains:
        mean_gain = np.mean(np.vstack(fold_gains), axis=0)
        mean_gain_map = {
            col: float(val)
            for col, val in zip(config.resolved_feature_columns, mean_gain.tolist(), strict=True)
        }

    oof = OutOfFoldPredictions(
        flight_keys=np.concatenate([c["flight_keys"] for c in oof_chunks]),
        fold_indices=np.concatenate([c["fold_indices"] for c in oof_chunks]),
        fold_labels=np.concatenate([c["fold_labels"] for c in oof_chunks]),
        dep_sched_utc=pl.concat([c["dep_sched_utc"] for c in oof_chunks]),
        arr_act_utc=pl.concat([c["arr_act_utc"] for c in oof_chunks]),
        dep_date_brt=np.concatenate([c["dep_date_brt"] for c in oof_chunks]),
        y_true=np.concatenate([c["y_true"] for c in oof_chunks]),
        raw_prob=np.concatenate([c["raw_prob"] for c in oof_chunks]),
        raw_score=np.concatenate([c["raw_score"] for c in oof_chunks]),
        prior_train_prevalence=np.concatenate([c["prior_train_prevalence"] for c in oof_chunks]),
    )

    expected_val_2025_rows = dataset.aligned_df.filter(
        (pl.col("dep_sched_utc") >= _utc_lit(VALIDATION_START_UTC))
        & (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_START_UTC))
    ).height
    if oof.row_count != expected_val_2025_rows:
        raise SplitLeakageError(
            f"OOF row count ({oof.row_count}) does not match 2025 validation partition "
            f"({expected_val_2025_rows})."
        )
    if np.unique(oof.flight_keys).size != oof.row_count:
        raise SplitLeakageError("Duplicate flight_keys detected across 2025 OOF predictions.")

    pooled_metrics = evaluate_rolling_origin_oof(
        oof,
        top_fraction=config.top_fraction,
        ece_n_bins=config.ece_n_bins,
    )

    mlflow_summary: LoggedRunSummary | None = None
    if config.tracking_uri is not None:
        assert data_manifest_lineage is not None
        tracker = Mlflow3SqliteTracker(
            config.tracking_uri,
            base_dir=repo_root,
            artifact_root=config.artifact_root,
        )
        run_name = (
            config.run_name
            if config.run_name is not None
            else (
                f"lgbm_{config.step.value}_{config.target_column.value}"
                f"_seed{config.seed}_r{config.num_boost_round}"
            )
        )
        logged_params: dict[str, Any] = {
            "arrival_cutoff_hours": CAUSAL_CUTOFF_HOURS,
            "departure_purge_hours": DEFAULT_DEPARTURE_PURGE_HOURS,
            "history_lag_days": config.history_lag.total_seconds() / 86_400.0,
            "num_boost_round": config.num_boost_round,
            "num_threads": config.num_threads,
            "seed": config.seed,
            "training_label_lag_days": config.training_label_lag.total_seconds() / 86_400.0,
            "valid_sets_early_stopping": False,
        }
        canonical_lgbm = config.build_lgbm_train_params(train_rows=1_000_000)
        for k, v in sorted(canonical_lgbm.items()):
            logged_params[f"lgbm.{k}"] = v

        mlflow_summary = log_rolling_origin_run(
            tracker=tracker,
            experiment_name=config.experiment_name,
            run_name=run_name,
            model_family="lightgbm_cpu_gbdt",
            target_column=config.target_column.value,
            params=logged_params,
            fold_records=fold_records,
            pooled_metrics=pooled_metrics,
            feature_lineage=feature_lineage,
            data_manifest_lineage=data_manifest_lineage,
            git_lineage=git_lineage,
            feature_matrix_lineage=dataset.feature_matrix_lineage,
            extra_tags=config.extra_tags,
            holdout_rows_accessed=0,
        )

    total_elapsed = time.perf_counter() - total_start
    return RollingOriginRunResult(
        config=config,
        feature_lineage=feature_lineage,
        data_manifest_lineage=data_manifest_lineage,
        feature_matrix_lineage=dataset.feature_matrix_lineage,
        git_lineage=git_lineage,
        fold_records=tuple(fold_records),
        pooled_metrics=pooled_metrics,
        oof=oof,
        holdout_rows_accessed=0,
        total_elapsed_seconds=total_elapsed,
        mlflow_run=mlflow_summary,
        mean_normalized_gain_importance=mean_gain_map,
    )
