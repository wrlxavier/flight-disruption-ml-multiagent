"""2025 sensitivity benchmark for the ~27-day ANAC VRA publication lag (`M1-05`).

Measures on the 2025 rolling-origin validation window (`769,429` clean flights
across 12 expanding monthly folds, **zero 2026 holdout rows loaded**) how
predictive ranking and probability calibration change when historical delay and
cancellation features — and monthly retraining folds — honor the 27-day ANAC
VRA publication lag versus a same-day live operational status feed:

1. **Step 0 (Zero-ML Causal Historical-Rate Baselines):**
   Evaluates ``route_sev60_rate_30d``, ``route_sev60_rate_expanding``, and a
   50/50 ``route_sev60_rate_30d + airline_sev60_rate_30d`` blend directly as
   probability forecasts at ``history_lag = 0 d`` vs. ``history_lag = 27 d``.

2. **Step 1 (Untuned CPU LightGBM on the Frozen 38-Feature Step 1 Catalog):**
   - **Regime A (``0 d`` Live Status Feed Baseline):** ``history_lag = 0 d``
     (with the mandatory ``48 h`` cancellation resolution buffer) and ``M1-04``
     ``48 h`` + arrival-cutoff fold purges.
   - **Regime B (``27 d`` Feature-History Lag Only):** ``history_lag = 27 d``
     applied consistently to both training and validation rows while holding
     fold training memberships identical to Regime A (isolating pure
     feature-history staleness without train/serve skew).
   - **Regime C (``27 d`` Full VRA-Only Lag):** ``history_lag = 27 d`` on both
     training and validation rows, **plus** ``27 d`` publication lag on each
     monthly fold's training set via ``M1-04``'s :class:`PurgeWindowSpec`:
     ``PurgeWindowSpec(eval_start_utc=val_start_utc - 27d, departure_purge_horizon=48h)``
     (i.e. ``dep_sched_utc < val_start_utc - 27 d - 48 h`` and
     ``arr_act_utc <= val_start_utc - 27 d - 2 h``), eliminating boundary
     right-censoring bias while avoiding duplicated purge logic.

Anti-peeking guarantees:
- Fixed default untuned LightGBM parameters (no 2025 hyperparameter tuning).
- Validation folds are **never** passed in ``valid_sets`` (no early stopping).
- Categorical vocabularies are fitted strictly per fold on that fold's training
  split; unseen validation categories map to ``np.nan`` (native LightGBM missing
  category handling with ``verbose=-1``).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import polars as pl

from flight_ml.domain import (
    ANAC_VRA_PUBLICATION_LAG,
    ANAC_VRA_PUBLICATION_LAG_DAYS,
    CANCELLATION_RESOLUTION_BUFFER_HOURS,
    DEFAULT_DEPARTURE_PURGE_HORIZON,
    HOLDOUT_START_UTC,
    LIVE_FEED_LAG,
    SEVERE_DELAY_60_THRESHOLD_MIN,
    TRAIN_START_UTC,
    PurgeWindowSpec,
    RollingOriginFoldSpec,
    SplitLeakageError,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import (
    AERODROMES_BR_FILENAME,
    HOLIDAYS_BR_FILENAME,
)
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
    brier_score,
    brier_skill_score,
    expected_calibration_error,
    mean_daily_precision_at_k_fraction,
    pr_auc_average_precision,
    precision_at_k_fraction,
    roc_auc_score_binary,
)
from flight_ml.infrastructure.features import (
    SNAPSHOT_HISTORICAL_CANCELLATION_RATE_COLUMN,
    STEP1_CATEGORICAL_FEATURES,
    STEP1_FEATURE_COLUMNS,
    STEP1_NUMERIC_FEATURES,
    assemble_step1_features,
    build_historical_rate_index,
)

LAG_SENSITIVITY_REPORT_FILENAME = "lag_sensitivity_2025_report.json"

DEFAULT_UNTUNED_LGBM_NUM_BOOST_ROUND: int = 200
DEFAULT_UNTUNED_LGBM_LEARNING_RATE: float = 0.05
DEFAULT_UNTUNED_LGBM_NUM_LEAVES: int = 31
DEFAULT_UNTUNED_LGBM_MIN_DATA_IN_LEAF: int = 50
DEFAULT_UNTUNED_LGBM_SEED: int = 20261226
DEFAULT_UNTUNED_LGBM_THREADS: int = 4

_UTC_TO_BRT_OFFSET = "-3h"


def _utc_lit(ts: datetime) -> pl.Expr:
    return pl.lit(ts, dtype=pl.Datetime("us", "UTC"))


@dataclass(frozen=True)
class FoldMetricSummary:
    """Out-of-fold validation metrics for a single monthly 2025 fold."""

    fold_index: int
    fold_label: str
    train_rows: int
    val_rows: int
    train_prevalence: float
    val_prevalence: float
    roc_auc: float
    pr_auc: float
    brier: float
    bss_vs_prior_train: float
    ece_uniform_10: float
    ece_quantile_10: float
    precision_at_5pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "brier": self.brier,
            "bss_vs_prior_train": self.bss_vs_prior_train,
            "ece_quantile_10": self.ece_quantile_10,
            "ece_uniform_10": self.ece_uniform_10,
            "fold_index": self.fold_index,
            "fold_label": self.fold_label,
            "pr_auc": self.pr_auc,
            "precision_at_5pct": self.precision_at_5pct,
            "roc_auc": self.roc_auc,
            "train_prevalence": self.train_prevalence,
            "train_rows": self.train_rows,
            "val_prevalence": self.val_prevalence,
            "val_rows": self.val_rows,
        }


@dataclass(frozen=True)
class RegimeEvaluationSummary:
    """Pooled 2025 validation metrics (plus optional per-fold dispersion)."""

    regime_id: str
    description: str
    model_family: str
    history_lag_days: int
    training_label_lag_days: int
    val_rows: int
    val_positives: int
    val_prevalence: float
    roc_auc: float
    pr_auc: float
    pr_auc_lift: float
    brier: float
    bss_vs_causal_prior_train: float
    bss_vs_realized_2025: float
    ece_uniform_10: float
    ece_quantile_10: float
    precision_at_5pct_pooled: float
    precision_at_5pct_mean_daily_brt: float
    fold_roc_auc_std: float | None = None
    fold_pr_auc_std: float | None = None
    per_fold: tuple[FoldMetricSummary, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "brier": self.brier,
            "bss_vs_causal_prior_train": self.bss_vs_causal_prior_train,
            "bss_vs_realized_2025": self.bss_vs_realized_2025,
            "description": self.description,
            "ece_quantile_10": self.ece_quantile_10,
            "ece_uniform_10": self.ece_uniform_10,
            "fold_pr_auc_std": self.fold_pr_auc_std,
            "fold_roc_auc_std": self.fold_roc_auc_std,
            "history_lag_days": self.history_lag_days,
            "model_family": self.model_family,
            "per_fold": [f.to_dict() for f in self.per_fold],
            "pr_auc": self.pr_auc,
            "pr_auc_lift": self.pr_auc_lift,
            "precision_at_5pct_mean_daily_brt": self.precision_at_5pct_mean_daily_brt,
            "precision_at_5pct_pooled": self.precision_at_5pct_pooled,
            "regime_id": self.regime_id,
            "roc_auc": self.roc_auc,
            "training_label_lag_days": self.training_label_lag_days,
            "val_positives": self.val_positives,
            "val_prevalence": self.val_prevalence,
            "val_rows": self.val_rows,
        }


@dataclass(frozen=True)
class LagDeltaSummary:
    """Metric deltas comparing a 27-day lagged regime against its 0-day baseline."""

    comparison_id: str
    baseline_regime_id: str
    lagged_regime_id: str
    delta_roc_auc: float
    delta_pr_auc: float
    delta_brier: float
    delta_bss_vs_causal_prior_train: float
    delta_bss_vs_realized_2025: float
    delta_ece_uniform_10: float
    delta_ece_quantile_10: float
    delta_precision_at_5pct_pooled: float
    delta_precision_at_5pct_mean_daily_brt: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_regime_id": self.baseline_regime_id,
            "comparison_id": self.comparison_id,
            "delta_brier": self.delta_brier,
            "delta_bss_vs_causal_prior_train": self.delta_bss_vs_causal_prior_train,
            "delta_bss_vs_realized_2025": self.delta_bss_vs_realized_2025,
            "delta_ece_quantile_10": self.delta_ece_quantile_10,
            "delta_ece_uniform_10": self.delta_ece_uniform_10,
            "delta_pr_auc": self.delta_pr_auc,
            "delta_precision_at_5pct_mean_daily_brt": self.delta_precision_at_5pct_mean_daily_brt,
            "delta_precision_at_5pct_pooled": self.delta_precision_at_5pct_pooled,
            "delta_roc_auc": self.delta_roc_auc,
            "lagged_regime_id": self.lagged_regime_id,
        }


@dataclass(frozen=True)
class LagSensitivityStudyReport:
    """Complete 2025 27-day lag sensitivity report across Step 0 and Step 1."""

    development_clean_rows: int
    development_scheduled_rows: int
    validation_2025_rows: int
    validation_2025_positives: int
    validation_2025_prevalence: float
    holdout_rows_accessed: int
    publication_lag_days: int
    cancellation_min_resolution_buffer_hours: int
    step1_feature_columns: tuple[str, ...]
    step1_categorical_features: tuple[str, ...]
    snapshot_historical_cancellation_rate_column: str
    lgbm_params: dict[str, Any]
    ece_bin_count: int
    ece_reported_strategies: tuple[str, str]
    regimes: tuple[RegimeEvaluationSummary, ...]
    deltas: tuple[LagDeltaSummary, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cancellation_min_resolution_buffer_hours": (
                self.cancellation_min_resolution_buffer_hours
            ),
            "deltas": [d.to_dict() for d in self.deltas],
            "development_clean_rows": self.development_clean_rows,
            "development_scheduled_rows": self.development_scheduled_rows,
            "ece_bin_count": self.ece_bin_count,
            "ece_reported_strategies": list(self.ece_reported_strategies),
            "holdout_rows_accessed": self.holdout_rows_accessed,
            "lgbm_params": dict(sorted(self.lgbm_params.items())),
            "publication_lag_days": self.publication_lag_days,
            "regimes": [r.to_dict() for r in self.regimes],
            "snapshot_historical_cancellation_rate_column": (
                self.snapshot_historical_cancellation_rate_column
            ),
            "step1_categorical_features": list(self.step1_categorical_features),
            "step1_feature_columns": list(self.step1_feature_columns),
            "step1_feature_count": len(self.step1_feature_columns),
            "validation_2025_positives": self.validation_2025_positives,
            "validation_2025_prevalence": self.validation_2025_prevalence,
            "validation_2025_rows": self.validation_2025_rows,
        }

    def format_text(self) -> str:
        lines: list[str] = [
            "=== [M1-05] 2025 Sensitivity Study: 0-Day Live Feed vs. 27-Day ANAC VRA Lag ===",
            (
                f"Development rows (2023-2025 only): clean={self.development_clean_rows:,} | "
                f"scheduled={self.development_scheduled_rows:,} | "
                f"2026 holdout rows accessed={self.holdout_rows_accessed}"
            ),
            (
                f"2025 Validation (12 folds): rows={self.validation_2025_rows:,} | "
                f"y_sev60 positives={self.validation_2025_positives:,} "
                f"({self.validation_2025_prevalence * 100.0:.4f}%)"
            ),
            (
                f"Step 1 frozen catalog: {len(self.step1_feature_columns)} features "
                f"({len(self.step1_categorical_features)} categorical) | "
                f"ContextSnapshot cancel col={self.snapshot_historical_cancellation_rate_column}"
            ),
            (
                "Cancellation resolution buffer: "
                f"min {self.cancellation_min_resolution_buffer_hours}h "
                f"| ANAC publication lag: {self.publication_lag_days}d | "
                f"ECE bins={self.ece_bin_count} ({'/'.join(self.ece_reported_strategies)})"
            ),
            "",
            "--- Pooled 2025 Out-of-Fold Performance (y_sev60: arr_delay_min > 60) ---",
            (
                f"  {'Regime':<32} {'HistLag':>7} {'TrnLag':>6} {'ROC-AUC':>8} "
                f"{'PR-AUC':>8} {'P@5%Pool':>9} {'P@5%Day':>8} {'Brier':>9} "
                f"{'BSS(Pri)':>9} {'BSS(25)':>9} {'ECE(Uni)':>9} {'ECE(Qnt)':>9}"
            ),
        ]
        for r in self.regimes:
            lines.append(
                f"  {r.regime_id:<32} {r.history_lag_days:>6}d {r.training_label_lag_days:>5}d "
                f"{r.roc_auc:>8.4f} {r.pr_auc:>8.4f} "
                f"{r.precision_at_5pct_pooled * 100.0:>8.2f}% "
                f"{r.precision_at_5pct_mean_daily_brt * 100.0:>7.2f}% "
                f"{r.brier:>9.5f} {r.bss_vs_causal_prior_train:>+9.4f} "
                f"{r.bss_vs_realized_2025:>+9.4f} "
                f"{r.ece_uniform_10:>9.5f} {r.ece_quantile_10:>9.5f}"
            )

        lines.extend(
            [
                "",
                "--- 27-Day Lag Degradation Deltas (Lagged minus 0-Day Live-Feed Baseline) ---",
                (
                    f"  {'Comparison':<36} {'dROC-AUC':>9} {'dPR-AUC':>9} "
                    f"{'dP@5%Pool':>10} {'dP@5%Day':>9} {'dBrier':>10} "
                    f"{'dBSS(Pri)':>10} {'dBSS(25)':>9}"
                ),
            ]
        )
        for d in self.deltas:
            lines.append(
                f"  {d.comparison_id:<36} {d.delta_roc_auc:>+9.4f} {d.delta_pr_auc:>+9.4f} "
                f"{d.delta_precision_at_5pct_pooled * 100.0:>+9.2f}pp "
                f"{d.delta_precision_at_5pct_mean_daily_brt * 100.0:>+8.2f}pp "
                f"{d.delta_brier:>+10.5f} {d.delta_bss_vs_causal_prior_train:>+10.4f} "
                f"{d.delta_bss_vs_realized_2025:>+9.4f}"
            )
        return "\n".join(lines)


def _compute_delta(
    comparison_id: str,
    baseline: RegimeEvaluationSummary,
    lagged: RegimeEvaluationSummary,
) -> LagDeltaSummary:
    return LagDeltaSummary(
        comparison_id=comparison_id,
        baseline_regime_id=baseline.regime_id,
        lagged_regime_id=lagged.regime_id,
        delta_roc_auc=lagged.roc_auc - baseline.roc_auc,
        delta_pr_auc=lagged.pr_auc - baseline.pr_auc,
        delta_brier=lagged.brier - baseline.brier,
        delta_bss_vs_causal_prior_train=(
            lagged.bss_vs_causal_prior_train - baseline.bss_vs_causal_prior_train
        ),
        delta_bss_vs_realized_2025=(lagged.bss_vs_realized_2025 - baseline.bss_vs_realized_2025),
        delta_ece_uniform_10=lagged.ece_uniform_10 - baseline.ece_uniform_10,
        delta_ece_quantile_10=lagged.ece_quantile_10 - baseline.ece_quantile_10,
        delta_precision_at_5pct_pooled=(
            lagged.precision_at_5pct_pooled - baseline.precision_at_5pct_pooled
        ),
        delta_precision_at_5pct_mean_daily_brt=(
            lagged.precision_at_5pct_mean_daily_brt - baseline.precision_at_5pct_mean_daily_brt
        ),
    )


def _encode_fold_matrices(
    train_features_df: pl.DataFrame,
    val_features_df: pl.DataFrame,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Encode fold train/val matrices into float64 NumPy with fold-scoped categoricals.

    Unseen validation categories (and nulls) map strictly to ``np.nan`` so
    LightGBM uses its native missing-category handling without negative-code
    warnings or validation vocabulary leakage.
    """
    n_features = len(STEP1_FEATURE_COLUMNS)
    x_train = np.empty((train_features_df.height, n_features), dtype=np.float64)
    x_val = np.empty((val_features_df.height, n_features), dtype=np.float64)

    cat_set = frozenset(STEP1_CATEGORICAL_FEATURES)
    for col_idx, col_name in enumerate(STEP1_FEATURE_COLUMNS):
        if col_name in cat_set:
            vocab_list = (
                train_features_df.select(pl.col(col_name))
                .filter(pl.col(col_name).is_not_null())
                .unique()
                .sort(col_name)[col_name]
                .to_list()
            )
            vocab_map = {str(token): float(i) for i, token in enumerate(vocab_list)}

            tr_mapped = (
                train_features_df.select(
                    pl.col(col_name).replace_strict(
                        vocab_map,
                        default=None,
                        return_dtype=pl.Float64,
                    )
                )[col_name]
                .fill_null(float("nan"))
                .to_numpy()
            )
            va_mapped = (
                val_features_df.select(
                    pl.col(col_name).replace_strict(
                        vocab_map,
                        default=None,
                        return_dtype=pl.Float64,
                    )
                )[col_name]
                .fill_null(float("nan"))
                .to_numpy()
            )
            x_train[:, col_idx] = tr_mapped
            x_val[:, col_idx] = va_mapped
        else:
            x_train[:, col_idx] = (
                train_features_df[col_name].cast(pl.Float64).fill_null(float("nan")).to_numpy()
            )
            x_val[:, col_idx] = (
                val_features_df[col_name].cast(pl.Float64).fill_null(float("nan")).to_numpy()
            )

    assert col_idx + 1 == len(STEP1_CATEGORICAL_FEATURES) + len(STEP1_NUMERIC_FEATURES)
    return x_train, x_val


def _summarize_pooled_predictions(
    *,
    regime_id: str,
    description: str,
    model_family: str,
    history_lag_days: int,
    training_label_lag_days: int,
    y_true: npt.NDArray[np.int8],
    y_prob: npt.NDArray[np.float64],
    prior_train_prev_per_row: npt.NDArray[np.float64],
    flight_keys: npt.NDArray[np.str_],
    brt_dates: npt.NDArray[np.str_],
    per_fold: tuple[FoldMetricSummary, ...] = (),
) -> RegimeEvaluationSummary:
    val_rows = int(y_true.size)
    val_pos = int(np.sum(y_true == 1))
    val_prev = float(val_pos) / float(val_rows)

    roc = roc_auc_score_binary(y_true, y_prob)
    pr = pr_auc_average_precision(y_true, y_prob)
    brier = brier_score(y_true, y_prob)
    bss_prior = brier_skill_score(
        y_true,
        y_prob,
        reference_prevalence=prior_train_prev_per_row,
    )
    bss_2025 = brier_skill_score(y_true, y_prob, reference_prevalence=val_prev)
    ece_uni = expected_calibration_error(y_true, y_prob, n_bins=10, strategy="uniform")
    ece_qnt = expected_calibration_error(y_true, y_prob, n_bins=10, strategy="quantile")
    p5_pool = precision_at_k_fraction(
        y_true,
        y_prob,
        top_fraction=0.05,
        tie_breaker_keys=flight_keys,
    )
    p5_daily = mean_daily_precision_at_k_fraction(
        y_true,
        y_prob,
        brt_dates,
        top_fraction=0.05,
        tie_breaker_keys=flight_keys,
    )

    fold_roc_std: float | None = None
    fold_pr_std: float | None = None
    if per_fold:
        fold_roc_std = float(np.std([f.roc_auc for f in per_fold], ddof=0))
        fold_pr_std = float(np.std([f.pr_auc for f in per_fold], ddof=0))

    return RegimeEvaluationSummary(
        regime_id=regime_id,
        description=description,
        model_family=model_family,
        history_lag_days=history_lag_days,
        training_label_lag_days=training_label_lag_days,
        val_rows=val_rows,
        val_positives=val_pos,
        val_prevalence=val_prev,
        roc_auc=roc,
        pr_auc=pr,
        pr_auc_lift=pr / val_prev if val_prev > 0.0 else 0.0,
        brier=brier,
        bss_vs_causal_prior_train=bss_prior,
        bss_vs_realized_2025=bss_2025,
        ece_uniform_10=ece_uni,
        ece_quantile_10=ece_qnt,
        precision_at_5pct_pooled=p5_pool,
        precision_at_5pct_mean_daily_brt=p5_daily,
        fold_roc_auc_std=fold_roc_std,
        fold_pr_auc_std=fold_pr_std,
        per_fold=per_fold,
    )


def _evaluate_step1_lgbm_regime(
    *,
    regime_id: str,
    description: str,
    history_lag_days: int,
    training_label_lag_days: int,
    use_27d_fold_purge: bool,
    dev_with_features_df: pl.DataFrame,
    fold_specs: tuple[RollingOriginFoldSpec, ...],
    num_boost_round: int,
    num_threads: int,
    seed: int,
) -> RegimeEvaluationSummary:
    pooled_y_parts: list[npt.NDArray[np.int8]] = []
    pooled_prob_parts: list[npt.NDArray[np.float64]] = []
    pooled_prior_parts: list[npt.NDArray[np.float64]] = []
    pooled_key_parts: list[npt.NDArray[np.str_]] = []
    pooled_day_parts: list[npt.NDArray[np.str_]] = []
    fold_summaries: list[FoldMetricSummary] = []

    for spec in fold_specs:
        if use_27d_fold_purge:
            # Reuse M1-04 PurgeWindowSpec with 48h departure buffer on top of 27d lag
            # to eliminate boundary right-censoring bias.
            lagged_purge_spec = PurgeWindowSpec(
                eval_start_utc=spec.val_start_utc - ANAC_VRA_PUBLICATION_LAG,
                departure_purge_horizon=DEFAULT_DEPARTURE_PURGE_HORIZON,
            )
            train_mat = materialize_purged_training_window(
                dev_with_features_df,
                purge_spec=lagged_purge_spec,
                window_start_utc=spec.train_start_utc,
                label=f"{regime_id}_fold_{spec.fold_index:02d}_{spec.fold_label}",
            )
            fold_train_df = train_mat.train_df
            fold_val_df = dev_with_features_df.filter(
                (pl.col("dep_sched_utc") >= _utc_lit(spec.val_start_utc))
                & (pl.col("dep_sched_utc") < _utc_lit(spec.val_end_utc))
            )
        else:
            fold_data = materialize_rolling_origin_fold(dev_with_features_df, spec)
            fold_train_df = fold_data.train_df
            fold_val_df = fold_data.val_df

        y_train = fold_train_df["_y_sev60"].to_numpy().astype(np.int32)
        y_val = fold_val_df["_y_sev60"].to_numpy().astype(np.int8)
        val_keys = fold_val_df["flight_key"].to_numpy().astype(np.str_)
        val_days = fold_val_df["_dep_date_brt_str"].to_numpy().astype(np.str_)

        train_prev = float(np.mean(y_train.astype(np.float64)))
        val_prev = float(np.mean(y_val.astype(np.float64)))

        x_train, x_val = _encode_fold_matrices(fold_train_df, fold_val_df)

        # Scale leaf constraints down only for tiny synthetic CI fixtures (<150 rows);
        # real 2023-2025 folds (1.5M..2.2M rows) always use exact num_leaves=31, min_data=50.
        effective_min_leaf = (
            DEFAULT_UNTUNED_LGBM_MIN_DATA_IN_LEAF
            if fold_train_df.height >= 150
            else max(1, fold_train_df.height // 4)
        )
        effective_num_leaves = (
            DEFAULT_UNTUNED_LGBM_NUM_LEAVES
            if fold_train_df.height >= 150
            else max(2, min(DEFAULT_UNTUNED_LGBM_NUM_LEAVES, fold_train_df.height // 2))
        )

        params: dict[str, Any] = {
            "boosting": "gbdt",
            "deterministic": True,
            "force_col_wise": True,
            "learning_rate": DEFAULT_UNTUNED_LGBM_LEARNING_RATE,
            "min_data_in_leaf": effective_min_leaf,
            "num_leaves": effective_num_leaves,
            "num_threads": num_threads,
            "objective": "binary",
            "seed": seed,
            "verbose": -1,
        }

        train_dataset = lgb.Dataset(
            x_train,
            label=y_train,
            feature_name=list(STEP1_FEATURE_COLUMNS),
            categorical_feature=list(STEP1_CATEGORICAL_FEATURES),
            free_raw_data=True,
        )
        booster = lgb.train(
            params,
            train_dataset,
            num_boost_round=num_boost_round,
        )
        val_probs = np.asarray(booster.predict(x_val), dtype=np.float64)
        val_probs = np.clip(val_probs, 0.0, 1.0)

        prior_vec = np.full(y_val.size, train_prev, dtype=np.float64)

        can_rank_fold = 0 < int(np.sum(y_val == 1)) < y_val.size
        fold_roc = roc_auc_score_binary(y_val, val_probs) if can_rank_fold else 0.5
        fold_pr = pr_auc_average_precision(y_val, val_probs) if int(np.sum(y_val == 1)) > 0 else 0.0
        fold_brier = brier_score(y_val, val_probs)
        fold_bss = (
            brier_skill_score(y_val, val_probs, reference_prevalence=train_prev)
            if np.mean((train_prev - y_val.astype(np.float64)) ** 2) > 0.0
            else 0.0
        )
        fold_ece_u = expected_calibration_error(y_val, val_probs, n_bins=10, strategy="uniform")
        fold_ece_q = expected_calibration_error(y_val, val_probs, n_bins=10, strategy="quantile")
        fold_p5 = precision_at_k_fraction(
            y_val,
            val_probs,
            top_fraction=0.05,
            tie_breaker_keys=val_keys,
        )

        fold_summaries.append(
            FoldMetricSummary(
                fold_index=spec.fold_index,
                fold_label=spec.fold_label,
                train_rows=fold_train_df.height,
                val_rows=fold_val_df.height,
                train_prevalence=train_prev,
                val_prevalence=val_prev,
                roc_auc=fold_roc,
                pr_auc=fold_pr,
                brier=fold_brier,
                bss_vs_prior_train=fold_bss,
                ece_uniform_10=fold_ece_u,
                ece_quantile_10=fold_ece_q,
                precision_at_5pct=fold_p5,
            )
        )

        pooled_y_parts.append(y_val)
        pooled_prob_parts.append(val_probs)
        pooled_prior_parts.append(prior_vec)
        pooled_key_parts.append(val_keys)
        pooled_day_parts.append(val_days)

    return _summarize_pooled_predictions(
        regime_id=regime_id,
        description=description,
        model_family="lightgbm_step1_untuned",
        history_lag_days=history_lag_days,
        training_label_lag_days=training_label_lag_days,
        y_true=np.concatenate(pooled_y_parts),
        y_prob=np.concatenate(pooled_prob_parts),
        prior_train_prev_per_row=np.concatenate(pooled_prior_parts),
        flight_keys=np.concatenate(pooled_key_parts),
        brt_dates=np.concatenate(pooled_day_parts),
        per_fold=tuple(fold_summaries),
    )


def _load_development_scheduled(scheduled_source: pl.DataFrame | Path) -> pl.DataFrame:
    """Load 2023-2025 scheduled flights strictly bounded on both ends."""
    if isinstance(scheduled_source, Path):
        if not scheduled_source.is_file():
            raise FileNotFoundError(f"Scheduled VRA Parquet file not found: {scheduled_source}")
        df = (
            pl.scan_parquet(scheduled_source)
            .filter(
                (pl.col("dep_sched_utc") >= _utc_lit(TRAIN_START_UTC))
                & (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_START_UTC))
            )
            .collect()
        )
    else:
        df = scheduled_source.filter(
            (pl.col("dep_sched_utc") >= _utc_lit(TRAIN_START_UTC))
            & (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_START_UTC))
        )

    leaked = df.filter(
        (pl.col("dep_sched_utc") < _utc_lit(TRAIN_START_UTC))
        | (pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_START_UTC))
    ).height
    if leaked > 0:
        raise SplitLeakageError(
            f"Scheduled development filter leaked {leaked} out-of-window row(s)."
        )
    return df


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, path)


def run_2025_lag_sensitivity_study(
    *,
    clean_source: pl.DataFrame | Path,
    scheduled_source: pl.DataFrame | Path,
    aerodromes_source: pl.DataFrame | Path,
    holidays_source: pl.DataFrame | Path,
    num_boost_round: int = DEFAULT_UNTUNED_LGBM_NUM_BOOST_ROUND,
    num_threads: int = DEFAULT_UNTUNED_LGBM_THREADS,
    seed: int = DEFAULT_UNTUNED_LGBM_SEED,
    output_json_path: Path | None = None,
) -> LagSensitivityStudyReport:
    """Execute the complete 2025 0-day vs. 27-day lag sensitivity experiment."""
    if num_boost_round < 1:
        raise ValueError(f"num_boost_round must be >= 1; got {num_boost_round}.")
    if num_threads < 1:
        raise ValueError(f"num_threads must be >= 1; got {num_threads}.")

    dev_splits = load_development_splits(clean_source)
    dev_clean_df = dev_splits.development_df
    dev_sched_df = _load_development_scheduled(scheduled_source)

    # Hard assertion that zero 2026 holdout rows exist in memory.
    holdout_leaks = (
        dev_clean_df.filter(pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_START_UTC)).height
        + dev_sched_df.filter(pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_START_UTC)).height
    )
    if holdout_leaks > 0:
        raise SplitLeakageError(
            f"2025 lag study leaked {holdout_leaks} holdout row(s) >= HOLDOUT_START_UTC."
        )

    aerodromes_df = (
        pl.read_parquet(aerodromes_source)
        if isinstance(aerodromes_source, Path)
        else aerodromes_source
    )
    holidays_df = (
        pl.read_parquet(holidays_source) if isinstance(holidays_source, Path) else holidays_source
    )

    # Build cached prefix-sum index once over 2023-2025 development history.
    rate_index = build_historical_rate_index(
        dev_clean_df,
        dev_sched_df,
        aerodromes_df=aerodromes_df,
    )

    features_0d = assemble_step1_features(
        dev_clean_df,
        index=rate_index,
        aerodromes_df=aerodromes_df,
        holidays_df=holidays_df,
        history_lag=LIVE_FEED_LAG,
        include_flight_key=True,
    )
    features_27d = assemble_step1_features(
        dev_clean_df,
        index=rate_index,
        aerodromes_df=aerodromes_df,
        holidays_df=holidays_df,
        history_lag=ANAC_VRA_PUBLICATION_LAG,
        include_flight_key=True,
    )

    meta_cols = dev_clean_df.select(
        pl.col("dep_sched_utc"),
        pl.col("arr_act_utc"),
        (pl.col("arr_delay_min").cast(pl.Float64) > float(SEVERE_DELAY_60_THRESHOLD_MIN))
        .cast(pl.Int8)
        .alias("_y_sev60"),
        pl.col("dep_sched_utc")
        .dt.replace_time_zone(None)
        .dt.offset_by(_UTC_TO_BRT_OFFSET)
        .dt.date()
        .dt.to_string("%Y-%m-%d")
        .alias("_dep_date_brt_str"),
    )

    dev_0d_df = pl.concat([features_0d, meta_cols], how="horizontal")
    dev_27d_df = pl.concat([features_27d, meta_cols], how="horizontal")

    # Assemble 2025 validation rows in fold order with per-fold causal 48h prior prevalence
    # for Step 0 zero-ML historical-rate baselines.
    s0_y_parts: list[npt.NDArray[np.int8]] = []
    s0_prior_parts: list[npt.NDArray[np.float64]] = []
    s0_keys_parts: list[npt.NDArray[np.str_]] = []
    s0_days_parts: list[npt.NDArray[np.str_]] = []
    s0_r30_0d: list[npt.NDArray[np.float64]] = []
    s0_r30_27d: list[npt.NDArray[np.float64]] = []
    s0_rexp_0d: list[npt.NDArray[np.float64]] = []
    s0_rexp_27d: list[npt.NDArray[np.float64]] = []
    s0_blend_0d: list[npt.NDArray[np.float64]] = []
    s0_blend_27d: list[npt.NDArray[np.float64]] = []

    for spec in dev_splits.fold_specs:
        fold_0d = materialize_rolling_origin_fold(dev_0d_df, spec)
        fold_27d_val = dev_27d_df.filter(
            (pl.col("dep_sched_utc") >= _utc_lit(spec.val_start_utc))
            & (pl.col("dep_sched_utc") < _utc_lit(spec.val_end_utc))
        )
        y_va = fold_0d.val_df["_y_sev60"].to_numpy().astype(np.int8)
        tr_prev = float(np.mean(fold_0d.train_df["_y_sev60"].to_numpy().astype(np.float64)))

        s0_y_parts.append(y_va)
        s0_prior_parts.append(np.full(y_va.size, tr_prev, dtype=np.float64))
        s0_keys_parts.append(fold_0d.val_df["flight_key"].to_numpy().astype(np.str_))
        s0_days_parts.append(fold_0d.val_df["_dep_date_brt_str"].to_numpy().astype(np.str_))

        r30_0 = fold_0d.val_df["route_sev60_rate_30d"].to_numpy().astype(np.float64)
        a30_0 = fold_0d.val_df["airline_sev60_rate_30d"].to_numpy().astype(np.float64)
        r30_27 = fold_27d_val["route_sev60_rate_30d"].to_numpy().astype(np.float64)
        a30_27 = fold_27d_val["airline_sev60_rate_30d"].to_numpy().astype(np.float64)

        s0_r30_0d.append(r30_0)
        s0_r30_27d.append(r30_27)
        s0_rexp_0d.append(
            fold_0d.val_df["route_sev60_rate_expanding"].to_numpy().astype(np.float64)
        )
        s0_rexp_27d.append(fold_27d_val["route_sev60_rate_expanding"].to_numpy().astype(np.float64))
        s0_blend_0d.append(0.5 * (r30_0 + a30_0))
        s0_blend_27d.append(0.5 * (r30_27 + a30_27))

    s0_y = np.concatenate(s0_y_parts)
    s0_prior = np.concatenate(s0_prior_parts)
    s0_keys = np.concatenate(s0_keys_parts)
    s0_days = np.concatenate(s0_days_parts)

    step0_r30_0d_sum = _summarize_pooled_predictions(
        regime_id="step0_route_30d_lag0d",
        description="Step 0 non-ML route 30d y_sev60 rate (0d live feed).",
        model_family="step0_historical_rate",
        history_lag_days=0,
        training_label_lag_days=0,
        y_true=s0_y,
        y_prob=np.concatenate(s0_r30_0d),
        prior_train_prev_per_row=s0_prior,
        flight_keys=s0_keys,
        brt_dates=s0_days,
    )
    step0_r30_27d_sum = _summarize_pooled_predictions(
        regime_id="step0_route_30d_lag27d",
        description="Step 0 non-ML route 30d y_sev60 rate (27d ANAC VRA lag).",
        model_family="step0_historical_rate",
        history_lag_days=ANAC_VRA_PUBLICATION_LAG_DAYS,
        training_label_lag_days=ANAC_VRA_PUBLICATION_LAG_DAYS,
        y_true=s0_y,
        y_prob=np.concatenate(s0_r30_27d),
        prior_train_prev_per_row=s0_prior,
        flight_keys=s0_keys,
        brt_dates=s0_days,
    )
    step0_rexp_0d_sum = _summarize_pooled_predictions(
        regime_id="step0_route_expanding_lag0d",
        description="Step 0 non-ML route expanding y_sev60 rate (0d live feed).",
        model_family="step0_historical_rate",
        history_lag_days=0,
        training_label_lag_days=0,
        y_true=s0_y,
        y_prob=np.concatenate(s0_rexp_0d),
        prior_train_prev_per_row=s0_prior,
        flight_keys=s0_keys,
        brt_dates=s0_days,
    )
    step0_rexp_27d_sum = _summarize_pooled_predictions(
        regime_id="step0_route_expanding_lag27d",
        description="Step 0 non-ML route expanding y_sev60 rate (27d ANAC VRA lag).",
        model_family="step0_historical_rate",
        history_lag_days=ANAC_VRA_PUBLICATION_LAG_DAYS,
        training_label_lag_days=ANAC_VRA_PUBLICATION_LAG_DAYS,
        y_true=s0_y,
        y_prob=np.concatenate(s0_rexp_27d),
        prior_train_prev_per_row=s0_prior,
        flight_keys=s0_keys,
        brt_dates=s0_days,
    )
    step0_blend_0d_sum = _summarize_pooled_predictions(
        regime_id="step0_route_airline_30d_lag0d",
        description="Step 0 non-ML 50/50 route+airline 30d y_sev60 blend (0d live feed).",
        model_family="step0_historical_rate",
        history_lag_days=0,
        training_label_lag_days=0,
        y_true=s0_y,
        y_prob=np.concatenate(s0_blend_0d),
        prior_train_prev_per_row=s0_prior,
        flight_keys=s0_keys,
        brt_dates=s0_days,
    )
    step0_blend_27d_sum = _summarize_pooled_predictions(
        regime_id="step0_route_airline_30d_lag27d",
        description="Step 0 non-ML 50/50 route+airline 30d y_sev60 blend (27d ANAC VRA lag).",
        model_family="step0_historical_rate",
        history_lag_days=ANAC_VRA_PUBLICATION_LAG_DAYS,
        training_label_lag_days=ANAC_VRA_PUBLICATION_LAG_DAYS,
        y_true=s0_y,
        y_prob=np.concatenate(s0_blend_27d),
        prior_train_prev_per_row=s0_prior,
        flight_keys=s0_keys,
        brt_dates=s0_days,
    )

    # Step 1 untuned LightGBM across Regimes A, B, and C.
    step1_a = _evaluate_step1_lgbm_regime(
        regime_id="step1_regime_a_live_0d",
        description="Step 1 LightGBM: 0d live-feed history + 48h fold purge.",
        history_lag_days=0,
        training_label_lag_days=2,
        use_27d_fold_purge=False,
        dev_with_features_df=dev_0d_df,
        fold_specs=dev_splits.fold_specs,
        num_boost_round=num_boost_round,
        num_threads=num_threads,
        seed=seed,
    )
    step1_b = _evaluate_step1_lgbm_regime(
        regime_id="step1_regime_b_hist_lag27d",
        description="Step 1 LightGBM: 27d feature-history lag + 48h fold purge.",
        history_lag_days=ANAC_VRA_PUBLICATION_LAG_DAYS,
        training_label_lag_days=2,
        use_27d_fold_purge=False,
        dev_with_features_df=dev_27d_df,
        fold_specs=dev_splits.fold_specs,
        num_boost_round=num_boost_round,
        num_threads=num_threads,
        seed=seed,
    )
    step1_c = _evaluate_step1_lgbm_regime(
        regime_id="step1_regime_c_full_vra_lag27d",
        description=(
            "Step 1 LightGBM: 27d feature-history lag + 27d(+48h buffer) fold training-label lag."
        ),
        history_lag_days=ANAC_VRA_PUBLICATION_LAG_DAYS,
        training_label_lag_days=ANAC_VRA_PUBLICATION_LAG_DAYS,
        use_27d_fold_purge=True,
        dev_with_features_df=dev_27d_df,
        fold_specs=dev_splits.fold_specs,
        num_boost_round=num_boost_round,
        num_threads=num_threads,
        seed=seed,
    )

    deltas = (
        _compute_delta("step0_route_30d_27d_vs_0d", step0_r30_0d_sum, step0_r30_27d_sum),
        _compute_delta(
            "step0_route_expanding_27d_vs_0d",
            step0_rexp_0d_sum,
            step0_rexp_27d_sum,
        ),
        _compute_delta(
            "step0_route_airline_30d_27d_vs_0d",
            step0_blend_0d_sum,
            step0_blend_27d_sum,
        ),
        _compute_delta("step1_regime_b_vs_regime_a", step1_a, step1_b),
        _compute_delta("step1_regime_c_vs_regime_a", step1_a, step1_c),
    )

    val_rows = int(s0_y.size)
    val_pos = int(np.sum(s0_y == 1))
    val_prev = float(val_pos) / float(val_rows)

    report = LagSensitivityStudyReport(
        development_clean_rows=dev_clean_df.height,
        development_scheduled_rows=dev_sched_df.height,
        validation_2025_rows=val_rows,
        validation_2025_positives=val_pos,
        validation_2025_prevalence=val_prev,
        holdout_rows_accessed=0,
        publication_lag_days=ANAC_VRA_PUBLICATION_LAG_DAYS,
        cancellation_min_resolution_buffer_hours=CANCELLATION_RESOLUTION_BUFFER_HOURS,
        step1_feature_columns=STEP1_FEATURE_COLUMNS,
        step1_categorical_features=STEP1_CATEGORICAL_FEATURES,
        snapshot_historical_cancellation_rate_column=(SNAPSHOT_HISTORICAL_CANCELLATION_RATE_COLUMN),
        lgbm_params={
            "boosting": "gbdt",
            "deterministic": True,
            "force_col_wise": True,
            "learning_rate": DEFAULT_UNTUNED_LGBM_LEARNING_RATE,
            "min_data_in_leaf": DEFAULT_UNTUNED_LGBM_MIN_DATA_IN_LEAF,
            "num_boost_round": num_boost_round,
            "num_leaves": DEFAULT_UNTUNED_LGBM_NUM_LEAVES,
            "num_threads": num_threads,
            "objective": "binary",
            "seed": seed,
            "valid_sets_early_stopping": False,
        },
        ece_bin_count=10,
        ece_reported_strategies=("uniform", "quantile"),
        regimes=(
            step0_r30_0d_sum,
            step0_r30_27d_sum,
            step0_rexp_0d_sum,
            step0_rexp_27d_sum,
            step0_blend_0d_sum,
            step0_blend_27d_sum,
            step1_a,
            step1_b,
            step1_c,
        ),
        deltas=deltas,
    )

    if output_json_path is not None:
        _write_json_atomic(report.to_dict(), output_json_path)

    return report


def run_2025_lag_sensitivity_from_interim(
    interim_dir: Path,
    *,
    num_boost_round: int = DEFAULT_UNTUNED_LGBM_NUM_BOOST_ROUND,
    num_threads: int = DEFAULT_UNTUNED_LGBM_THREADS,
    seed: int = DEFAULT_UNTUNED_LGBM_SEED,
    write_json: bool = False,
) -> LagSensitivityStudyReport:
    """Convenience runner loading ``data/interim/`` Parquet files (2023-2025 only)."""
    out_json = interim_dir / LAG_SENSITIVITY_REPORT_FILENAME if write_json else None
    return run_2025_lag_sensitivity_study(
        clean_source=interim_dir / VRA_CLEAN_FILENAME,
        scheduled_source=interim_dir / VRA_SCHEDULED_FILENAME,
        aerodromes_source=interim_dir / AERODROMES_BR_FILENAME,
        holidays_source=interim_dir / HOLIDAYS_BR_FILENAME,
        num_boost_round=num_boost_round,
        num_threads=num_threads,
        seed=seed,
        output_json_path=out_json,
    )
