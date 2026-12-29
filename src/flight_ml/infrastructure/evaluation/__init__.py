"""Offline ML evaluation metrics and 2025 causal sensitivity studies."""

from __future__ import annotations

from flight_ml.infrastructure.evaluation.lag_sensitivity import (
    DEFAULT_UNTUNED_LGBM_LEARNING_RATE,
    DEFAULT_UNTUNED_LGBM_MIN_DATA_IN_LEAF,
    DEFAULT_UNTUNED_LGBM_NUM_BOOST_ROUND,
    DEFAULT_UNTUNED_LGBM_NUM_LEAVES,
    DEFAULT_UNTUNED_LGBM_SEED,
    DEFAULT_UNTUNED_LGBM_THREADS,
    LAG_SENSITIVITY_REPORT_FILENAME,
    FoldMetricSummary,
    LagDeltaSummary,
    LagSensitivityStudyReport,
    RegimeEvaluationSummary,
    run_2025_lag_sensitivity_from_interim,
    run_2025_lag_sensitivity_study,
)
from flight_ml.infrastructure.evaluation.metrics import (
    EceStrategy,
    brier_score,
    brier_skill_score,
    expected_calibration_error,
    mean_daily_precision_at_k_fraction,
    pr_auc_average_precision,
    precision_at_k_fraction,
    roc_auc_score_binary,
)

__all__ = [
    "DEFAULT_UNTUNED_LGBM_LEARNING_RATE",
    "DEFAULT_UNTUNED_LGBM_MIN_DATA_IN_LEAF",
    "DEFAULT_UNTUNED_LGBM_NUM_BOOST_ROUND",
    "DEFAULT_UNTUNED_LGBM_NUM_LEAVES",
    "DEFAULT_UNTUNED_LGBM_SEED",
    "DEFAULT_UNTUNED_LGBM_THREADS",
    "LAG_SENSITIVITY_REPORT_FILENAME",
    "EceStrategy",
    "FoldMetricSummary",
    "LagDeltaSummary",
    "LagSensitivityStudyReport",
    "RegimeEvaluationSummary",
    "brier_score",
    "brier_skill_score",
    "expected_calibration_error",
    "mean_daily_precision_at_k_fraction",
    "pr_auc_average_precision",
    "precision_at_k_fraction",
    "roc_auc_score_binary",
    "run_2025_lag_sensitivity_from_interim",
    "run_2025_lag_sensitivity_study",
]
