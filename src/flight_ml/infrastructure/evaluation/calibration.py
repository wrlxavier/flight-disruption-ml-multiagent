"""Leakage-free walk-forward probability calibration & selection engine (`M1-10`).

This module lives under the ``calibration`` module segment protected by both
the static AST Holdout Firewall (``tests/leakage/test_temporal_splits_and_firewall.py``)
and the runtime ``sys._getframe()`` Holdout Firewall
(:mod:`flight_ml.application.holdout_firewall`). It **never** imports
``holdout_entrypoints`` or ``load_holdout_split`` and operates exclusively on
the 2025 out-of-fold predictions of the selected ``M1-09`` Step 3 model
(``0`` 2026 holdout rows accessed).

Capabilities:
1. **Reusable ``FrozenEstimator`` Calibrator Contract (:class:`ScoreCalibrator`):**
   Fits Platt scaling (``method="sigmoid"``) and isotonic regression
   (``method="isotonic"``) via scikit-learn's
   ``CalibratedClassifierCV(FrozenEstimator(...))`` (never deprecated
   prefit CV), alongside a zero-parameter :attr:`CalibratorMethod.IDENTITY`
   calibrator so the atomic ``model + calibrator`` serving contract (``M1-12``)
   holds even when raw scores win. Exposes pickle-free deterministic JSON
   serialization (``to_dict`` / ``from_dict``) verified to ``< 1e-12`` parity
   against scikit-learn's ``CalibratedClassifierCV.predict_proba``.
2. **Strict Expanding Monthly Walk-Forward Protocol within 2025:**
   Evaluates Raw (Identity), Platt (Sigmoid), and Isotonic strictly forward in
   time across Folds ``02..12`` (``2025-02`` .. ``2025-12`` BRT; 11 folds,
   ``701,949`` flights, ``334`` active BRT days). For each fold ``f``, the
   calibrator is fitted exclusively on earlier dual-purged 2025 OOF predictions
   via :func:`materialize_purged_training_window`
   (``VALIDATION_START_UTC <= dep_sched_utc < B_f - 48h`` and
   ``arr_act_utc <= B_f - 2h``).
3. **Pre-Registered Selection Rule (``docs/EVALUATION.md`` Section 3.2):**
   - Hard eligibility gates on every forward fold and pooled: finite outputs in
     ``[0.0, 1.0]`` and monotonic non-decreasing in ``raw_score`` (verified both
     analytically and over a dense sorted grid including extreme tails).
   - Non-identity candidates qualify to beat Raw iff they pass all hard gates,
     strictly improve pooled forward ``ece_quantile_10`` over Raw, and do not
     degrade pooled forward ``brier`` (``<= raw.brier``).
   - Among qualifying candidates, lowest ``(ece_quantile_10, brier, log_loss)``
     wins; otherwise Raw wins honestly and :attr:`CalibratorMethod.IDENTITY` is
     selected.
4. **Deterministic Governance & ``M1-12`` / ``M1-13`` Handoff Artifacts:**
   - ``config/calibration_config.json``: committed frozen selection for ``M1-12``.
   - ``docs/reports/calibration_2025.json``: committed deterministic aggregated
     report (pooled + per-fold + ex-December diagnostics, ranking metrics, tail
     discretization stats, and reliability curves; zero row-level data).
   - ``data/processed/oof_step3_calibrated_2025.parquet``: git-ignored strictly
     forward-calibrated 2025 OOF predictions (Folds ``02..12`` only; never
     mixing Fold ``01``) for ``M1-13`` threshold calibration.
   - ``data/processed/last_calibration_run.json``: git-ignored volatile MLflow
     run IDs, timing, and ``M1-13`` handoff provenance metadata.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from flight_ml.domain import (
    DEFAULT_DEPARTURE_PURGE_HOURS,
    FEATURE_REGISTRY_V1,
    FLIGHT_KEY_COLUMN,
    HOLDOUT_START_UTC,
    ROLLING_ORIGIN_FOLD_COUNT,
    VALIDATION_START_UTC,
    FeatureRegistry,
    FeatureStep,
    InvalidProbabilityError,
    InvalidSnapshotError,
    SplitLeakageError,
    build_2025_rolling_origin_fold_specs,
)
from flight_ml.domain.cutoff import CAUSAL_CUTOFF_HOURS
from flight_ml.infrastructure.data.manifest import DEFAULT_MANIFEST_REL_PATH
from flight_ml.infrastructure.data.splits import materialize_purged_training_window
from flight_ml.infrastructure.data.vra_sanitizer import compute_dataframe_content_hash
from flight_ml.infrastructure.evaluation.ablation import (
    DEFAULT_STEP3_OOF_FILENAME,
    Step3ModelConfig,
    load_step3_model_config,
)
from flight_ml.infrastructure.evaluation.metrics import (
    COMPANION_BSS_REFERENCE,
    COMPANION_ECE_STRATEGY,
    DEFAULT_ECE_N_BINS,
    DEFAULT_PRECISION_AT_K_FRACTION,
    PRIMARY_BSS_REFERENCE,
    PRIMARY_ECE_STRATEGY,
    EvaluationMetricBundle,
    evaluate_binary_predictions,
)
from flight_ml.infrastructure.mlops.lineage import (
    DataManifestLineage,
    FeatureListLineage,
    GitLineage,
    build_feature_list_lineage,
    load_data_manifest_lineage,
    resolve_git_lineage,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import (
    LoggedRunSummary,
    Mlflow3SqliteTracker,
)

DEFAULT_CALIBRATION_EXPERIMENT_NAME: str = "m1-10-calibration"
DEFAULT_CALIBRATION_CONFIG_REL_PATH: Path = Path("config/calibration_config.json")
DEFAULT_CALIBRATION_REPORT_REL_PATH: Path = Path("docs/reports/calibration_2025.json")
DEFAULT_CALIBRATED_OOF_FILENAME: str = "oof_step3_calibrated_2025.parquet"
DEFAULT_LAST_CALIBRATION_RUN_FILENAME: str = "last_calibration_run.json"

CALIBRATION_SELECTION_RULE_VERSION: str = "eval_doc_sec3_2_v1"
SKLEARN_PARITY_TOLERANCE: float = 1e-12
OOF_SIGMOID_CONSISTENCY_TOL: float = 1e-6

_REQUIRED_OOF_COLUMNS: tuple[str, ...] = (
    FLIGHT_KEY_COLUMN,
    "fold_index",
    "dep_sched_utc",
    "arr_act_utc",
    "dep_date_brt",
    "y_true",
    "raw_prob",
    "raw_score",
    "prior_train_prevalence",
)

_EXTREME_SCORE_TAIL_GRID: tuple[float, ...] = (
    -50.0,
    -25.0,
    -15.0,
    -10.0,
    -5.0,
    -2.0,
    -1.0,
    0.0,
    1.0,
    2.0,
    5.0,
    10.0,
    15.0,
    25.0,
    50.0,
)

_CALIBRATION_DISPERSION_METRIC_KEYS: tuple[str, ...] = (
    "ece_quantile_10",
    "mce_quantile_10",
    "ece_uniform_10",
    "mce_uniform_10",
    "brier",
    "log_loss",
    "bss_causal_prior",
    "bss_realized",
    "roc_auc",
    "pr_auc",
    "pr_auc_lift",
    "precision_at_5pct_pooled",
    "precision_at_5pct_daily_mean",
    "precision_at_5pct_daily_weighted",
)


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


def stable_sigmoid(raw_scores: Sequence[float] | npt.NDArray[Any]) -> npt.NDArray[np.float64]:
    """Compute numerically stable logistic sigmoid ``1 / (1 + exp(-s))`` in ``[0.0, 1.0]``."""
    scores = _validate_finite_1d_scores(raw_scores, field_name="raw_scores")
    out = np.empty_like(scores, dtype=np.float64)
    non_neg = scores >= 0.0
    out[non_neg] = 1.0 / (1.0 + np.exp(-scores[non_neg]))
    exp_neg = np.exp(scores[~non_neg])
    out[~non_neg] = exp_neg / (1.0 + exp_neg)
    return np.clip(out, 0.0, 1.0)


def _validate_finite_1d_scores(
    values: Sequence[float] | npt.NDArray[Any],
    *,
    field_name: str,
) -> npt.NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise InvalidProbabilityError(
            f"{field_name} must be a non-empty 1-D numeric array; got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise InvalidProbabilityError(
            f"{field_name} must contain only finite numbers (no NaN or +/-inf)."
        )
    return arr


def _validate_binary_fit_labels(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    *,
    expected_len: int,
    min_per_class: int = 2,
) -> npt.NDArray[np.int8]:
    arr = np.asarray(y_true)
    if arr.ndim != 1 or arr.size != expected_len:
        raise ValueError(
            f"y_true must be a 1-D array of length {expected_len}; got shape {arr.shape}."
        )
    if arr.dtype == np.bool_:
        y = arr.astype(np.int8)
    else:
        if not np.all(np.isfinite(arr)):
            raise ValueError("y_true must contain only finite binary values {0, 1}.")
        unique_vals = np.unique(arr)
        if not np.all(np.isin(unique_vals, [0, 1])):
            raise ValueError(
                f"y_true must contain only binary values {{0, 1}}; got {unique_vals.tolist()}."
            )
        y = arr.astype(np.int8)

    n_pos = int(np.sum(y == 1))
    n_neg = int(y.size - n_pos)
    if n_pos < min_per_class or n_neg < min_per_class:
        raise ValueError(
            f"Calibration fitting requires at least {min_per_class} sample(s) per class; "
            f"got n_pos={n_pos}, n_neg={n_neg}."
        )
    return y


class CalibratorMethod(StrEnum):
    """Supported post-hoc probability calibration methods."""

    IDENTITY = "identity"
    PLATT = "platt"
    ISOTONIC = "isotonic"

    @property
    def display_label(self) -> str:
        """Human-readable method name for reports and MLflow run names."""
        if self is CalibratorMethod.IDENTITY:
            return "Raw (Identity)"
        if self is CalibratorMethod.PLATT:
            return "Platt (Sigmoid)"
        return "Isotonic"

    @property
    def sklearn_method(self) -> str | None:
        """Corresponding scikit-learn ``CalibratedClassifierCV`` method name."""
        if self is CalibratorMethod.PLATT:
            return "sigmoid"
        if self is CalibratorMethod.ISOTONIC:
            return "isotonic"
        return None


CALIBRATOR_METHODS: tuple[CalibratorMethod, ...] = (
    CalibratorMethod.IDENTITY,
    CalibratorMethod.PLATT,
    CalibratorMethod.ISOTONIC,
)


class RawScorePassthroughClassifier(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Pre-fitted scikit-learn classifier exposing ``decision_function`` only.

    Designed for wrapping inside ``sklearn.frozen.FrozenEstimator`` when
    calibrating precomputed LightGBM raw log-odds scores (``raw_score=True``):

    - Exposes ``decision_function`` (and **not** ``predict_proba``) so
      ``CalibratedClassifierCV`` feeds exact log-odds directly to both
      ``method="sigmoid"`` (Platt scaling without ``LogitLink`` clipping
      distortion) and ``method="isotonic"``, maintaining exact parity with
      ``lgb.Booster.predict(X, raw_score=True)`` in ``M1-12`` and TreeSHAP
      log-odds additivity in ``M1-11``.
    - Implements ``predict`` (required by scikit-learn's internal
      ``cross_val_predict`` validator under ``FrozenEstimator``).
    """

    def __init__(self) -> None:
        self.classes_: npt.NDArray[np.int8] = np.array([0, 1], dtype=np.int8)

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def fit(self, X: Any, y: Any = None) -> RawScorePassthroughClassifier:  # noqa: N803
        """No-op fit preserving pre-fitted passthrough semantics."""
        del X, y
        self.classes_ = np.array([0, 1], dtype=np.int8)
        return self

    def decision_function(self, X: Any) -> npt.NDArray[np.float64]:  # noqa: N803
        """Return 1-D finite raw log-odds scores extracted from a single-column matrix."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        elif arr.ndim != 1:
            raise ValueError(
                f"RawScorePassthroughClassifier expects 1-D or (N, 1) array; got shape {arr.shape}."
            )
        return _validate_finite_1d_scores(arr, field_name="raw_scores")

    def predict(self, X: Any) -> npt.NDArray[np.int8]:  # noqa: N803
        """Threshold raw log-odds at 0.0 to satisfy scikit-learn classifier interface."""
        return (self.decision_function(X) >= 0.0).astype(np.int8)


@dataclass(frozen=True)
class MonotonicityAndBoundsCheck:
    """Result of verifying ``[0, 1]`` bounds and monotonic non-decreasing mapping."""

    method: CalibratorMethod
    in_bounds: bool
    analytical_monotonic: bool
    grid_monotonic: bool
    passed: bool
    min_prob: float
    max_prob: float
    max_negative_step: float
    grid_points_checked: int
    failure_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "analytical_monotonic": self.analytical_monotonic,
            "failure_reason": self.failure_reason,
            "grid_monotonic": self.grid_monotonic,
            "grid_points_checked": self.grid_points_checked,
            "in_bounds": self.in_bounds,
            "max_negative_step": self.max_negative_step,
            "max_prob": self.max_prob,
            "method": self.method.value,
            "min_prob": self.min_prob,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class TailDiscretizationDiagnostics:
    """Tail behavior & discretization diagnostics for calibrated probabilities."""

    row_count: int
    unique_prob_count: int
    exact_zero_count: int
    exact_one_count: int
    min_prob: float
    max_prob: float
    p01: float
    p50: float
    p95: float
    p99: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "exact_one_count": self.exact_one_count,
            "exact_zero_count": self.exact_zero_count,
            "max_prob": self.max_prob,
            "min_prob": self.min_prob,
            "p01": self.p01,
            "p50": self.p50,
            "p95": self.p95,
            "p99": self.p99,
            "row_count": self.row_count,
            "unique_prob_count": self.unique_prob_count,
        }


def compute_tail_discretization_diagnostics(
    y_prob: Sequence[float] | npt.NDArray[Any],
) -> TailDiscretizationDiagnostics:
    """Compute unique-value count, exact 0/1 tail counts, and quantiles of probabilities."""
    probs = _validate_finite_1d_scores(y_prob, field_name="y_prob")
    if np.any(probs < 0.0) or np.any(probs > 1.0):
        raise InvalidProbabilityError(
            f"Probabilities must lie in [0.0, 1.0]; "
            f"got min={float(probs.min()):.6g}, max={float(probs.max()):.6g}."
        )
    quantiles = np.quantile(probs, [0.01, 0.50, 0.95, 0.99])
    return TailDiscretizationDiagnostics(
        row_count=int(probs.size),
        unique_prob_count=int(np.unique(probs).size),
        exact_zero_count=int(np.sum(probs == 0.0)),
        exact_one_count=int(np.sum(probs == 1.0)),
        min_prob=float(np.min(probs)),
        max_prob=float(np.max(probs)),
        p01=float(quantiles[0]),
        p50=float(quantiles[1]),
        p95=float(quantiles[2]),
        p99=float(quantiles[3]),
    )


@dataclass(frozen=True)
class ScoreCalibrator:
    """Deterministic, JSON-serializable post-hoc probability calibrator over raw log-odds.

    Fitted via ``CalibratedClassifierCV(FrozenEstimator(...))`` for Platt
    (``sigmoid``) and isotonic regression, or constructed directly for
    :attr:`CalibratorMethod.IDENTITY`. Stores exact extracted parameters for
    pickle-free JSON persistence in ``M1-12`` atomic champion bundles while
    maintaining ``< 1e-12`` parity against scikit-learn's fitted calibrator.
    """

    method: CalibratorMethod
    platt_a: float | None = None
    platt_b: float | None = None
    isotonic_x_thresholds: tuple[float, ...] = ()
    isotonic_y_thresholds: tuple[float, ...] = ()
    isotonic_x_min: float | None = None
    isotonic_x_max: float | None = None
    sklearn_parity_max_abs_diff: float = 0.0

    def __post_init__(self) -> None:
        raw_method: object = self.method
        if isinstance(raw_method, str) and not isinstance(raw_method, CalibratorMethod):
            object.__setattr__(self, "method", CalibratorMethod(raw_method))
        if not isinstance(self.method, CalibratorMethod):
            raise ValueError(
                f"method must be a CalibratorMethod; got {type(self.method).__name__}."
            )

        if not np.isfinite(self.sklearn_parity_max_abs_diff) or (
            self.sklearn_parity_max_abs_diff < 0.0
        ):
            raise ValueError(
                f"sklearn_parity_max_abs_diff must be finite >= 0; "
                f"got {self.sklearn_parity_max_abs_diff!r}."
            )

        if self.method is CalibratorMethod.IDENTITY:
            if (
                self.platt_a is not None
                or self.platt_b is not None
                or self.isotonic_x_thresholds
                or self.isotonic_y_thresholds
            ):
                raise ValueError("Identity calibrator must not carry Platt or isotonic parameters.")
        elif self.method is CalibratorMethod.PLATT:
            if (
                self.platt_a is None
                or self.platt_b is None
                or not np.isfinite(self.platt_a)
                or not np.isfinite(self.platt_b)
            ):
                raise ValueError(
                    f"Platt calibrator requires finite platt_a and platt_b; "
                    f"got a={self.platt_a!r}, b={self.platt_b!r}."
                )
            if self.isotonic_x_thresholds or self.isotonic_y_thresholds:
                raise ValueError("Platt calibrator must not carry isotonic knot thresholds.")
        else:
            if self.platt_a is not None or self.platt_b is not None:
                raise ValueError("Isotonic calibrator must not carry Platt parameters.")
            if not self.isotonic_x_thresholds or len(self.isotonic_x_thresholds) != len(
                self.isotonic_y_thresholds
            ):
                raise ValueError(
                    "Isotonic calibrator requires non-empty isotonic_x_thresholds and "
                    "isotonic_y_thresholds of identical length."
                )
            x_arr = np.asarray(self.isotonic_x_thresholds, dtype=np.float64)
            y_arr = np.asarray(self.isotonic_y_thresholds, dtype=np.float64)
            if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
                raise InvalidProbabilityError("Isotonic thresholds must contain finite floats.")
            if np.any(y_arr < 0.0) or np.any(y_arr > 1.0):
                raise InvalidProbabilityError(
                    "Isotonic y_thresholds must lie strictly within [0.0, 1.0]."
                )
            if x_arr.size > 1 and np.any(np.diff(x_arr) < 0.0):
                raise ValueError("Isotonic x_thresholds must be sorted in non-decreasing order.")
            x_min = float(x_arr[0]) if self.isotonic_x_min is None else float(self.isotonic_x_min)
            x_max = float(x_arr[-1]) if self.isotonic_x_max is None else float(self.isotonic_x_max)
            if not (np.isfinite(x_min) and np.isfinite(x_max)) or x_min > x_max:
                raise ValueError(
                    f"Isotonic x bounds must be finite with x_min <= x_max; "
                    f"got x_min={x_min!r}, x_max={x_max!r}."
                )
            object.__setattr__(self, "isotonic_x_min", x_min)
            object.__setattr__(self, "isotonic_x_max", x_max)

    @classmethod
    def identity(cls) -> ScoreCalibrator:
        """Construct the zero-parameter identity calibrator (exact logistic sigmoid)."""
        return cls(method=CalibratorMethod.IDENTITY)

    @classmethod
    def fit_from_frozen_estimator(
        cls,
        estimator: Any,
        x_matrix: Any,
        y_true: Sequence[int | bool] | npt.NDArray[Any],
        *,
        method: CalibratorMethod,
        verify_sklearn_parity: bool = True,
    ) -> ScoreCalibrator:
        """Fit a calibrator wrapping a fitted ``decision_function`` model in ``FrozenEstimator``.

        Reusable directly in ``M1-12`` when wrapping the fitted ``2023-2024``
        champion LightGBM booster adapter in ``FrozenEstimator`` over the
        boundary-purged 2025 calibration split.
        """
        raw_scores = _validate_finite_1d_scores(
            estimator.decision_function(x_matrix),
            field_name="decision_function(x_matrix)",
        )
        y = _validate_binary_fit_labels(
            y_true,
            expected_len=int(raw_scores.size),
            min_per_class=1 if method is CalibratorMethod.IDENTITY else 2,
        )

        if method is CalibratorMethod.IDENTITY:
            return cls.identity()

        sklearn_method = method.sklearn_method
        assert sklearn_method is not None

        # FrozenEstimator turns fit() into a no-op inside CalibratedClassifierCV's
        # internal cross_val_predict(), making cv=2 mathematically bit-identical to
        # cv=None (5-fold) while also supporting compact synthetic fixtures with
        # fewer than 5 positives per class.
        cal_cv = CalibratedClassifierCV(
            FrozenEstimator(estimator),
            method=sklearn_method,
            cv=2,
        )
        cal_cv.fit(x_matrix, y)

        if len(cal_cv.calibrated_classifiers_) != 1:
            raise RuntimeError(
                f"Expected single FrozenEstimator calibrated classifier; "
                f"got {len(cal_cv.calibrated_classifiers_)}."
            )
        inner_cal = cal_cv.calibrated_classifiers_[0].calibrators[0]

        if method is CalibratorMethod.PLATT:
            candidate = cls(
                method=CalibratorMethod.PLATT,
                platt_a=float(inner_cal.a_),
                platt_b=float(inner_cal.b_),
            )
        else:
            x_thr = tuple(float(v) for v in np.asarray(inner_cal.X_thresholds_, dtype=np.float64))
            y_thr = tuple(
                float(v)
                for v in np.clip(np.asarray(inner_cal.y_thresholds_, dtype=np.float64), 0.0, 1.0)
            )
            candidate = cls(
                method=CalibratorMethod.ISOTONIC,
                isotonic_x_thresholds=x_thr,
                isotonic_y_thresholds=y_thr,
                isotonic_x_min=float(inner_cal.X_min_),
                isotonic_x_max=float(inner_cal.X_max_),
            )

        sklearn_probs = np.asarray(cal_cv.predict_proba(x_matrix)[:, 1], dtype=np.float64)
        our_probs = candidate.predict_proba(raw_scores)
        max_abs_diff = float(np.max(np.abs(our_probs - sklearn_probs)))

        if verify_sklearn_parity and max_abs_diff >= SKLEARN_PARITY_TOLERANCE:
            raise RuntimeError(
                f"ScoreCalibrator({method.value}) diverged from sklearn "
                f"CalibratedClassifierCV(FrozenEstimator) by max_abs_diff={max_abs_diff:.3e} "
                f"(tolerance={SKLEARN_PARITY_TOLERANCE:.1e})."
            )

        return cls(
            method=candidate.method,
            platt_a=candidate.platt_a,
            platt_b=candidate.platt_b,
            isotonic_x_thresholds=candidate.isotonic_x_thresholds,
            isotonic_y_thresholds=candidate.isotonic_y_thresholds,
            isotonic_x_min=candidate.isotonic_x_min,
            isotonic_x_max=candidate.isotonic_x_max,
            sklearn_parity_max_abs_diff=max_abs_diff,
        )

    @classmethod
    def fit_from_raw_scores(
        cls,
        raw_scores: Sequence[float] | npt.NDArray[Any],
        y_true: Sequence[int | bool] | npt.NDArray[Any],
        *,
        method: CalibratorMethod,
        verify_sklearn_parity: bool = True,
    ) -> ScoreCalibrator:
        """Fit a calibrator over precomputed 1-D raw log-odds scores via ``FrozenEstimator``."""
        scores = _validate_finite_1d_scores(raw_scores, field_name="raw_scores")
        x_2d = scores.reshape(-1, 1)
        return cls.fit_from_frozen_estimator(
            RawScorePassthroughClassifier(),
            x_2d,
            y_true,
            method=method,
            verify_sklearn_parity=verify_sklearn_parity,
        )

    def predict_proba(
        self,
        raw_scores: Sequence[float] | npt.NDArray[Any],
    ) -> npt.NDArray[np.float64]:
        """Map 1-D finite raw log-odds scores to calibrated probabilities in ``[0.0, 1.0]``."""
        scores = _validate_finite_1d_scores(raw_scores, field_name="raw_scores")

        if self.method is CalibratorMethod.IDENTITY:
            probs = stable_sigmoid(scores)
        elif self.method is CalibratorMethod.PLATT:
            assert self.platt_a is not None
            assert self.platt_b is not None
            probs = stable_sigmoid(-(self.platt_a * scores + self.platt_b))
        else:
            assert self.isotonic_x_min is not None
            assert self.isotonic_x_max is not None
            x_arr = np.asarray(self.isotonic_x_thresholds, dtype=np.float64)
            y_arr = np.asarray(self.isotonic_y_thresholds, dtype=np.float64)
            clipped_scores = np.clip(scores, self.isotonic_x_min, self.isotonic_x_max)
            probs = np.clip(np.interp(clipped_scores, x_arr, y_arr), 0.0, 1.0)

        if not np.all(np.isfinite(probs)) or np.any(probs < 0.0) or np.any(probs > 1.0):
            raise InvalidProbabilityError(
                f"Calibrator {self.method.value!r} emitted out-of-bounds or non-finite values."
            )
        return probs

    def is_analytically_monotonic(self) -> bool:
        """Verify analytical monotonicity non-decreasing in ``raw_score``."""
        if self.method is CalibratorMethod.IDENTITY:
            return True
        if self.method is CalibratorMethod.PLATT:
            assert self.platt_a is not None
            # expit(-(a * s + b)) has derivative (-a) * p * (1 - p) >= 0 iff a <= 0.
            return self.platt_a <= 0.0
        y_arr = np.asarray(self.isotonic_y_thresholds, dtype=np.float64)
        return bool(y_arr.size <= 1 or np.all(np.diff(y_arr) >= 0.0))

    def check_bounds_and_monotonicity(
        self,
        eval_raw_scores: Sequence[float] | npt.NDArray[Any],
    ) -> MonotonicityAndBoundsCheck:
        """Verify finite ``[0, 1]`` outputs and non-decreasing monotonicity in ``raw_score``."""
        scores = _validate_finite_1d_scores(eval_raw_scores, field_name="eval_raw_scores")
        lo = float(np.min(scores)) - 5.0
        hi = float(np.max(scores)) + 5.0
        dense_grid = np.linspace(lo, hi, 201, dtype=np.float64)
        tail_grid = np.asarray(_EXTREME_SCORE_TAIL_GRID, dtype=np.float64)
        combined_grid = np.unique(np.concatenate([dense_grid, tail_grid, scores]))

        probs_eval = self.predict_proba(scores)
        probs_grid = self.predict_proba(combined_grid)

        in_bounds = bool(
            np.all(np.isfinite(probs_eval))
            and np.all(probs_eval >= 0.0)
            and np.all(probs_eval <= 1.0)
            and np.all(np.isfinite(probs_grid))
            and np.all(probs_grid >= 0.0)
            and np.all(probs_grid <= 1.0)
        )
        analytical_monotonic = self.is_analytically_monotonic()

        if probs_grid.size > 1:
            diffs = np.diff(probs_grid)
            min_diff = float(np.min(diffs))
            max_neg_step = float(max(0.0, -min_diff))
            grid_monotonic = bool(np.all(diffs >= 0.0))
        else:
            max_neg_step = 0.0
            grid_monotonic = True

        passed = in_bounds and analytical_monotonic and grid_monotonic
        reasons: list[str] = []
        if not in_bounds:
            reasons.append("probabilities outside [0.0, 1.0] or non-finite")
        if not analytical_monotonic:
            if self.method is CalibratorMethod.PLATT:
                reasons.append(
                    f"non-monotonic Platt slope platt_a={self.platt_a!r} > 0.0 "
                    "(decreasing in raw_score)"
                )
            else:
                reasons.append("non-monotonic isotonic y_thresholds")
        if not grid_monotonic:
            reasons.append(f"grid monotonicity violated (max_negative_step={max_neg_step:.3e})")

        return MonotonicityAndBoundsCheck(
            method=self.method,
            in_bounds=in_bounds,
            analytical_monotonic=analytical_monotonic,
            grid_monotonic=grid_monotonic,
            passed=passed,
            min_prob=float(min(float(np.min(probs_eval)), float(np.min(probs_grid)))),
            max_prob=float(max(float(np.max(probs_eval)), float(np.max(probs_grid)))),
            max_negative_step=max_neg_step,
            grid_points_checked=int(combined_grid.size),
            failure_reason="; ".join(reasons) if reasons else None,
        )

    def parameter_summary(self) -> dict[str, Any]:
        """Return compact JSON-safe summary of fitted calibrator parameters."""
        if self.method is CalibratorMethod.IDENTITY:
            return {"method": self.method.value, "parameter_count": 0}
        if self.method is CalibratorMethod.PLATT:
            return {
                "method": self.method.value,
                "platt_a": self.platt_a,
                "platt_b": self.platt_b,
                "sklearn_parity_max_abs_diff": self.sklearn_parity_max_abs_diff,
            }
        return {
            "isotonic_knot_count": len(self.isotonic_x_thresholds),
            "isotonic_x_max": self.isotonic_x_max,
            "isotonic_x_min": self.isotonic_x_min,
            "isotonic_y_max": max(self.isotonic_y_thresholds),
            "isotonic_y_min": min(self.isotonic_y_thresholds),
            "method": self.method.value,
            "sklearn_parity_max_abs_diff": self.sklearn_parity_max_abs_diff,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize full calibrator state to a deterministic pickle-free JSON dictionary."""
        payload: dict[str, Any] = {
            "method": self.method.value,
            "schema_version": 1,
            "sklearn_parity_max_abs_diff": self.sklearn_parity_max_abs_diff,
        }
        if self.method is CalibratorMethod.PLATT:
            payload["platt_a"] = self.platt_a
            payload["platt_b"] = self.platt_b
        elif self.method is CalibratorMethod.ISOTONIC:
            payload["isotonic_x_max"] = self.isotonic_x_max
            payload["isotonic_x_min"] = self.isotonic_x_min
            payload["isotonic_x_thresholds"] = list(self.isotonic_x_thresholds)
            payload["isotonic_y_thresholds"] = list(self.isotonic_y_thresholds)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ScoreCalibrator:
        """Deserialize a :class:`ScoreCalibrator` from a dictionary created by :meth:`to_dict`."""
        if int(payload.get("schema_version", 0)) != 1:
            raise ValueError(
                f"Unsupported ScoreCalibrator schema_version={payload.get('schema_version')!r}; "
                "expected 1."
            )
        method = CalibratorMethod(str(payload["method"]))
        parity = float(payload.get("sklearn_parity_max_abs_diff", 0.0))
        if method is CalibratorMethod.IDENTITY:
            return cls(method=method, sklearn_parity_max_abs_diff=parity)
        if method is CalibratorMethod.PLATT:
            return cls(
                method=method,
                platt_a=float(payload["platt_a"]),
                platt_b=float(payload["platt_b"]),
                sklearn_parity_max_abs_diff=parity,
            )
        raw_x = payload.get("isotonic_x_thresholds")
        raw_y = payload.get("isotonic_y_thresholds")
        if not isinstance(raw_x, Sequence) or not isinstance(raw_y, Sequence):
            raise ValueError("Isotonic payload must include list-like x/y threshold sequences.")
        return cls(
            method=method,
            isotonic_x_thresholds=tuple(float(v) for v in raw_x),
            isotonic_y_thresholds=tuple(float(v) for v in raw_y),
            isotonic_x_min=(
                float(payload["isotonic_x_min"])
                if payload.get("isotonic_x_min") is not None
                else None
            ),
            isotonic_x_max=(
                float(payload["isotonic_x_max"])
                if payload.get("isotonic_x_max") is not None
                else None
            ),
            sklearn_parity_max_abs_diff=parity,
        )


def load_and_validate_oof_predictions(
    source: Path | pl.DataFrame,
) -> pl.DataFrame:
    """Load 2025 Step 3 OOF predictions fail-closed and canonicalize BRT fold labels.

    Rejects any pre-2025 or 2026+ holdout row (:class:`SplitLeakageError`),
    naive/null timestamps, duplicate ``flight_key``s, misaligned ``fold_index``
    vs. BRT month boundaries, or inconsistent ``raw_score``/``raw_prob`` pairs.
    """
    if isinstance(source, Path):
        if not source.is_file():
            raise FileNotFoundError(
                f"2025 OOF predictions Parquet not found: {source}. Run `make train` first."
            )
        df = pl.read_parquet(source)
    else:
        df = source

    missing = [col for col in _REQUIRED_OOF_COLUMNS if col not in df.columns]
    if missing:
        raise InvalidSnapshotError(
            f"OOF predictions DataFrame is missing required column(s): {', '.join(missing)}."
        )
    if df.height == 0:
        raise InvalidSnapshotError("OOF predictions DataFrame must be non-empty.")

    for ts_col in ("dep_sched_utc", "arr_act_utc"):
        dtype = df.schema[ts_col]
        if not isinstance(dtype, pl.Datetime) or dtype.time_zone != "UTC":
            raise SplitLeakageError(
                f"OOF column {ts_col!r} must have dtype Datetime(_, 'UTC'); got {dtype!r}."
            )
        if df[ts_col].null_count() > 0:
            raise SplitLeakageError(f"OOF predictions contain null values in {ts_col!r}.")

    for col in _REQUIRED_OOF_COLUMNS:
        if df[col].null_count() > 0:
            raise InvalidSnapshotError(f"OOF predictions contain null values in column {col!r}.")

    if df[FLIGHT_KEY_COLUMN].n_unique() != df.height:
        raise SplitLeakageError("OOF predictions contain duplicate flight_key entries.")

    holdout_rows = df.filter(pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_START_UTC)).height
    if holdout_rows > 0:
        raise SplitLeakageError(
            f"Holdout firewall violation: OOF predictions contain {holdout_rows} row(s) "
            f"with dep_sched_utc >= HOLDOUT_START_UTC ({HOLDOUT_START_UTC.isoformat()})."
        )

    pre_2025_rows = df.filter(pl.col("dep_sched_utc") < _utc_lit(VALIDATION_START_UTC)).height
    if pre_2025_rows > 0:
        raise SplitLeakageError(
            f"OOF predictions contain {pre_2025_rows} pre-2025 row(s) with "
            f"dep_sched_utc < VALIDATION_START_UTC ({VALIDATION_START_UTC.isoformat()})."
        )

    y_arr = df["y_true"].to_numpy()
    if not np.all(np.isin(np.unique(y_arr), [0, 1])):
        raise InvalidSnapshotError("OOF column 'y_true' must contain only binary values {0, 1}.")

    raw_scores = _validate_finite_1d_scores(df["raw_score"].to_numpy(), field_name="raw_score")
    raw_probs = _validate_finite_1d_scores(df["raw_prob"].to_numpy(), field_name="raw_prob")
    if np.any(raw_probs < 0.0) or np.any(raw_probs > 1.0):
        raise InvalidProbabilityError("OOF column 'raw_prob' must lie within [0.0, 1.0].")
    max_sigmoid_diff = float(np.max(np.abs(stable_sigmoid(raw_scores) - raw_probs)))
    if max_sigmoid_diff > OOF_SIGMOID_CONSISTENCY_TOL:
        raise InvalidSnapshotError(
            f"OOF raw_score and raw_prob are inconsistent "
            f"(max |sigmoid(raw_score) - raw_prob| = {max_sigmoid_diff:.3e} > "
            f"{OOF_SIGMOID_CONSISTENCY_TOL:.1e})."
        )

    prior_prev = _validate_finite_1d_scores(
        df["prior_train_prevalence"].to_numpy(),
        field_name="prior_train_prevalence",
    )
    if np.any(prior_prev < 0.0) or np.any(prior_prev > 1.0):
        raise InvalidProbabilityError(
            "OOF column 'prior_train_prevalence' must lie within [0.0, 1.0]."
        )

    # Verify every row's fold_index matches its canonical 2025 BRT monthly boundary.
    fold_specs = build_2025_rolling_origin_fold_specs()
    observed_folds = sorted(int(v) for v in df["fold_index"].unique().to_list())
    expected_folds = list(range(1, ROLLING_ORIGIN_FOLD_COUNT + 1))
    if observed_folds != expected_folds:
        raise SplitLeakageError(
            f"2025 OOF predictions must cover all 12 monthly folds {expected_folds}; "
            f"got {observed_folds}."
        )
    for spec in fold_specs:
        fold_rows = df.filter(pl.col("fold_index") == spec.fold_index)
        out_of_window = fold_rows.filter(
            (pl.col("dep_sched_utc") < _utc_lit(spec.val_start_utc))
            | (pl.col("dep_sched_utc") >= _utc_lit(spec.val_end_utc))
        ).height
        if out_of_window > 0:
            raise SplitLeakageError(
                f"OOF fold_index={spec.fold_index} ({spec.fold_label}) contains {out_of_window} "
                f"row(s) outside [{spec.val_start_utc.isoformat()}, "
                f"{spec.val_end_utc.isoformat()})."
            )

    # Canonicalize fold_label as "2025-01" .. "2025-12" (guards against pre-fix <U1 truncation).
    return df.select(
        [
            pl.col(FLIGHT_KEY_COLUMN).cast(pl.String),
            pl.col("fold_index").cast(pl.Int16),
            pl.format("2025-{}", pl.col("fold_index").cast(pl.Int32).cast(pl.String).str.zfill(2))
            .cast(pl.String)
            .alias("fold_label"),
            pl.col("dep_sched_utc").cast(pl.Datetime("us", "UTC")),
            pl.col("arr_act_utc").cast(pl.Datetime("us", "UTC")),
            pl.col("dep_date_brt").cast(pl.String),
            pl.col("y_true").cast(pl.Int8),
            pl.col("raw_prob").cast(pl.Float64),
            pl.col("raw_score").cast(pl.Float64),
            pl.col("prior_train_prevalence").cast(pl.Float64),
        ]
    ).rechunk()


@dataclass(frozen=True)
class WalkForwardCalibrationFoldRecord:
    """Single forward-evaluated 2025 monthly calibration fold result."""

    method: CalibratorMethod
    fold_index: int
    fold_label: str
    fit_start_utc: str
    fit_departure_cutoff_utc: str
    fit_arrival_cutoff_utc: str
    eval_start_utc: str
    eval_end_utc: str
    fit_rows: int
    fit_positives: int
    fit_prevalence: float
    purged_by_departure: int
    purged_by_arrival_tail: int
    fit_seconds: float
    metrics: EvaluationMetricBundle
    bounds_and_monotonicity: MonotonicityAndBoundsCheck
    tail_diagnostics: TailDiscretizationDiagnostics
    calibrator_params: dict[str, Any]

    def to_flat_metrics(self) -> dict[str, float]:
        """Return flat ``fold/*`` scalar metrics for MLflow step logging."""
        flat = self.metrics.to_flat_metrics(prefix="fold")
        flat.update(
            {
                "fold/exact_one_count": float(self.tail_diagnostics.exact_one_count),
                "fold/exact_zero_count": float(self.tail_diagnostics.exact_zero_count),
                "fold/fit_positives": float(self.fit_positives),
                "fold/fit_prevalence": float(self.fit_prevalence),
                "fold/fit_rows": float(self.fit_rows),
                "fold/fit_seconds": float(self.fit_seconds),
                "fold/hard_gates_passed": 1.0 if self.bounds_and_monotonicity.passed else 0.0,
                "fold/purged_by_arrival_tail": float(self.purged_by_arrival_tail),
                "fold/purged_by_departure": float(self.purged_by_departure),
                "fold/unique_prob_count": float(self.tail_diagnostics.unique_prob_count),
            }
        )
        return flat

    def to_deterministic_dict(self) -> dict[str, Any]:
        """Serialize fold provenance & metrics without volatile runtime timings."""
        return {
            "bounds_and_monotonicity": self.bounds_and_monotonicity.to_dict(),
            "calibrator_params": dict(sorted(self.calibrator_params.items())),
            "eval_end_utc": self.eval_end_utc,
            "eval_start_utc": self.eval_start_utc,
            "fit_arrival_cutoff_utc": self.fit_arrival_cutoff_utc,
            "fit_departure_cutoff_utc": self.fit_departure_cutoff_utc,
            "fit_positives": self.fit_positives,
            "fit_prevalence": self.fit_prevalence,
            "fit_rows": self.fit_rows,
            "fit_start_utc": self.fit_start_utc,
            "fold_index": self.fold_index,
            "fold_label": self.fold_label,
            "method": self.method.value,
            "metrics": self.metrics.to_dict(include_calibration_curves=False),
            "purged_by_arrival_tail": self.purged_by_arrival_tail,
            "purged_by_departure": self.purged_by_departure,
            "tail_diagnostics": self.tail_diagnostics.to_dict(),
        }


def compute_calibration_fold_dispersion(
    fold_records: Sequence[WalkForwardCalibrationFoldRecord],
) -> dict[str, dict[str, float]]:
    """Compute per-fold dispersion (mean, std, min, max, p10, p90) across evaluated folds."""
    if not fold_records:
        raise ValueError("fold_records must be non-empty.")

    dispersion: dict[str, dict[str, float]] = {}
    for key in _CALIBRATION_DISPERSION_METRIC_KEYS:
        vals = np.array(
            [rec.metrics.to_flat_metrics()[key] for rec in fold_records],
            dtype=np.float64,
        )
        dispersion[key] = {
            "max": float(np.max(vals)),
            "mean": float(np.mean(vals)),
            "min": float(np.min(vals)),
            "p10": float(np.quantile(vals, 0.10)),
            "p90": float(np.quantile(vals, 0.90)),
            "std": float(np.std(vals, ddof=0)),
        }
    return dispersion


@dataclass(frozen=True)
class CalibrationCandidateResult:
    """Complete walk-forward 2025 evaluation result for one calibration method."""

    method: CalibratorMethod
    fold_records: tuple[WalkForwardCalibrationFoldRecord, ...]
    pooled_metrics: EvaluationMetricBundle
    fold_dispersion: dict[str, dict[str, float]]
    tail_diagnostics: TailDiscretizationDiagnostics
    ex_december_metrics: EvaluationMetricBundle
    ex_december_tail_diagnostics: TailDiscretizationDiagnostics
    all_folds_in_bounds: bool
    all_folds_monotonic: bool
    pooled_in_bounds: bool
    hard_gates_passed: bool
    max_sklearn_parity_abs_diff: float
    mlflow_run: LoggedRunSummary | None = None

    def to_deterministic_dict(self) -> dict[str, Any]:
        """Serialize deterministic aggregated metrics & curves (zero row-level data)."""
        return {
            "all_folds_in_bounds": self.all_folds_in_bounds,
            "all_folds_monotonic": self.all_folds_monotonic,
            "display_label": self.method.display_label,
            "ex_december_diagnostic": {
                "evaluated_fold_range": "2025-02..2025-11",
                "metrics": self.ex_december_metrics.to_dict(include_calibration_curves=False),
                "tail_diagnostics": self.ex_december_tail_diagnostics.to_dict(),
            },
            "fold_dispersion": self.fold_dispersion,
            "folds": [rec.to_deterministic_dict() for rec in self.fold_records],
            "hard_gates_passed": self.hard_gates_passed,
            "max_sklearn_parity_abs_diff": self.max_sklearn_parity_abs_diff,
            "method": self.method.value,
            "pooled_in_bounds": self.pooled_in_bounds,
            "pooled_metrics": self.pooled_metrics.to_dict(include_calibration_curves=True),
            "tail_diagnostics": self.tail_diagnostics.to_dict(),
        }


@dataclass(frozen=True)
class CalibrationSelectionCandidateSummary:
    """Pre-registered selection-rule audit record for one calibration candidate."""

    method: CalibratorMethod
    hard_gates_passed: bool
    ece_quantile_10: float
    ece_uniform_10: float
    brier: float
    log_loss: float
    delta_ece_quantile_10_vs_raw: float
    delta_brier_vs_raw: float
    delta_log_loss_vs_raw: float
    qualifies_over_raw: bool
    selected: bool
    status_label: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "brier": self.brier,
            "delta_brier_vs_raw": self.delta_brier_vs_raw,
            "delta_ece_quantile_10_vs_raw": self.delta_ece_quantile_10_vs_raw,
            "delta_log_loss_vs_raw": self.delta_log_loss_vs_raw,
            "ece_quantile_10": self.ece_quantile_10,
            "ece_uniform_10": self.ece_uniform_10,
            "hard_gates_passed": self.hard_gates_passed,
            "log_loss": self.log_loss,
            "method": self.method.value,
            "qualifies_over_raw": self.qualifies_over_raw,
            "reason": self.reason,
            "selected": self.selected,
            "status_label": self.status_label,
        }


@dataclass(frozen=True)
class CalibrationSelectionDecision:
    """Outcome of applying the pre-registered ``docs/EVALUATION.md`` Section 3.2 rule."""

    selected_method: CalibratorMethod
    fallback_to_identity: bool
    rule_version: str
    rationale: str
    candidates: tuple[CalibrationSelectionCandidateSummary, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "candidates": [c.to_dict() for c in self.candidates],
            "fallback_to_identity": self.fallback_to_identity,
            "rationale": self.rationale,
            "rule_version": self.rule_version,
            "selected_method": self.selected_method.value,
        }


def select_calibration_method(
    candidates: Mapping[CalibratorMethod, CalibrationCandidateResult],
) -> CalibrationSelectionDecision:
    """Apply the pre-registered ``docs/EVALUATION.md`` Section 3.2 selection rule.

    Rules (frozen prior to calibration comparison):
    1. Hard eligibility gates: finite ``[0, 1]`` bounds and monotonic
       non-decreasing in ``raw_score`` on every forward fold and pooled.
    2. A non-identity candidate (``platt`` or ``isotonic``) qualifies to beat
       Raw (``identity``) iff:
       - ``hard_gates_passed is True``,
       - ``candidate.pooled.ece_quantile_10 < raw.pooled.ece_quantile_10``, and
       - ``candidate.pooled.brier <= raw.pooled.brier``.
    3. Among qualifying non-identity candidates, the lowest
       ``(ece_quantile_10, brier, log_loss)`` wins.
    4. If no non-identity candidate qualifies, Raw wins honestly and
       :attr:`CalibratorMethod.IDENTITY` is selected so the atomic serving
       contract (``M1-12``) holds unchanged.
    """
    if CalibratorMethod.IDENTITY not in candidates:
        raise ValueError("Calibration selection requires CalibratorMethod.IDENTITY (raw) baseline.")

    raw = candidates[CalibratorMethod.IDENTITY]
    if not raw.hard_gates_passed:
        raise ValueError("Raw (identity) baseline failed hard bounds/monotonicity gates.")

    raw_ece_q = raw.pooled_metrics.ece_quantile_10
    raw_brier = raw.pooled_metrics.brier
    raw_ll = raw.pooled_metrics.log_loss

    qualifying: list[CalibrationCandidateResult] = []
    ordered_methods = tuple(m for m in CALIBRATOR_METHODS if m in candidates)

    for method in ordered_methods:
        if method is CalibratorMethod.IDENTITY:
            continue
        cand = candidates[method]
        if (
            cand.hard_gates_passed
            and cand.pooled_metrics.ece_quantile_10 < raw_ece_q
            and cand.pooled_metrics.brier <= raw_brier
        ):
            qualifying.append(cand)

    if qualifying:
        winner = min(
            qualifying,
            key=lambda c: (
                c.pooled_metrics.ece_quantile_10,
                c.pooled_metrics.brier,
                c.pooled_metrics.log_loss,
                ordered_methods.index(c.method),
            ),
        )
        selected_method = winner.method
        fallback_to_identity = False
        rationale = (
            f"Selected {selected_method.value} under pre-registered Section 3.2 rule "
            f"(pooled forward ece_quantile_10={winner.pooled_metrics.ece_quantile_10:.5f} vs "
            f"raw={raw_ece_q:.5f}, delta={winner.pooled_metrics.ece_quantile_10 - raw_ece_q:+.5f}; "
            f"brier={winner.pooled_metrics.brier:.5f} vs raw={raw_brier:.5f}, "
            f"delta={winner.pooled_metrics.brier - raw_brier:+.5f}; "
            f"log_loss={winner.pooled_metrics.log_loss:.5f} vs raw={raw_ll:.5f}; "
            f"passed all [0, 1] and monotonicity hard gates)."
        )
    else:
        selected_method = CalibratorMethod.IDENTITY
        fallback_to_identity = True
        non_id_notes: list[str] = []
        for method in ordered_methods:
            if method is CalibratorMethod.IDENTITY:
                continue
            cand = candidates[method]
            d_ece = cand.pooled_metrics.ece_quantile_10 - raw_ece_q
            d_brier = cand.pooled_metrics.brier - raw_brier
            if not cand.hard_gates_passed:
                non_id_notes.append(f"{method.value}: failed hard gates")
            elif d_ece >= 0.0 and d_brier > 0.0:
                non_id_notes.append(
                    f"{method.value}: degraded ece_quantile_10 ({d_ece:+.5f}) "
                    f"and brier ({d_brier:+.5f})"
                )
            elif d_ece >= 0.0:
                non_id_notes.append(
                    f"{method.value}: did not improve ece_quantile_10 ({d_ece:+.5f})"
                )
            else:
                non_id_notes.append(f"{method.value}: degraded brier ({d_brier:+.5f})")
        detail = "; ".join(non_id_notes) if non_id_notes else "no non-identity candidates provided"
        rationale = (
            f"Selected identity (raw scores win) under pre-registered Section 3.2 honest fallback "
            f"rule (raw pooled forward ece_quantile_10={raw_ece_q:.5f}, brier={raw_brier:.5f}, "
            f"log_loss={raw_ll:.5f}; {detail}). Shipping identity calibrator so the atomic "
            f"model+calibrator serving contract (M1-12) holds unchanged."
        )

    summaries: list[CalibrationSelectionCandidateSummary] = []
    for method in ordered_methods:
        cand = candidates[method]
        pm = cand.pooled_metrics
        d_ece = pm.ece_quantile_10 - raw_ece_q
        d_brier = pm.brier - raw_brier
        d_ll = pm.log_loss - raw_ll
        is_selected = method is selected_method

        if method is CalibratorMethod.IDENTITY:
            qualifies = True
            status_label = "SELECTED (Fallback — Raw Wins)" if is_selected else "Baseline (Raw)"
            reason = (
                "Raw scores won under Section 3.2 fallback rule; shipping identity calibrator."
                if is_selected
                else "Reference uncalibrated raw scores."
            )
        else:
            qualifies = cand in qualifying
            if is_selected:
                status_label = "SELECTED"
                reason = (
                    f"Passed all hard gates; best qualifying ece_quantile_10 "
                    f"({d_ece:+.5f} vs raw) with non-degraded brier ({d_brier:+.5f})."
                )
            elif not cand.hard_gates_passed:
                status_label = "Disqualified (Hard Gate)"
                reason = "Failed [0, 1] bounds or monotonicity hard gate on one or more folds."
            elif not qualifies:
                if d_ece >= 0.0 and d_brier > 0.0:
                    status_label = "Rejected (Worse ECE & Brier)"
                    reason = (
                        f"Worse ece_quantile_10 ({d_ece:+.5f}) and brier ({d_brier:+.5f}) vs raw."
                    )
                elif d_ece >= 0.0:
                    status_label = "Rejected (No ECE Improvement)"
                    reason = f"Did not improve ece_quantile_10 over raw ({d_ece:+.5f})."
                else:
                    status_label = "Rejected (Degraded Brier)"
                    reason = (
                        f"Improved ece_quantile_10 ({d_ece:+.5f}) but degraded brier "
                        f"({d_brier:+.5f} > 0) vs raw."
                    )
            else:
                status_label = "Runner-up (Qualified)"
                reason = (
                    f"Qualified over raw (ece_quantile_10 {d_ece:+.5f}, brier {d_brier:+.5f}) "
                    f"but lost to {selected_method.value}."
                )

        summaries.append(
            CalibrationSelectionCandidateSummary(
                method=method,
                hard_gates_passed=cand.hard_gates_passed,
                ece_quantile_10=pm.ece_quantile_10,
                ece_uniform_10=pm.ece_uniform_10,
                brier=pm.brier,
                log_loss=pm.log_loss,
                delta_ece_quantile_10_vs_raw=d_ece,
                delta_brier_vs_raw=d_brier,
                delta_log_loss_vs_raw=d_ll,
                qualifies_over_raw=qualifies,
                selected=is_selected,
                status_label=status_label,
                reason=reason,
            )
        )

    return CalibrationSelectionDecision(
        selected_method=selected_method,
        fallback_to_identity=fallback_to_identity,
        rule_version=CALIBRATION_SELECTION_RULE_VERSION,
        rationale=rationale,
        candidates=tuple(summaries),
    )


@dataclass(frozen=True)
class CalibrationConfig:
    """Committed frozen calibration method selection config consumed by ``M1-12``."""

    selected_method: CalibratorMethod
    fallback_to_identity: bool
    model_config_id: str
    target_column: str
    feature_registry_version: str
    feature_registry_schema_hash: str
    evaluated_fold_range: str
    evaluated_fold_count: int
    evaluated_rows: int
    active_brt_days: int
    selection_rule_version: str
    selection_rationale: str
    pooled_forward_metrics: dict[str, float]
    schema_version: int = 1

    def __post_init__(self) -> None:
        raw_method: object = self.selected_method
        if isinstance(raw_method, str) and not isinstance(raw_method, CalibratorMethod):
            object.__setattr__(self, "selected_method", CalibratorMethod(raw_method))
        if not isinstance(self.selected_method, CalibratorMethod):
            raise ValueError(
                f"selected_method must be a CalibratorMethod; "
                f"got {type(self.selected_method).__name__}."
            )
        if self.schema_version != 1:
            raise ValueError(
                f"Unsupported CalibrationConfig schema_version={self.schema_version}; expected 1."
            )
        if self.evaluated_fold_count < 1 or self.evaluated_rows < 1 or self.active_brt_days < 1:
            raise ValueError("evaluated_fold_count, evaluated_rows, active_brt_days must be >= 1.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic JSON-compatible dictionary."""
        return {
            "active_brt_days": self.active_brt_days,
            "evaluated_fold_count": self.evaluated_fold_count,
            "evaluated_fold_range": self.evaluated_fold_range,
            "evaluated_rows": self.evaluated_rows,
            "fallback_to_identity": self.fallback_to_identity,
            "feature_registry_schema_hash": self.feature_registry_schema_hash,
            "feature_registry_version": self.feature_registry_version,
            "model_config_id": self.model_config_id,
            "pooled_forward_metrics": dict(sorted(self.pooled_forward_metrics.items())),
            "schema_version": self.schema_version,
            "selected_method": self.selected_method.value,
            "selection_rationale": self.selection_rationale,
            "selection_rule_version": self.selection_rule_version,
            "target_column": self.target_column,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CalibrationConfig:
        """Deserialize and validate from a JSON dictionary."""
        raw_metrics = payload.get("pooled_forward_metrics", {})
        if not isinstance(raw_metrics, Mapping):
            raise ValueError("pooled_forward_metrics must be a mapping.")
        return cls(
            selected_method=CalibratorMethod(str(payload["selected_method"])),
            fallback_to_identity=bool(payload["fallback_to_identity"]),
            model_config_id=str(payload["model_config_id"]),
            target_column=str(payload["target_column"]),
            feature_registry_version=str(payload["feature_registry_version"]),
            feature_registry_schema_hash=str(payload["feature_registry_schema_hash"]),
            evaluated_fold_range=str(payload["evaluated_fold_range"]),
            evaluated_fold_count=int(payload["evaluated_fold_count"]),
            evaluated_rows=int(payload["evaluated_rows"]),
            active_brt_days=int(payload["active_brt_days"]),
            selection_rule_version=str(payload["selection_rule_version"]),
            selection_rationale=str(payload["selection_rationale"]),
            pooled_forward_metrics={str(k): float(v) for k, v in raw_metrics.items()},
            schema_version=int(payload.get("schema_version", 1)),
        )


def save_calibration_config(config: CalibrationConfig, path: Path) -> None:
    """Persist :class:`CalibrationConfig` atomically as sorted JSON."""
    _write_json_atomic(config.to_dict(), path)


def load_calibration_config(path: Path) -> CalibrationConfig:
    """Load and validate :class:`CalibrationConfig` from JSON."""
    if not path.is_file():
        raise FileNotFoundError(f"Calibration config JSON not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Calibration config must be a JSON object: {path}")
    return CalibrationConfig.from_dict(payload)


def _log_calibration_candidate_to_mlflow(
    *,
    tracker: Mlflow3SqliteTracker,
    experiment_name: str,
    candidate: CalibrationCandidateResult,
    selection: CalibrationSelectionDecision,
    model_config: Step3ModelConfig,
    feature_lineage: FeatureListLineage,
    data_manifest_lineage: DataManifestLineage,
    git_lineage: GitLineage,
    evaluated_fold_range: str,
) -> LoggedRunSummary:
    """Log one walk-forward calibration candidate run to MLflow 3 SQLite."""
    method = candidate.method
    run_name = f"cal_{method.value}_2025_wf"
    pm = candidate.pooled_metrics

    params: dict[str, Any] = {
        **feature_lineage.to_params(),
        "arrival_cutoff_hours": CAUSAL_CUTOFF_HOURS,
        "calibrator_input_space": "raw_score_log_odds_decision_function",
        "calibrator_method": method.value,
        "calibrator_sklearn_wrapper": (
            "FrozenEstimator+CalibratedClassifierCV"
            if method is not CalibratorMethod.IDENTITY
            else "IdentitySigmoid"
        ),
        "departure_purge_hours": DEFAULT_DEPARTURE_PURGE_HOURS,
        "evaluated_fold_count": len(candidate.fold_records),
        "evaluated_fold_range": evaluated_fold_range,
        "holdout_rows_accessed": 0,
        "metric_bss_companion_reference": COMPANION_BSS_REFERENCE,
        "metric_bss_primary_reference": PRIMARY_BSS_REFERENCE,
        "metric_ece_companion_strategy": COMPANION_ECE_STRATEGY,
        "metric_ece_n_bins": pm.calibration_curve_quantile.requested_n_bins,
        "metric_ece_primary_strategy": PRIMARY_ECE_STRATEGY,
        "metric_precision_top_fraction": pm.top_fraction,
        "model_config_id": model_config.config_id,
        "selection_rule_version": selection.rule_version,
        "target_column": model_config.target_column.value,
    }

    tags: dict[str, str] = {
        "calibration.fallback_to_identity": str(selection.fallback_to_identity).lower(),
        "calibration.hard_gates_passed": str(candidate.hard_gates_passed).lower(),
        "calibration.is_selected": str(selection.selected_method is method).lower(),
        "calibration.method": method.value,
        "calibration.protocol": "expanding_monthly_walk_forward_2025",
        "causality.holdout_rows_accessed": "0",
        "causality.validation_window": evaluated_fold_range + " BRT",
        "mlops.backend_type": "sqlite",
        "mlops.dvc_used": "false",
        "mlops.mlflow_version": tracker.mlflow_version,
        "mlops.model_config_id": model_config.config_id,
        "mlops.target_column": model_config.target_column.value,
        **feature_lineage.to_tags(),
        **data_manifest_lineage.to_tags(),
        **git_lineage.to_tags(),
    }

    artifact_files: tuple[str, ...] = (
        "calibration/calibrated_curve_pooled_quantile.json",
        "calibration/calibrated_curve_pooled_uniform.json",
        "calibration/calibrated_curves_per_fold.json",
        "calibration/selection_decision.json",
        "evaluation/per_fold_metrics.json",
        "evaluation/pooled_summary.json",
        "lineage/data_manifest_hashes.json",
        "lineage/feature_list.json",
    )

    with tracker.start_run(experiment_name, run_name=run_name) as (experiment_id, run_id):
        tracker.log_tags(run_id, tags)
        tracker.log_params(run_id, params)

        for rec in candidate.fold_records:
            tracker.log_metrics(run_id, rec.to_flat_metrics(), step=rec.fold_index)

        pooled_flat = pm.to_flat_metrics(prefix="pooled")
        pooled_flat["pooled/holdout_rows_accessed"] = 0.0
        pooled_flat["pooled/hard_gates_passed"] = 1.0 if candidate.hard_gates_passed else 0.0
        pooled_flat["pooled/max_sklearn_parity_abs_diff"] = candidate.max_sklearn_parity_abs_diff
        pooled_flat["pooled/unique_prob_count"] = float(
            candidate.tail_diagnostics.unique_prob_count
        )
        pooled_flat["pooled/exact_zero_count"] = float(candidate.tail_diagnostics.exact_zero_count)
        pooled_flat["pooled/exact_one_count"] = float(candidate.tail_diagnostics.exact_one_count)

        ex_dec_flat = candidate.ex_december_metrics.to_flat_metrics(prefix="ex_december")
        disp_flat: dict[str, float] = {}
        for metric_key, stats in candidate.fold_dispersion.items():
            for stat_name in ("mean", "std", "min", "max"):
                disp_flat[f"fold_summary/{metric_key}_{stat_name}"] = stats[stat_name]

        tracker.log_metrics(run_id, {**pooled_flat, **ex_dec_flat, **disp_flat}, step=0)

        tracker.log_json_artifact(
            run_id,
            pm.calibration_curve_quantile.to_dict(),
            "calibration/calibrated_curve_pooled_quantile.json",
        )
        tracker.log_json_artifact(
            run_id,
            pm.calibration_curve_uniform.to_dict(),
            "calibration/calibrated_curve_pooled_uniform.json",
        )
        tracker.log_json_artifact(
            run_id,
            {
                "ece_companion_strategy": COMPANION_ECE_STRATEGY,
                "ece_n_bins": pm.calibration_curve_quantile.requested_n_bins,
                "ece_primary_strategy": PRIMARY_ECE_STRATEGY,
                "folds": [
                    {
                        "fold_index": rec.fold_index,
                        "fold_label": rec.fold_label,
                        "quantile": rec.metrics.calibration_curve_quantile.to_dict(),
                        "uniform": rec.metrics.calibration_curve_uniform.to_dict(),
                    }
                    for rec in candidate.fold_records
                ],
                "method": method.value,
            },
            "calibration/calibrated_curves_per_fold.json",
        )
        tracker.log_json_artifact(
            run_id,
            selection.to_dict(),
            "calibration/selection_decision.json",
        )
        tracker.log_json_artifact(
            run_id,
            {
                "fold_dispersion": candidate.fold_dispersion,
                "folds": [rec.to_deterministic_dict() for rec in candidate.fold_records],
                "method": method.value,
            },
            "evaluation/per_fold_metrics.json",
        )
        tracker.log_json_artifact(
            run_id,
            {
                "ex_december_metrics": candidate.ex_december_metrics.to_dict(
                    include_calibration_curves=False
                ),
                "holdout_rows_accessed": 0,
                "method": method.value,
                "pooled_metrics": pm.to_dict(include_calibration_curves=False),
                "tail_diagnostics": candidate.tail_diagnostics.to_dict(),
            },
            "evaluation/pooled_summary.json",
        )
        tracker.log_json_artifact(
            run_id,
            feature_lineage.to_artifact_dict(),
            "lineage/feature_list.json",
        )
        tracker.log_json_artifact(
            run_id,
            data_manifest_lineage.to_artifact_dict(),
            "lineage/data_manifest_hashes.json",
        )

        run_obj = tracker.client.get_run(run_id)
        artifact_uri = str(run_obj.info.artifact_uri)

    return LoggedRunSummary(
        experiment_id=experiment_id,
        experiment_name=experiment_name,
        run_id=run_id,
        run_name=run_name,
        tracking_uri=tracker.backend.tracking_uri,
        artifact_uri=artifact_uri,
        artifact_files=artifact_files,
    )


@dataclass(frozen=True)
class WalkForwardCalibrationReport:
    """Complete output of the ``M1-10`` 2025 expanding monthly walk-forward study."""

    model_config: Step3ModelConfig
    data_manifest_sha256: str | None
    evaluated_fold_range: str
    evaluated_fold_count: int
    evaluated_rows: int
    active_brt_days: int
    fold1_seed_rows: int
    candidates: dict[CalibratorMethod, CalibrationCandidateResult]
    selection: CalibrationSelectionDecision
    calibration_config: CalibrationConfig
    calibrated_oof_df: pl.DataFrame
    calibrated_oof_content_sha256: str
    holdout_rows_accessed: int
    total_elapsed_seconds: float

    def to_deterministic_dict(self) -> dict[str, Any]:
        """Serialize deterministic aggregated report (zero row-level data, zero volatile IDs)."""
        return {
            "active_brt_days": self.active_brt_days,
            "calibration_config": self.calibration_config.to_dict(),
            "candidates": {
                method.value: self.candidates[method].to_deterministic_dict()
                for method in CALIBRATOR_METHODS
            },
            "data_manifest_sha256": self.data_manifest_sha256,
            "evaluated_fold_count": self.evaluated_fold_count,
            "evaluated_fold_range": self.evaluated_fold_range,
            "evaluated_rows": self.evaluated_rows,
            "fold1_seed_rows": self.fold1_seed_rows,
            "holdout_rows_accessed": self.holdout_rows_accessed,
            "model_config_id": self.model_config.config_id,
            "protocol": {
                "arrival_cutoff_hours": CAUSAL_CUTOFF_HOURS,
                "departure_purge_hours": DEFAULT_DEPARTURE_PURGE_HOURS,
                "input_space": "raw_score_log_odds_decision_function",
                "metric_ece_companion_strategy": COMPANION_ECE_STRATEGY,
                "metric_ece_n_bins": DEFAULT_ECE_N_BINS,
                "metric_ece_primary_strategy": PRIMARY_ECE_STRATEGY,
                "protocol_name": "expanding_monthly_walk_forward_2025",
                "selection_rule_version": self.selection.rule_version,
                "sklearn_wrapper": "FrozenEstimator+CalibratedClassifierCV",
            },
            "schema_version": 1,
            "selection": self.selection.to_dict(),
            "target_column": self.model_config.target_column.value,
        }

    def to_runtime_audit_dict(
        self,
        *,
        calibrated_oof_path: Path | None = None,
    ) -> dict[str, Any]:
        """Serialize local runtime audit metadata (MLflow run IDs, timings, M1-13 handoff)."""
        return {
            "active_brt_days": self.active_brt_days,
            "calibrated_oof_content_sha256": self.calibrated_oof_content_sha256,
            "calibrated_oof_path": (
                calibrated_oof_path.as_posix() if calibrated_oof_path is not None else None
            ),
            "evaluated_fold_count": self.evaluated_fold_count,
            "evaluated_fold_range": self.evaluated_fold_range,
            "evaluated_rows": self.evaluated_rows,
            "executed_at_utc": datetime.now(UTC).isoformat(),
            "holdout_rows_accessed": self.holdout_rows_accessed,
            "mlflow_runs": {
                method.value: (
                    run_info.to_dict()
                    if (run_info := self.candidates[method].mlflow_run) is not None
                    else None
                )
                for method in CALIBRATOR_METHODS
            },
            "model_config_id": self.model_config.config_id,
            "selected_method": self.selection.selected_method.value,
            "total_elapsed_seconds": self.total_elapsed_seconds,
        }

    def format_text(self) -> str:
        """Render a concise side-by-side summary table of walk-forward 2025 results."""
        lines: list[str] = [
            "=== M1-10 Expanding Monthly Walk-Forward Probability Calibration (2025) ===",
            (
                f"Model: {self.model_config.config_id} | Target: "
                f"{self.model_config.target_column.value} | "
                f"Holdout rows accessed: {self.holdout_rows_accessed}"
            ),
            (
                f"Evaluated window: {self.evaluated_fold_range} BRT "
                f"({self.evaluated_fold_count} folds, {self.evaluated_rows:,} flights, "
                f"{self.active_brt_days} active BRT days; Fold 01 seed={self.fold1_seed_rows:,})"
            ),
            "",
            "--- Side-by-Side Pooled Forward 2025 Metrics (Folds 02..12) ---",
            (
                f"  {'Method':<16} {'ECE(Q10)':>9} {'ECE(U10)':>9} {'Brier':>9} "
                f"{'LogLoss':>9} {'BSS(P)':>8} {'ROC':>7} {'PR':>7} "
                f"{'P@5%Pl':>7} {'P@5%Dy':>7} {'Gates':>6}"
            ),
        ]
        for method in CALIBRATOR_METHODS:
            c = self.candidates[method]
            pm = c.pooled_metrics
            gate_str = "PASS" if c.hard_gates_passed else "FAIL"
            lines.append(
                f"  {method.display_label:<16} {pm.ece_quantile_10:>9.5f} "
                f"{pm.ece_uniform_10:>9.5f} {pm.brier:>9.5f} {pm.log_loss:>9.5f} "
                f"{pm.bss_causal_prior:>+8.4f} {pm.roc_auc:>7.4f} {pm.pr_auc:>7.4f} "
                f"{pm.precision_at_5pct_pooled * 100.0:>6.2f}% "
                f"{pm.daily_precision.unweighted_mean * 100.0:>6.2f}% {gate_str:>6}"
            )

        lines.extend(
            [
                "",
                "--- Per-Fold ECE(Q10) Dispersion & Ex-December (2025-02..2025-11) Diagnostic ---",
            ]
        )
        for method in CALIBRATOR_METHODS:
            c = self.candidates[method]
            dq = c.fold_dispersion["ece_quantile_10"]
            ex = c.ex_december_metrics
            td = c.tail_diagnostics
            lines.append(
                f"  {method.display_label:<16} fold ECE(Q10)={dq['mean']:.5f} +/- {dq['std']:.5f} "
                f"[{dq['min']:.5f}..{dq['max']:.5f}] | "
                f"ex-Dec ECE(Q10)={ex.ece_quantile_10:.5f} Brier={ex.brier:.5f} | "
                f"unique={td.unique_prob_count:,} zeros={td.exact_zero_count} "
                f"ones={td.exact_one_count}"
            )

        lines.extend(
            [
                "",
                "--- Pre-Registered Selection Decision (docs/EVALUATION.md Section 3.2) ---",
                f"  Selected Method: {self.selection.selected_method.value} "
                f"(fallback_to_identity={self.selection.fallback_to_identity})",
                f"  Rationale:       {self.selection.rationale}",
                f"  Elapsed:         {self.total_elapsed_seconds:.2f}s",
            ]
        )
        return "\n".join(lines)


def run_walk_forward_calibration_study(
    oof_source: Path | pl.DataFrame,
    *,
    model_config: Step3ModelConfig,
    repo_root: Path | None = None,
    manifest_path: Path | None = None,
    tracking_uri: str | None = None,
    artifact_root: Path | None = None,
    experiment_name: str = DEFAULT_CALIBRATION_EXPERIMENT_NAME,
    top_fraction: float = DEFAULT_PRECISION_AT_K_FRACTION,
    ece_n_bins: int = DEFAULT_ECE_N_BINS,
    output_report_path: Path | None = None,
    output_config_path: Path | None = None,
    output_calibrated_oof_path: Path | None = None,
    output_runtime_path: Path | None = None,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
) -> WalkForwardCalibrationReport:
    """Execute the strictly forward-in-time 2025 expanding monthly calibration study.

    Never reads 2026 holdout rows (``holdout_rows_accessed == 0``).
    """
    t_total_start = time.perf_counter()
    resolved_root = (repo_root if repo_root is not None else Path.cwd()).resolve()

    oof_df = load_and_validate_oof_predictions(oof_source)
    fold_specs = build_2025_rolling_origin_fold_specs()
    assert len(fold_specs) == ROLLING_ORIGIN_FOLD_COUNT

    fold1_seed_rows = oof_df.filter(pl.col("fold_index") == 1).height
    eval_specs = fold_specs[1:]  # Folds 02..12 (2025-02 .. 2025-12 BRT)
    evaluated_fold_range = f"{eval_specs[0].fold_label}..{eval_specs[-1].fold_label}"

    per_method_records: dict[CalibratorMethod, list[WalkForwardCalibrationFoldRecord]] = {
        method: [] for method in CALIBRATOR_METHODS
    }
    per_method_eval_probs: dict[CalibratorMethod, list[npt.NDArray[np.float64]]] = {
        method: [] for method in CALIBRATOR_METHODS
    }
    eval_chunks: list[pl.DataFrame] = []

    for spec in eval_specs:
        # Dual-purged strictly earlier 2025 OOF rows:
        #   VALIDATION_START_UTC <= dep_sched_utc < B_f - 48h AND arr_act_utc <= B_f - 2h.
        fit_mat = materialize_purged_training_window(
            oof_df,
            purge_spec=spec.purge_spec,
            window_start_utc=VALIDATION_START_UTC,
            label=f"cal_wf_fold_{spec.fold_index:02d}_{spec.fold_label}",
        )
        fit_df = fit_mat.train_df
        eval_df = oof_df.filter(
            (pl.col("dep_sched_utc") >= _utc_lit(spec.val_start_utc))
            & (pl.col("dep_sched_utc") < _utc_lit(spec.val_end_utc))
        )

        if fit_df.height == 0:
            raise SplitLeakageError(
                f"Calibration walk-forward fold {spec.fold_label!r} has 0 eligible fit rows."
            )
        if eval_df.height == 0:
            raise SplitLeakageError(
                f"Calibration walk-forward fold {spec.fold_label!r} has 0 evaluation rows."
            )

        max_fit_fold = int(fit_df["fold_index"].max())  # type: ignore[arg-type]
        if max_fit_fold >= spec.fold_index:
            raise SplitLeakageError(
                f"Calibration fold {spec.fold_label!r} leaked fit row from fold {max_fit_fold}."
            )
        if (
            fit_df.filter(
                pl.col("dep_sched_utc") >= _utc_lit(spec.purge_spec.departure_cutoff_utc)
            ).height
            > 0
        ):
            raise SplitLeakageError(
                f"Calibration fold {spec.fold_label!r} fit set violated 48h departure purge."
            )
        if (
            fit_df.filter(
                pl.col("arr_act_utc") > _utc_lit(spec.purge_spec.arrival_completion_cutoff_utc)
            ).height
            > 0
        ):
            raise SplitLeakageError(
                f"Calibration fold {spec.fold_label!r} fit set violated T-2h arrival cutoff."
            )
        if (
            eval_df.filter(pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_START_UTC)).height > 0
            or eval_df.filter(pl.col("fold_index") != spec.fold_index).height > 0
        ):
            raise SplitLeakageError(
                f"Calibration fold {spec.fold_label!r} eval slice has invalid fold/holdout rows."
            )

        fit_keys = set(fit_df[FLIGHT_KEY_COLUMN].to_list())
        eval_keys_list = eval_df[FLIGHT_KEY_COLUMN].to_list()
        if not fit_keys.isdisjoint(eval_keys_list):
            raise SplitLeakageError(
                f"Calibration fold {spec.fold_label!r} has overlapping flight_keys "
                "between fit and eval slices."
            )

        fit_raw_scores = fit_df["raw_score"].to_numpy().astype(np.float64)
        fit_y = fit_df["y_true"].to_numpy().astype(np.int8)
        fit_positives = int(np.sum(fit_y == 1))
        fit_prevalence = float(np.mean(fit_y.astype(np.float64)))

        eval_raw_scores = eval_df["raw_score"].to_numpy().astype(np.float64)
        eval_y = eval_df["y_true"].to_numpy().astype(np.int8)
        eval_prior_prev = eval_df["prior_train_prevalence"].to_numpy().astype(np.float64)
        eval_days = eval_df["dep_date_brt"].to_numpy().astype(np.str_)
        eval_keys = eval_df[FLIGHT_KEY_COLUMN].to_numpy().astype(np.str_)

        eval_chunks.append(eval_df)

        for method in CALIBRATOR_METHODS:
            t_fold = time.perf_counter()
            calibrator = ScoreCalibrator.fit_from_raw_scores(
                fit_raw_scores,
                fit_y,
                method=method,
                verify_sklearn_parity=True,
            )
            eval_probs = calibrator.predict_proba(eval_raw_scores)
            fit_seconds = time.perf_counter() - t_fold

            gate_check = calibrator.check_bounds_and_monotonicity(eval_raw_scores)
            tail_diag = compute_tail_discretization_diagnostics(eval_probs)
            fold_metrics = evaluate_binary_predictions(
                eval_y,
                eval_probs,
                causal_reference_prevalence=eval_prior_prev,
                brt_dates=eval_days,
                tie_breaker_keys=eval_keys,
                top_fraction=top_fraction,
                ece_n_bins=ece_n_bins,
            )

            per_method_records[method].append(
                WalkForwardCalibrationFoldRecord(
                    method=method,
                    fold_index=spec.fold_index,
                    fold_label=spec.fold_label,
                    fit_start_utc=VALIDATION_START_UTC.isoformat(),
                    fit_departure_cutoff_utc=spec.purge_spec.departure_cutoff_utc.isoformat(),
                    fit_arrival_cutoff_utc=(
                        spec.purge_spec.arrival_completion_cutoff_utc.isoformat()
                    ),
                    eval_start_utc=spec.val_start_utc.isoformat(),
                    eval_end_utc=spec.val_end_utc.isoformat(),
                    fit_rows=fit_mat.train_count,
                    fit_positives=fit_positives,
                    fit_prevalence=fit_prevalence,
                    purged_by_departure=fit_mat.purged_by_departure_count,
                    purged_by_arrival_tail=fit_mat.purged_by_arrival_tail_count,
                    fit_seconds=fit_seconds,
                    metrics=fold_metrics,
                    bounds_and_monotonicity=gate_check,
                    tail_diagnostics=tail_diag,
                    calibrator_params=calibrator.parameter_summary(),
                )
            )
            per_method_eval_probs[method].append(eval_probs)

    pooled_eval_df = pl.concat(eval_chunks, how="vertical").rechunk()
    pooled_y = pooled_eval_df["y_true"].to_numpy().astype(np.int8)
    pooled_prior_prev = pooled_eval_df["prior_train_prevalence"].to_numpy().astype(np.float64)
    pooled_days = pooled_eval_df["dep_date_brt"].to_numpy().astype(np.str_)
    pooled_keys = pooled_eval_df[FLIGHT_KEY_COLUMN].to_numpy().astype(np.str_)
    pooled_fold_indices = pooled_eval_df["fold_index"].to_numpy().astype(np.int16)
    ex_dec_mask = pooled_fold_indices < ROLLING_ORIGIN_FOLD_COUNT

    pooled_prob_arrays: dict[CalibratorMethod, npt.NDArray[np.float64]] = {
        method: np.concatenate(per_method_eval_probs[method]) for method in CALIBRATOR_METHODS
    }

    candidate_results: dict[CalibratorMethod, CalibrationCandidateResult] = {}
    for method in CALIBRATOR_METHODS:
        records = tuple(per_method_records[method])
        probs = pooled_prob_arrays[method]

        pooled_in_bounds = bool(
            np.all(np.isfinite(probs)) and np.all(probs >= 0.0) and np.all(probs <= 1.0)
        )
        all_folds_in_bounds = all(r.bounds_and_monotonicity.in_bounds for r in records)
        all_folds_monotonic = all(
            r.bounds_and_monotonicity.analytical_monotonic
            and r.bounds_and_monotonicity.grid_monotonic
            for r in records
        )
        hard_gates_passed = pooled_in_bounds and all_folds_in_bounds and all_folds_monotonic

        pooled_metrics = evaluate_binary_predictions(
            pooled_y,
            probs,
            causal_reference_prevalence=pooled_prior_prev,
            brt_dates=pooled_days,
            tie_breaker_keys=pooled_keys,
            top_fraction=top_fraction,
            ece_n_bins=ece_n_bins,
        )
        ex_dec_metrics = evaluate_binary_predictions(
            pooled_y[ex_dec_mask],
            probs[ex_dec_mask],
            causal_reference_prevalence=pooled_prior_prev[ex_dec_mask],
            brt_dates=pooled_days[ex_dec_mask],
            tie_breaker_keys=pooled_keys[ex_dec_mask],
            top_fraction=top_fraction,
            ece_n_bins=ece_n_bins,
        )
        max_parity = max(
            float(r.calibrator_params.get("sklearn_parity_max_abs_diff", 0.0)) for r in records
        )

        candidate_results[method] = CalibrationCandidateResult(
            method=method,
            fold_records=records,
            pooled_metrics=pooled_metrics,
            fold_dispersion=compute_calibration_fold_dispersion(records),
            tail_diagnostics=compute_tail_discretization_diagnostics(probs),
            ex_december_metrics=ex_dec_metrics,
            ex_december_tail_diagnostics=compute_tail_discretization_diagnostics(
                probs[ex_dec_mask]
            ),
            all_folds_in_bounds=all_folds_in_bounds,
            all_folds_monotonic=all_folds_monotonic,
            pooled_in_bounds=pooled_in_bounds,
            hard_gates_passed=hard_gates_passed,
            max_sklearn_parity_abs_diff=max_parity,
        )

    selection = select_calibration_method(candidate_results)
    selected_method = selection.selected_method
    selected_result = candidate_results[selected_method]
    active_brt_days = selected_result.pooled_metrics.daily_precision.day_count

    # Strictly forward-evaluated OOF handoff table (Folds 02..12 only; zero Fold 01 rows).
    calibrated_oof_df = pooled_eval_df.with_columns(
        pl.Series("prob_identity", pooled_prob_arrays[CalibratorMethod.IDENTITY], dtype=pl.Float64),
        pl.Series("prob_platt", pooled_prob_arrays[CalibratorMethod.PLATT], dtype=pl.Float64),
        pl.Series("prob_isotonic", pooled_prob_arrays[CalibratorMethod.ISOTONIC], dtype=pl.Float64),
        pl.Series("calibrated_prob", pooled_prob_arrays[selected_method], dtype=pl.Float64),
        pl.lit(selected_method.value, dtype=pl.String).alias("selected_calibrator_method"),
    ).rechunk()
    calibrated_oof_sha = compute_dataframe_content_hash(calibrated_oof_df)

    # Lineage & optional MLflow 3 SQLite logging.
    resolved_manifest_path = (
        manifest_path if manifest_path is not None else resolved_root / DEFAULT_MANIFEST_REL_PATH
    )
    data_manifest_lineage: DataManifestLineage | None = None
    if tracking_uri is not None or resolved_manifest_path.is_file():
        data_manifest_lineage = load_data_manifest_lineage(resolved_manifest_path)

    feature_lineage = build_feature_list_lineage(
        model_config.selected_feature_columns,
        step=FeatureStep.STEP_3_WEATHER_METAR,
        registry=registry,
    )
    git_lineage = resolve_git_lineage(resolved_root)

    if tracking_uri is not None:
        assert data_manifest_lineage is not None
        tracker = Mlflow3SqliteTracker(
            tracking_uri,
            base_dir=resolved_root,
            artifact_root=artifact_root,
        )
        logged_candidates: dict[CalibratorMethod, CalibrationCandidateResult] = {}
        for method in CALIBRATOR_METHODS:
            cand = candidate_results[method]
            run_summary = _log_calibration_candidate_to_mlflow(
                tracker=tracker,
                experiment_name=experiment_name,
                candidate=cand,
                selection=selection,
                model_config=model_config,
                feature_lineage=feature_lineage,
                data_manifest_lineage=data_manifest_lineage,
                git_lineage=git_lineage,
                evaluated_fold_range=evaluated_fold_range,
            )
            logged_candidates[method] = CalibrationCandidateResult(
                method=cand.method,
                fold_records=cand.fold_records,
                pooled_metrics=cand.pooled_metrics,
                fold_dispersion=cand.fold_dispersion,
                tail_diagnostics=cand.tail_diagnostics,
                ex_december_metrics=cand.ex_december_metrics,
                ex_december_tail_diagnostics=cand.ex_december_tail_diagnostics,
                all_folds_in_bounds=cand.all_folds_in_bounds,
                all_folds_monotonic=cand.all_folds_monotonic,
                pooled_in_bounds=cand.pooled_in_bounds,
                hard_gates_passed=cand.hard_gates_passed,
                max_sklearn_parity_abs_diff=cand.max_sklearn_parity_abs_diff,
                mlflow_run=run_summary,
            )
        candidate_results = logged_candidates

    sel_pm = candidate_results[selected_method].pooled_metrics
    calibration_config = CalibrationConfig(
        selected_method=selected_method,
        fallback_to_identity=selection.fallback_to_identity,
        model_config_id=model_config.config_id,
        target_column=model_config.target_column.value,
        feature_registry_version=model_config.feature_registry_version,
        feature_registry_schema_hash=model_config.feature_registry_schema_hash,
        evaluated_fold_range=evaluated_fold_range,
        evaluated_fold_count=len(eval_specs),
        evaluated_rows=pooled_eval_df.height,
        active_brt_days=active_brt_days,
        selection_rule_version=selection.rule_version,
        selection_rationale=selection.rationale,
        pooled_forward_metrics={
            "brier": sel_pm.brier,
            "bss_causal_prior": sel_pm.bss_causal_prior,
            "bss_realized": sel_pm.bss_realized,
            "ece_quantile_10": sel_pm.ece_quantile_10,
            "ece_uniform_10": sel_pm.ece_uniform_10,
            "log_loss": sel_pm.log_loss,
            "pr_auc": sel_pm.pr_auc,
            "precision_at_5pct_daily_mean": sel_pm.daily_precision.unweighted_mean,
            "precision_at_5pct_pooled": sel_pm.precision_at_5pct_pooled,
            "roc_auc": sel_pm.roc_auc,
        },
    )

    total_elapsed = time.perf_counter() - t_total_start
    report = WalkForwardCalibrationReport(
        model_config=model_config,
        data_manifest_sha256=(
            data_manifest_lineage.manifest_sha256 if data_manifest_lineage is not None else None
        ),
        evaluated_fold_range=evaluated_fold_range,
        evaluated_fold_count=len(eval_specs),
        evaluated_rows=pooled_eval_df.height,
        active_brt_days=active_brt_days,
        fold1_seed_rows=fold1_seed_rows,
        candidates=candidate_results,
        selection=selection,
        calibration_config=calibration_config,
        calibrated_oof_df=calibrated_oof_df,
        calibrated_oof_content_sha256=calibrated_oof_sha,
        holdout_rows_accessed=0,
        total_elapsed_seconds=total_elapsed,
    )

    if output_report_path is not None:
        _write_json_atomic(report.to_deterministic_dict(), output_report_path)
    if output_config_path is not None:
        save_calibration_config(calibration_config, output_config_path)
    if output_calibrated_oof_path is not None:
        _write_parquet_atomic(calibrated_oof_df, output_calibrated_oof_path)
    if output_runtime_path is not None:
        _write_json_atomic(
            report.to_runtime_audit_dict(calibrated_oof_path=output_calibrated_oof_path),
            output_runtime_path,
        )

    return report


def run_walk_forward_calibration_from_processed(
    processed_dir: Path,
    *,
    model_config_path: Path,
    repo_root: Path | None = None,
    manifest_path: Path | None = None,
    tracking_uri: str | None = None,
    artifact_root: Path | None = None,
    experiment_name: str = DEFAULT_CALIBRATION_EXPERIMENT_NAME,
    output_report_path: Path | None = None,
    output_config_path: Path | None = None,
    output_calibrated_oof_path: Path | None = None,
    output_runtime_path: Path | None = None,
) -> WalkForwardCalibrationReport:
    """Convenience entrypoint reading ``oof_step3_selected_2025.parquet`` from disk."""
    model_cfg = load_step3_model_config(model_config_path)
    oof_path = processed_dir / DEFAULT_STEP3_OOF_FILENAME
    return run_walk_forward_calibration_study(
        oof_path,
        model_config=model_cfg,
        repo_root=repo_root,
        manifest_path=manifest_path,
        tracking_uri=tracking_uri,
        artifact_root=artifact_root,
        experiment_name=experiment_name,
        output_report_path=output_report_path,
        output_config_path=output_config_path,
        output_calibrated_oof_path=output_calibrated_oof_path,
        output_runtime_path=output_runtime_path,
    )


__all__ = [
    "CALIBRATION_SELECTION_RULE_VERSION",
    "CALIBRATOR_METHODS",
    "DEFAULT_CALIBRATED_OOF_FILENAME",
    "DEFAULT_CALIBRATION_CONFIG_REL_PATH",
    "DEFAULT_CALIBRATION_EXPERIMENT_NAME",
    "DEFAULT_CALIBRATION_REPORT_REL_PATH",
    "DEFAULT_LAST_CALIBRATION_RUN_FILENAME",
    "OOF_SIGMOID_CONSISTENCY_TOL",
    "SKLEARN_PARITY_TOLERANCE",
    "CalibrationCandidateResult",
    "CalibrationConfig",
    "CalibrationSelectionCandidateSummary",
    "CalibrationSelectionDecision",
    "CalibratorMethod",
    "MonotonicityAndBoundsCheck",
    "RawScorePassthroughClassifier",
    "ScoreCalibrator",
    "TailDiscretizationDiagnostics",
    "WalkForwardCalibrationFoldRecord",
    "WalkForwardCalibrationReport",
    "compute_calibration_fold_dispersion",
    "compute_tail_discretization_diagnostics",
    "load_and_validate_oof_predictions",
    "load_calibration_config",
    "run_walk_forward_calibration_from_processed",
    "run_walk_forward_calibration_study",
    "save_calibration_config",
    "select_calibration_method",
    "stable_sigmoid",
]
