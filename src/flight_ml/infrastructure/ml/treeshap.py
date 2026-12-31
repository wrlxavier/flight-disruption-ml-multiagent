"""Native LightGBM C++ TreeSHAP local explainability for serving (`M1-11`).

Computes exact per-feature TreeSHAP contributions exclusively via LightGBM's
built-in C++ engine (``booster.predict(..., pred_contrib=True)``) with **zero**
external ``shap`` library dependency in the serving path.

Interpretability & Non-Causality Semantics
------------------------------------------
- **Uncalibrated log-odds scale:** TreeSHAP contributions explain the model's
  uncalibrated raw margin (log-odds score), **not** the post-hoc calibrated
  probability. For every row ``i``, exact additivity holds:
  ``base_value[i] + sum_j(contribution[i, j]) == raw_score[i]``.
  Post-hoc Platt calibration applies a monotonic sigmoid transform to the
  summed log-odds score afterward.
- **Associations, not causes:** Contributions quantify how each observed
  feature value shifts the tree ensemble's log-odds prediction relative to the
  training expectation. They reflect statistical associations learned from
  historical flights, **not** proven physical causation.

Allowed dependencies:
    Python standard library, ``numpy``, ``lightgbm``, and ``flight_ml.domain``
    only. Never imports ``flight_ml.presentation`` or offline evaluation/training
    modules so 2026 replay serving (``M2-02``) stays isolated from holdout
    firewall forbidden-caller segments.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt

from flight_ml.domain import (
    FEATURE_REGISTRY_V1,
    FeatureDriver,
    FeatureRegistry,
    FeatureValue,
)

DEFAULT_TOP_K_DRIVERS: int = 3
DEFAULT_SERVING_NUM_THREADS: int = 1
DEFAULT_ADDITIVITY_TOLERANCE: float = 1e-9

TREESHAP_CONTRIBUTION_SCALE: str = "uncalibrated_log_odds"
TREESHAP_INTERPRETATION_DISCLAIMER: str = (
    "TreeSHAP contributions explain the model's uncalibrated log-odds score, "
    "not the calibrated probability, and represent statistical associations "
    "learned by the tree ensemble, not causal effects."
)


def _validate_num_threads(num_threads: int) -> int:
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 1:
        raise ValueError(f"num_threads must be a positive integer >= 1; got {num_threads!r}.")
    return num_threads


def _validate_top_k(top_k: int, *, n_features: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be a positive integer >= 1; got {top_k!r}.")
    if top_k > n_features:
        raise ValueError(f"top_k ({top_k}) cannot exceed feature count ({n_features}).")
    return top_k


def _coerce_domain_feature_value(raw_value: Any, *, feature_name: str) -> FeatureValue:
    """Convert a raw Python/NumPy scalar into a valid domain :data:`FeatureValue`.

    Maps ``NaN`` floats to ``None`` (preserving missingness cleanly without
    failing :class:`FeatureDriver` finiteness checks) and rejects ``±inf`` or
    unsupported object types.
    """
    if raw_value is None:
        return None
    if isinstance(raw_value, np.generic):
        raw_value = raw_value.item()
    if isinstance(raw_value, (bool, int, str)):
        return raw_value
    if isinstance(raw_value, float):
        if math.isnan(raw_value):
            return None
        if not math.isfinite(raw_value):
            raise ValueError(f"Feature {feature_name!r} has non-finite value {raw_value!r}.")
        return raw_value
    raise ValueError(
        f"Feature {feature_name!r} has unsupported value type {type(raw_value).__name__}; "
        "expected float, int, bool, str, or None."
    )


def _validate_feature_matrix(
    x_matrix: npt.NDArray[Any],
    *,
    expected_features: int,
) -> npt.NDArray[np.float64]:
    arr = np.asarray(x_matrix, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != expected_features:
            raise ValueError(
                f"1-D feature row length ({arr.shape[0]}) does not match expected "
                f"feature count ({expected_features})."
            )
        arr = arr.reshape(1, expected_features)
    elif arr.ndim == 2:
        if arr.shape[1] != expected_features:
            raise ValueError(
                f"2-D feature matrix column count ({arr.shape[1]}) does not match expected "
                f"feature count ({expected_features})."
            )
        if arr.shape[0] == 0:
            raise ValueError("Feature matrix must contain at least one row.")
    else:
        raise ValueError(
            f"Feature matrix must be 1-D or 2-D; got {arr.ndim}-D array with shape {arr.shape}."
        )
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
    return arr


def _extract_raw_contributions(
    booster: lgb.Booster,
    x_2d: npt.NDArray[np.float64],
    *,
    num_threads: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Run LightGBM C++ TreeSHAP ``pred_contrib=True`` and split feature/base terms."""
    raw_output = booster.predict(
        x_2d,
        pred_contrib=True,
        num_threads=num_threads,
        validate_features=False,
    )
    if hasattr(raw_output, "toarray"):
        contrib_arr = np.asarray(raw_output.toarray(), dtype=np.float64)
    else:
        contrib_arr = np.asarray(raw_output, dtype=np.float64)

    n_rows, n_features = x_2d.shape
    expected_shape = (n_rows, n_features + 1)
    if contrib_arr.shape != expected_shape:
        raise ValueError(
            f"LightGBM pred_contrib=True returned shape {contrib_arr.shape}; "
            f"expected {expected_shape} for binary classification."
        )
    if not np.all(np.isfinite(contrib_arr)):
        raise ValueError("LightGBM pred_contrib=True returned non-finite contribution values.")

    feature_contribs = contrib_arr[:, :-1]
    base_values = contrib_arr[:, -1]
    return feature_contribs, base_values


@dataclass(frozen=True, slots=True)
class TreeShapExplanation:
    """Single-flight local TreeSHAP explanation in uncalibrated log-odds space."""

    raw_score: float
    base_value: float
    contributions_sum: float
    top_drivers: tuple[FeatureDriver, ...]
    scale: str = TREESHAP_CONTRIBUTION_SCALE
    disclaimer: str = TREESHAP_INTERPRETATION_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "base_value": self.base_value,
            "contributions_sum": self.contributions_sum,
            "disclaimer": self.disclaimer,
            "raw_score": self.raw_score,
            "scale": self.scale,
            "top_drivers": [
                {
                    "contribution": driver.contribution,
                    "direction": driver.direction.value,
                    "feature_name": driver.feature_name,
                    "feature_value": driver.feature_value,
                    "label": driver.label,
                }
                for driver in self.top_drivers
            ],
        }


@dataclass(frozen=True, slots=True)
class TreeShapAdditivityReport:
    """Summary of verifying ``base_value + sum(contributions) == raw_score``."""

    row_count: int
    feature_count: int
    tolerance: float
    max_abs_error: float
    mean_abs_error: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "feature_count": self.feature_count,
            "max_abs_error": self.max_abs_error,
            "mean_abs_error": self.mean_abs_error,
            "passed": self.passed,
            "row_count": self.row_count,
            "tolerance": self.tolerance,
        }


def extract_top_drivers(
    contributions: Sequence[float] | npt.NDArray[np.float64],
    *,
    feature_columns: Sequence[str],
    labels: Sequence[str],
    raw_values: Mapping[str, Any] | Sequence[Any] | None = None,
    top_k: int = DEFAULT_TOP_K_DRIVERS,
) -> tuple[FeatureDriver, ...]:
    """Select the top-k local :class:`FeatureDriver` entries by ``abs(contribution)``.

    Ranking order is strictly deterministic:
    ``(-abs(contribution), -contribution, feature_name)`` so larger absolute
    log-odds shifts come first, positive risk-increasing shifts break equal
    magnitude ties before negative shifts, and lexical feature name breaks
    identical-value ties.
    """
    n_features = len(feature_columns)
    if len(labels) != n_features:
        raise ValueError(
            f"labels length ({len(labels)}) must match feature_columns length ({n_features})."
        )
    contribs = np.asarray(contributions, dtype=np.float64)
    if contribs.ndim != 1 or contribs.shape[0] != n_features:
        raise ValueError(
            f"contributions must be a 1-D vector of length {n_features}; "
            f"got shape {contribs.shape}."
        )
    if not np.all(np.isfinite(contribs)):
        raise ValueError("contributions must contain only finite numbers.")

    k = _validate_top_k(top_k, n_features=n_features)

    if (
        raw_values is not None
        and not isinstance(raw_values, Mapping)
        and len(raw_values) != n_features
    ):
        raise ValueError(
            f"raw_values sequence length ({len(raw_values)}) must match "
            f"feature_columns length ({n_features})."
        )

    # Normalize -0.0 -> 0.0 and rank top-k deterministically without sorting all F entries.
    ranked = heapq.nsmallest(
        k,
        (
            (
                -abs(0.0 if float(contribs[idx]) == 0.0 else float(contribs[idx])),
                -(0.0 if float(contribs[idx]) == 0.0 else float(contribs[idx])),
                feature_columns[idx],
                idx,
            )
            for idx in range(n_features)
        ),
    )

    drivers: list[FeatureDriver] = []
    for _, neg_contrib, feature_name, idx in ranked:
        contrib_val = 0.0 if neg_contrib == 0.0 else -neg_contrib
        if raw_values is None:
            raw_val: Any = None
        elif isinstance(raw_values, Mapping):
            raw_val = raw_values.get(feature_name)
        else:
            raw_val = raw_values[idx]

        domain_val = _coerce_domain_feature_value(raw_val, feature_name=feature_name)
        drivers.append(
            FeatureDriver.from_contribution(
                feature_name=feature_name,
                feature_value=domain_val,
                contribution=contrib_val,
                label=labels[idx],
            )
        )
    return tuple(drivers)


def verify_treeshap_additivity(
    booster: lgb.Booster,
    x_matrix: npt.NDArray[Any],
    *,
    atol: float = DEFAULT_ADDITIVITY_TOLERANCE,
    num_threads: int = DEFAULT_SERVING_NUM_THREADS,
) -> TreeShapAdditivityReport:
    """Verify ``base_value + sum(contributions) == raw_score`` independently via LightGBM."""
    if (
        isinstance(atol, bool)
        or not isinstance(atol, (int, float))
        or not math.isfinite(atol)
        or atol < 0.0
    ):
        raise ValueError(f"atol must be a finite non-negative float; got {atol!r}.")
    threads = _validate_num_threads(num_threads)
    expected_features = int(booster.num_feature())
    x_2d = _validate_feature_matrix(x_matrix, expected_features=expected_features)

    raw_scores = np.asarray(
        booster.predict(
            x_2d,
            raw_score=True,
            num_threads=threads,
            validate_features=False,
        ),
        dtype=np.float64,
    )
    if raw_scores.ndim != 1 or raw_scores.shape[0] != x_2d.shape[0]:
        raise ValueError(
            f"LightGBM raw_score=True returned unexpected shape {raw_scores.shape}; "
            f"expected ({x_2d.shape[0]},)."
        )
    if not np.all(np.isfinite(raw_scores)):
        raise ValueError("LightGBM raw_score=True returned non-finite scores.")

    feature_contribs, base_values = _extract_raw_contributions(
        booster,
        x_2d,
        num_threads=threads,
    )
    reconstructed = base_values + np.sum(feature_contribs, axis=1)
    abs_errors = np.abs(reconstructed - raw_scores)
    max_err = float(np.max(abs_errors))
    mean_err = float(np.mean(abs_errors))

    return TreeShapAdditivityReport(
        row_count=int(x_2d.shape[0]),
        feature_count=expected_features,
        tolerance=float(atol),
        max_abs_error=max_err,
        mean_abs_error=mean_err,
        passed=bool(max_err <= float(atol)),
    )


class TreeShapExplainer:
    """Native LightGBM C++ TreeSHAP serving explainer (zero external ``shap`` dependency).

    Caches ordered feature names and human-readable labels from
    :class:`FeatureRegistry` once at initialization so single-flight serving
    explanations avoid per-request registry lookups and run inside the
    ``P95 < 25 ms`` 1-thread CPU budget.
    """

    def __init__(
        self,
        booster: lgb.Booster,
        *,
        feature_columns: Sequence[str],
        registry: FeatureRegistry = FEATURE_REGISTRY_V1,
        num_threads: int = DEFAULT_SERVING_NUM_THREADS,
        top_k: int = DEFAULT_TOP_K_DRIVERS,
    ) -> None:
        if not isinstance(booster, lgb.Booster):
            raise TypeError(f"booster must be a lightgbm.Booster; got {type(booster).__name__}.")
        feat_tuple = tuple(str(col) for col in feature_columns)
        if not feat_tuple:
            raise ValueError("feature_columns must be non-empty.")
        if len(set(feat_tuple)) != len(feat_tuple):
            raise ValueError("feature_columns must not contain duplicate names.")

        booster_features = int(booster.num_feature())
        if len(feat_tuple) != booster_features:
            raise ValueError(
                f"feature_columns length ({len(feat_tuple)}) does not match "
                f"booster.num_feature() ({booster_features})."
            )

        # Resolve and cache all human-readable TreeSHAP labels upfront (fails fast on unknown).
        labels_tuple = tuple(registry.treeshap_label(name) for name in feat_tuple)

        self._booster = booster
        self._feature_columns = feat_tuple
        self._labels = labels_tuple
        self._registry = registry
        self._num_threads = _validate_num_threads(num_threads)
        self._top_k = _validate_top_k(top_k, n_features=len(feat_tuple))

    @property
    def booster(self) -> lgb.Booster:
        """Underlying fitted LightGBM booster."""
        return self._booster

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """Exact ordered model feature names matching booster column indices."""
        return self._feature_columns

    @property
    def labels(self) -> tuple[str, ...]:
        """Pre-resolved human-readable TreeSHAP labels matching ``feature_columns``."""
        return self._labels

    @property
    def num_threads(self) -> int:
        """Default CPU thread count used for LightGBM inference."""
        return self._num_threads

    @property
    def top_k(self) -> int:
        """Default number of top local drivers returned per prediction."""
        return self._top_k

    def predict_raw_score(
        self,
        x_matrix: npt.NDArray[Any],
        *,
        num_threads: int | None = None,
    ) -> npt.NDArray[np.float64]:
        """Predict uncalibrated log-odds raw scores without computing TreeSHAP."""
        threads = self._num_threads if num_threads is None else _validate_num_threads(num_threads)
        x_2d = _validate_feature_matrix(x_matrix, expected_features=len(self._feature_columns))
        scores = np.asarray(
            self._booster.predict(
                x_2d,
                raw_score=True,
                num_threads=threads,
                validate_features=False,
            ),
            dtype=np.float64,
        )
        if scores.ndim != 1 or scores.shape[0] != x_2d.shape[0]:
            raise ValueError(f"LightGBM raw_score=True returned unexpected shape {scores.shape}.")
        if not np.all(np.isfinite(scores)):
            raise ValueError("LightGBM raw_score=True returned non-finite scores.")
        return scores

    def predict_contributions(
        self,
        x_matrix: npt.NDArray[Any],
        *,
        num_threads: int | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return ``(feature_contributions, base_values)`` via native ``pred_contrib=True``."""
        threads = self._num_threads if num_threads is None else _validate_num_threads(num_threads)
        x_2d = _validate_feature_matrix(x_matrix, expected_features=len(self._feature_columns))
        return _extract_raw_contributions(self._booster, x_2d, num_threads=threads)

    def explain_row(
        self,
        x_row: npt.NDArray[Any],
        *,
        raw_values: Mapping[str, Any] | Sequence[Any] | None = None,
        top_k: int | None = None,
        num_threads: int | None = None,
    ) -> TreeShapExplanation:
        """Compute uncalibrated log-odds score and top-k drivers in one ``pred_contrib=True`` call.

        Uses exact TreeSHAP additivity (``raw_score = base_value + sum(contributions)``)
        so serving pays only one C++ LightGBM pass rather than calling ``predict`` twice.
        Pass ``raw_values`` carrying original domain values (e.g., string ICAO codes
        like ``"SBSP"`` and ``None`` for missing observations) so drivers never expose
        internal integer category codes.
        """
        x_2d = _validate_feature_matrix(x_row, expected_features=len(self._feature_columns))
        if x_2d.shape[0] != 1:
            raise ValueError(
                f"explain_row expects a single row (1, {len(self._feature_columns)}); "
                f"got shape {x_2d.shape}."
            )
        k = (
            self._top_k
            if top_k is None
            else _validate_top_k(top_k, n_features=len(self._feature_columns))
        )
        feature_contribs, base_values = self.predict_contributions(
            x_2d,
            num_threads=num_threads,
        )
        row_contribs = feature_contribs[0]
        base_val = float(base_values[0])
        contrib_sum = float(np.sum(row_contribs))
        raw_score = base_val + contrib_sum

        effective_raw_values: Mapping[str, Any] | Sequence[Any] = (
            raw_values if raw_values is not None else x_2d[0].tolist()
        )
        top_drivers = extract_top_drivers(
            row_contribs,
            feature_columns=self._feature_columns,
            labels=self._labels,
            raw_values=effective_raw_values,
            top_k=k,
        )
        return TreeShapExplanation(
            raw_score=raw_score,
            base_value=base_val,
            contributions_sum=contrib_sum,
            top_drivers=top_drivers,
        )

    def explain_batch(
        self,
        x_matrix: npt.NDArray[Any],
        *,
        raw_rows: Sequence[Mapping[str, Any] | Sequence[Any]] | None = None,
        top_k: int | None = None,
        num_threads: int | None = None,
    ) -> tuple[TreeShapExplanation, ...]:
        """Compute local TreeSHAP explanations for every row in ``x_matrix``."""
        x_2d = _validate_feature_matrix(x_matrix, expected_features=len(self._feature_columns))
        n_rows = x_2d.shape[0]
        if raw_rows is not None and len(raw_rows) != n_rows:
            raise ValueError(
                f"raw_rows length ({len(raw_rows)}) must match x_matrix row count ({n_rows})."
            )
        k = (
            self._top_k
            if top_k is None
            else _validate_top_k(top_k, n_features=len(self._feature_columns))
        )
        feature_contribs, base_values = self.predict_contributions(
            x_2d,
            num_threads=num_threads,
        )
        explanations: list[TreeShapExplanation] = []
        for row_idx in range(n_rows):
            row_contribs = feature_contribs[row_idx]
            base_val = float(base_values[row_idx])
            contrib_sum = float(np.sum(row_contribs))
            effective_raw: Mapping[str, Any] | Sequence[Any] = (
                raw_rows[row_idx] if raw_rows is not None else x_2d[row_idx].tolist()
            )
            drivers = extract_top_drivers(
                row_contribs,
                feature_columns=self._feature_columns,
                labels=self._labels,
                raw_values=effective_raw,
                top_k=k,
            )
            explanations.append(
                TreeShapExplanation(
                    raw_score=base_val + contrib_sum,
                    base_value=base_val,
                    contributions_sum=contrib_sum,
                    top_drivers=drivers,
                )
            )
        return tuple(explanations)

    def verify_additivity(
        self,
        x_matrix: npt.NDArray[Any],
        *,
        atol: float = DEFAULT_ADDITIVITY_TOLERANCE,
        num_threads: int | None = None,
    ) -> TreeShapAdditivityReport:
        """Verify exact TreeSHAP additivity against ``predict(raw_score=True)``."""
        threads = self._num_threads if num_threads is None else _validate_num_threads(num_threads)
        return verify_treeshap_additivity(
            self._booster,
            x_matrix,
            atol=atol,
            num_threads=threads,
        )
