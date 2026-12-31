"""Pickle-free atomic champion serving bundle and MLflow 3 ``pyfunc`` loader (`M1-12`).

Packages the fitted LightGBM booster, serialized categorical encoder,
``FrozenEstimator``-derived post-hoc calibrator, feature-registry contract, and
lineage metadata into a single self-contained, human-readable directory with
**zero** ``pickle`` / ``cloudpickle`` model serialization.

Serving & Holdout Firewall Isolation
------------------------------------
This module deliberately lives under ``flight_ml.infrastructure.ml`` (never
under any ``HoldoutFirewall`` forbidden-caller module segment such as
``train``, ``calibration``, ``calibrator``, ``rolling_origin``, or
``ablation``) and imports **only** the Python standard library, ``numpy``,
``lightgbm``, ``flight_ml.domain``, and
:mod:`flight_ml.infrastructure.ml.treeshap`. Both ``M1-14`` blind 2026 holdout
evaluation and ``M2-02`` 2026 replay serving can therefore load
``models:/<model-name>@champion`` cleanly without pulling in offline training
or evaluation modules.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt

from flight_ml.domain import (
    FEATURE_REGISTRY_V1,
    FORBIDDEN_OBSERVATION_HELPER_COLUMNS,
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    FeatureDriver,
    FeatureRegistry,
    InvalidProbabilityError,
)
from flight_ml.infrastructure.ml.treeshap import (
    DEFAULT_SERVING_NUM_THREADS,
    DEFAULT_TOP_K_DRIVERS,
    TREESHAP_CONTRIBUTION_SCALE,
    TREESHAP_INTERPRETATION_DISCLAIMER,
    TreeShapExplainer,
)

ATOMIC_BUNDLE_SCHEMA_VERSION: int = 1

BOOSTER_ARTIFACT_FILENAME: str = "booster.txt"
ENCODER_ARTIFACT_FILENAME: str = "encoder.json"
CALIBRATOR_ARTIFACT_FILENAME: str = "calibrator.json"
METADATA_ARTIFACT_FILENAME: str = "metadata.json"
FEATURE_LIST_ARTIFACT_FILENAME: str = "feature_list.json"
DATA_MANIFEST_ARTIFACT_FILENAME: str = "data_manifest_hashes.json"

REQUIRED_BUNDLE_FILENAMES: tuple[str, ...] = (
    BOOSTER_ARTIFACT_FILENAME,
    ENCODER_ARTIFACT_FILENAME,
    CALIBRATOR_ARTIFACT_FILENAME,
    METADATA_ARTIFACT_FILENAME,
    FEATURE_LIST_ARTIFACT_FILENAME,
    DATA_MANIFEST_ARTIFACT_FILENAME,
)

_SUPPORTED_CALIBRATOR_METHODS: frozenset[str] = frozenset({"identity", "platt", "isotonic"})


def _write_json_atomic(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, path)


def _stable_sigmoid(raw_scores: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Compute numerically stable logistic sigmoid ``1 / (1 + exp(-s))`` in ``[0.0, 1.0]``."""
    out = np.empty_like(raw_scores, dtype=np.float64)
    non_neg = raw_scores >= 0.0
    out[non_neg] = 1.0 / (1.0 + np.exp(-raw_scores[non_neg]))
    exp_neg = np.exp(raw_scores[~non_neg])
    out[~non_neg] = exp_neg / (1.0 + exp_neg)
    return np.clip(out, 0.0, 1.0)


@dataclass(frozen=True)
class ServingCategoricalEncoder:
    """Zero-Polars, JSON-serializable categorical encoder matching offline training encoding.

    Uses the exact schema produced by ``CategoricalVocabEncoder.to_dict()`` so
    offline training (`M1-08`..`M1-12`) and online serving (`M2-02`) share
    bit-identical float64 encoding with unseen categories and nulls mapped to
    ``float('nan')`` (LightGBM native missing-category handling).
    """

    feature_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    vocabularies: dict[str, dict[str, int]]

    def __post_init__(self) -> None:
        if not self.feature_columns:
            raise ValueError("ServingCategoricalEncoder.feature_columns must be non-empty.")
        feat_set = set(self.feature_columns)
        if len(feat_set) != len(self.feature_columns):
            raise ValueError("ServingCategoricalEncoder.feature_columns must not have duplicates.")
        cat_set = set(self.categorical_columns)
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

    def transform_row(self, row: Mapping[str, Any]) -> npt.NDArray[np.float64]:
        """Encode one raw feature mapping into a contiguous ``(1, F)`` ``float64`` matrix."""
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

    def transform_rows(self, rows: Sequence[Mapping[str, Any]]) -> npt.NDArray[np.float64]:
        """Encode a non-empty sequence of raw feature mappings into ``(N, F)`` ``float64``."""
        if not rows:
            raise ValueError("rows must contain at least one feature mapping.")
        n_rows = len(rows)
        n_features = len(self.feature_columns)
        matrix = np.empty((n_rows, n_features), dtype=np.float64)
        nan_val = float("nan")
        vocabs = self.vocabularies

        for row_idx, row in enumerate(rows):
            for col_idx, col_name in enumerate(self.feature_columns):
                if col_name not in row:
                    raise KeyError(f"Row {row_idx} missing required feature {col_name!r}.")
                raw_val = row[col_name]
                vocab = vocabs.get(col_name)
                if vocab is not None:
                    if raw_val is None:
                        matrix[row_idx, col_idx] = nan_val
                    else:
                        code = vocab.get(str(raw_val))
                        matrix[row_idx, col_idx] = float(code) if code is not None else nan_val
                elif raw_val is None:
                    matrix[row_idx, col_idx] = nan_val
                else:
                    matrix[row_idx, col_idx] = float(raw_val)
        return matrix

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the canonical deterministic dictionary schema."""
        return {
            "categorical_columns": list(self.categorical_columns),
            "feature_columns": list(self.feature_columns),
            "vocabularies": {
                col: dict(sorted(self.vocabularies[col].items()))
                for col in self.categorical_columns
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ServingCategoricalEncoder:
        """Deserialize from ``encoder.json`` / ``CategoricalVocabEncoder.to_dict()``."""
        feature_columns = tuple(str(c) for c in payload["feature_columns"])
        categorical_columns = tuple(str(c) for c in payload["categorical_columns"])
        raw_vocabs = payload["vocabularies"]
        if not isinstance(raw_vocabs, Mapping):
            raise ValueError("encoder.json vocabularies must be a mapping.")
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
class ServingScoreCalibrator:
    """Zero-sklearn, JSON-serializable post-hoc calibrator for atomic serving.

    Consumes the exact JSON schema produced by ``ScoreCalibrator.to_dict()``
    (``schema_version == 1``) for ``identity``, ``platt``, and ``isotonic``
    methods with exact NumPy numerical parity (``< 1e-15``).
    """

    method: str
    platt_a: float | None = None
    platt_b: float | None = None
    isotonic_x_thresholds: tuple[float, ...] = ()
    isotonic_y_thresholds: tuple[float, ...] = ()
    isotonic_x_min: float | None = None
    isotonic_x_max: float | None = None
    sklearn_parity_max_abs_diff: float = 0.0

    def __post_init__(self) -> None:
        clean_method = str(self.method).strip().lower()
        if clean_method not in _SUPPORTED_CALIBRATOR_METHODS:
            raise ValueError(
                f"Unsupported calibrator method {self.method!r}; "
                f"expected one of {sorted(_SUPPORTED_CALIBRATOR_METHODS)}."
            )
        object.__setattr__(self, "method", clean_method)

        if clean_method == "platt":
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
        elif clean_method == "isotonic":
            if not self.isotonic_x_thresholds or len(self.isotonic_x_thresholds) != len(
                self.isotonic_y_thresholds
            ):
                raise ValueError(
                    "Isotonic calibrator requires non-empty x/y threshold sequences of equal len."
                )
            x_arr = np.asarray(self.isotonic_x_thresholds, dtype=np.float64)
            y_arr = np.asarray(self.isotonic_y_thresholds, dtype=np.float64)
            if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
                raise InvalidProbabilityError("Isotonic thresholds must be finite floats.")
            if np.any(y_arr < 0.0) or np.any(y_arr > 1.0):
                raise InvalidProbabilityError("Isotonic y_thresholds must lie in [0.0, 1.0].")
            x_min = float(x_arr[0]) if self.isotonic_x_min is None else float(self.isotonic_x_min)
            x_max = float(x_arr[-1]) if self.isotonic_x_max is None else float(self.isotonic_x_max)
            object.__setattr__(self, "isotonic_x_min", x_min)
            object.__setattr__(self, "isotonic_x_max", x_max)

    def predict_proba(
        self,
        raw_scores: Sequence[float] | npt.NDArray[Any],
    ) -> npt.NDArray[np.float64]:
        """Map 1-D finite raw log-odds scores to calibrated probabilities in ``[0.0, 1.0]``."""
        scores = np.asarray(raw_scores, dtype=np.float64)
        if scores.ndim != 1 or scores.size == 0 or not np.all(np.isfinite(scores)):
            raise InvalidProbabilityError(
                f"raw_scores must be a non-empty finite 1-D array; got shape {scores.shape}."
            )

        if self.method == "identity":
            probs = _stable_sigmoid(scores)
        elif self.method == "platt":
            assert self.platt_a is not None
            assert self.platt_b is not None
            probs = _stable_sigmoid(-(self.platt_a * scores + self.platt_b))
        else:
            assert self.isotonic_x_min is not None
            assert self.isotonic_x_max is not None
            x_arr = np.asarray(self.isotonic_x_thresholds, dtype=np.float64)
            y_arr = np.asarray(self.isotonic_y_thresholds, dtype=np.float64)
            clipped = np.clip(scores, self.isotonic_x_min, self.isotonic_x_max)
            probs = np.clip(np.interp(clipped, x_arr, y_arr), 0.0, 1.0)

        if not np.all(np.isfinite(probs)) or np.any(probs < 0.0) or np.any(probs > 1.0):
            raise InvalidProbabilityError(
                f"ServingScoreCalibrator({self.method!r}) emitted out-of-bounds probabilities."
            )
        return probs

    def to_dict(self) -> dict[str, Any]:
        """Serialize to ``calibrator.json`` matching ``ScoreCalibrator.to_dict()``."""
        payload: dict[str, Any] = {
            "method": self.method,
            "schema_version": 1,
            "sklearn_parity_max_abs_diff": self.sklearn_parity_max_abs_diff,
        }
        if self.method == "platt":
            payload["platt_a"] = self.platt_a
            payload["platt_b"] = self.platt_b
        elif self.method == "isotonic":
            payload["isotonic_x_max"] = self.isotonic_x_max
            payload["isotonic_x_min"] = self.isotonic_x_min
            payload["isotonic_x_thresholds"] = list(self.isotonic_x_thresholds)
            payload["isotonic_y_thresholds"] = list(self.isotonic_y_thresholds)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ServingScoreCalibrator:
        """Deserialize from ``calibrator.json`` / ``ScoreCalibrator.to_dict()``."""
        if int(payload.get("schema_version", 0)) != 1:
            raise ValueError(
                f"Unsupported calibrator schema_version={payload.get('schema_version')!r}; "
                "expected 1."
            )
        method = str(payload["method"]).strip().lower()
        parity = float(payload.get("sklearn_parity_max_abs_diff", 0.0))
        if method == "identity":
            return cls(method=method, sklearn_parity_max_abs_diff=parity)
        if method == "platt":
            return cls(
                method=method,
                platt_a=float(payload["platt_a"]),
                platt_b=float(payload["platt_b"]),
                sklearn_parity_max_abs_diff=parity,
            )
        raw_x = payload.get("isotonic_x_thresholds")
        raw_y = payload.get("isotonic_y_thresholds")
        if not isinstance(raw_x, Sequence) or not isinstance(raw_y, Sequence):
            raise ValueError("Isotonic calibrator payload missing x/y threshold sequences.")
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


@dataclass(frozen=True)
class AtomicChampionMetadata:
    """Immutable schema, window, and lineage metadata embedded in every registered version."""

    schema_version: int
    model_config_id: str
    target_column: str
    feature_step: str
    feature_registry_version: str
    feature_registry_schema_hash: str
    feature_list_sha256: str
    feature_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    calibrator_method: str
    num_trees: int
    num_leaves: int
    training_window: str
    training_window_start_utc: str
    training_window_end_utc: str
    training_arrival_cutoff_utc: str
    training_rows: int
    train_arrivals_in_2025_or_later: int
    calibration_window: str
    calibration_window_start_utc: str
    calibration_window_end_utc: str
    calibration_arrival_cutoff_utc: str
    calibration_rows: int
    calibration_arrivals_in_2026_or_later: int
    holdout_rows_accessed: int
    data_manifest_sha256: str
    git_commit: str
    git_dirty: str
    feature_matrix_manifest_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != ATOMIC_BUNDLE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported AtomicChampionMetadata schema_version={self.schema_version!r}; "
                f"expected {ATOMIC_BUNDLE_SCHEMA_VERSION}."
            )
        if not self.feature_columns:
            raise ValueError("AtomicChampionMetadata.feature_columns must be non-empty.")
        if self.holdout_rows_accessed != 0:
            raise ValueError(
                "AtomicChampionMetadata must have holdout_rows_accessed == 0; "
                f"got {self.holdout_rows_accessed}."
            )
        if self.train_arrivals_in_2025_or_later != 0:
            raise ValueError(
                "Champion booster training window must have 0 arrivals in 2025+; "
                f"got {self.train_arrivals_in_2025_or_later}."
            )
        if self.calibration_arrivals_in_2026_or_later != 0:
            raise ValueError(
                "Champion calibrator fitting window must have 0 arrivals in 2026+; "
                f"got {self.calibration_arrivals_in_2026_or_later}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a deterministic JSON-compatible dictionary."""
        return {
            "calibration_arrival_cutoff_utc": self.calibration_arrival_cutoff_utc,
            "calibration_arrivals_in_2026_or_later": self.calibration_arrivals_in_2026_or_later,
            "calibration_rows": self.calibration_rows,
            "calibration_window": self.calibration_window,
            "calibration_window_end_utc": self.calibration_window_end_utc,
            "calibration_window_start_utc": self.calibration_window_start_utc,
            "calibrator_method": self.calibrator_method,
            "categorical_columns": list(self.categorical_columns),
            "data_manifest_sha256": self.data_manifest_sha256,
            "feature_columns": list(self.feature_columns),
            "feature_list_sha256": self.feature_list_sha256,
            "feature_matrix_manifest_sha256": self.feature_matrix_manifest_sha256,
            "feature_registry_schema_hash": self.feature_registry_schema_hash,
            "feature_registry_version": self.feature_registry_version,
            "feature_step": self.feature_step,
            "git_commit": self.git_commit,
            "git_dirty": self.git_dirty,
            "holdout_rows_accessed": self.holdout_rows_accessed,
            "model_config_id": self.model_config_id,
            "num_leaves": self.num_leaves,
            "num_trees": self.num_trees,
            "schema_version": self.schema_version,
            "target_column": self.target_column,
            "train_arrivals_in_2025_or_later": self.train_arrivals_in_2025_or_later,
            "training_arrival_cutoff_utc": self.training_arrival_cutoff_utc,
            "training_rows": self.training_rows,
            "training_window": self.training_window,
            "training_window_end_utc": self.training_window_end_utc,
            "training_window_start_utc": self.training_window_start_utc,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AtomicChampionMetadata:
        """Deserialize metadata from ``metadata.json``."""
        raw_fm = payload.get("feature_matrix_manifest_sha256")
        return cls(
            schema_version=int(payload["schema_version"]),
            model_config_id=str(payload["model_config_id"]),
            target_column=str(payload["target_column"]),
            feature_step=str(payload["feature_step"]),
            feature_registry_version=str(payload["feature_registry_version"]),
            feature_registry_schema_hash=str(payload["feature_registry_schema_hash"]),
            feature_list_sha256=str(payload["feature_list_sha256"]),
            feature_columns=tuple(str(c) for c in payload["feature_columns"]),
            categorical_columns=tuple(str(c) for c in payload["categorical_columns"]),
            calibrator_method=str(payload["calibrator_method"]),
            num_trees=int(payload["num_trees"]),
            num_leaves=int(payload["num_leaves"]),
            training_window=str(payload["training_window"]),
            training_window_start_utc=str(payload["training_window_start_utc"]),
            training_window_end_utc=str(payload["training_window_end_utc"]),
            training_arrival_cutoff_utc=str(payload["training_arrival_cutoff_utc"]),
            training_rows=int(payload["training_rows"]),
            train_arrivals_in_2025_or_later=int(payload["train_arrivals_in_2025_or_later"]),
            calibration_window=str(payload["calibration_window"]),
            calibration_window_start_utc=str(payload["calibration_window_start_utc"]),
            calibration_window_end_utc=str(payload["calibration_window_end_utc"]),
            calibration_arrival_cutoff_utc=str(payload["calibration_arrival_cutoff_utc"]),
            calibration_rows=int(payload["calibration_rows"]),
            calibration_arrivals_in_2026_or_later=int(
                payload["calibration_arrivals_in_2026_or_later"]
            ),
            holdout_rows_accessed=int(payload["holdout_rows_accessed"]),
            data_manifest_sha256=str(payload["data_manifest_sha256"]),
            git_commit=str(payload["git_commit"]),
            git_dirty=str(payload["git_dirty"]),
            feature_matrix_manifest_sha256=str(raw_fm) if raw_fm is not None else None,
        )


@dataclass(frozen=True, slots=True)
class SingleFlightPrediction:
    """Single-flight calibrated probability and optional native TreeSHAP explanation."""

    raw_score: float
    calibrated_probability: float
    base_value: float | None
    contributions_sum: float | None
    top_drivers: tuple[FeatureDriver, ...]
    feature_registry_version: str
    calibrator_method: str
    scale: str = TREESHAP_CONTRIBUTION_SCALE
    disclaimer: str = TREESHAP_INTERPRETATION_DISCLAIMER


class AtomicChampionBundle:
    """Atomic serving artifact bundling LightGBM booster, encoder, calibrator, and registry."""

    def __init__(
        self,
        *,
        booster: lgb.Booster,
        encoder: ServingCategoricalEncoder,
        calibrator: ServingScoreCalibrator,
        metadata: AtomicChampionMetadata,
        feature_list_artifact: Mapping[str, Any],
        data_manifest_artifact: Mapping[str, Any],
        registry: FeatureRegistry = FEATURE_REGISTRY_V1,
        num_threads: int = DEFAULT_SERVING_NUM_THREADS,
        top_k: int = DEFAULT_TOP_K_DRIVERS,
    ) -> None:
        if not isinstance(booster, lgb.Booster):
            raise TypeError(f"booster must be a lightgbm.Booster; got {type(booster).__name__}.")
        if encoder.feature_columns != metadata.feature_columns:
            raise ValueError("Encoder feature_columns do not match metadata.feature_columns.")
        if encoder.categorical_columns != metadata.categorical_columns:
            raise ValueError(
                "Encoder categorical_columns do not match metadata.categorical_columns."
            )
        if calibrator.method != metadata.calibrator_method:
            raise ValueError(
                f"Calibrator method ({calibrator.method!r}) does not match "
                f"metadata.calibrator_method ({metadata.calibrator_method!r})."
            )
        if int(booster.num_feature()) != len(metadata.feature_columns):
            raise ValueError(
                f"Booster feature count ({booster.num_feature()}) does not match "
                f"metadata feature count ({len(metadata.feature_columns)})."
            )

        self._booster = booster
        self._encoder = encoder
        self._calibrator = calibrator
        self._metadata = metadata
        self._feature_list_artifact = dict(feature_list_artifact)
        self._data_manifest_artifact = dict(data_manifest_artifact)
        self._explainer = TreeShapExplainer(
            booster,
            feature_columns=metadata.feature_columns,
            registry=registry,
            num_threads=num_threads,
            top_k=top_k,
        )

    @property
    def booster(self) -> lgb.Booster:
        return self._booster

    @property
    def encoder(self) -> ServingCategoricalEncoder:
        return self._encoder

    @property
    def calibrator(self) -> ServingScoreCalibrator:
        return self._calibrator

    @property
    def metadata(self) -> AtomicChampionMetadata:
        return self._metadata

    @property
    def explainer(self) -> TreeShapExplainer:
        return self._explainer

    @property
    def feature_list_artifact(self) -> dict[str, Any]:
        return dict(self._feature_list_artifact)

    @property
    def data_manifest_artifact(self) -> dict[str, Any]:
        return dict(self._data_manifest_artifact)

    def validate_schema_compatibility(
        self,
        *,
        registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    ) -> list[str]:
        """Return schema-incompatibility issues against ``registry`` (empty means compatible)."""
        issues: list[str] = []
        meta = self._metadata

        if meta.feature_registry_version != registry.version:
            issues.append(
                f"feature_registry_version mismatch: bundle has "
                f"{meta.feature_registry_version!r}, expected {registry.version!r}."
            )
        if meta.feature_registry_schema_hash != registry.schema_hash:
            issues.append(
                f"feature_registry_schema_hash mismatch: bundle has "
                f"{meta.feature_registry_schema_hash!r}, expected {registry.schema_hash!r}."
            )

        forbidden_present = sorted(
            {
                col
                for col in meta.feature_columns
                if col.strip().lower() in FORBIDDEN_POST_CUTOFF_FEATURE_NAMES
                or col.strip().lower() in FORBIDDEN_OBSERVATION_HELPER_COLUMNS
                or col.strip().startswith("_")
            }
        )
        if forbidden_present:
            issues.append(
                f"Forbidden post-cutoff or helper columns present in bundle: {forbidden_present}"
            )

        booster_names = tuple(str(name) for name in self._booster.feature_name())
        if booster_names != meta.feature_columns:
            issues.append(
                "LightGBM booster feature_name() sequence does not match metadata.feature_columns."
            )
        if self._encoder.feature_columns != meta.feature_columns:
            issues.append("Encoder feature_columns do not match metadata.feature_columns.")
        if self._encoder.categorical_columns != meta.categorical_columns:
            issues.append("Encoder categorical_columns do not match metadata.categorical_columns.")

        registered_names = {spec.name for spec in registry.features}
        unknown = [col for col in meta.feature_columns if col not in registered_names]
        if unknown:
            issues.append(f"Features absent from registry {registry.version}: {unknown}")

        if self._calibrator.method != meta.calibrator_method:
            issues.append(
                f"Calibrator method mismatch: {self._calibrator.method!r} vs "
                f"{meta.calibrator_method!r}."
            )

        return issues

    def predict_raw_scores_from_encoded(
        self,
        x_matrix: npt.NDArray[Any],
        *,
        num_threads: int | None = None,
    ) -> npt.NDArray[np.float64]:
        """Predict uncalibrated log-odds scores from an already-encoded ``(N, F)`` matrix."""
        return self._explainer.predict_raw_score(x_matrix, num_threads=num_threads)

    def predict_proba_from_encoded(
        self,
        x_matrix: npt.NDArray[Any],
        *,
        num_threads: int | None = None,
    ) -> npt.NDArray[np.float64]:
        """Predict calibrated probabilities from an already-encoded ``(N, F)`` matrix."""
        raw_scores = self.predict_raw_scores_from_encoded(x_matrix, num_threads=num_threads)
        return self._calibrator.predict_proba(raw_scores)

    def predict_batch_proba(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        num_threads: int | None = None,
    ) -> npt.NDArray[np.float64]:
        """Encode raw feature mappings and return calibrated probabilities in ``[0, 1]``."""
        x_matrix = self._encoder.transform_rows(rows)
        return self.predict_proba_from_encoded(x_matrix, num_threads=num_threads)

    def predict_single_flight(
        self,
        raw_row: Mapping[str, Any],
        *,
        include_drivers: bool = True,
        top_k: int | None = None,
        num_threads: int | None = None,
    ) -> SingleFlightPrediction:
        """Run single-flight serving inference (encode + TreeSHAP/raw + atomic calibrator)."""
        x_row = self._encoder.transform_row(raw_row)
        if include_drivers:
            explanation = self._explainer.explain_row(
                x_row,
                raw_values=raw_row,
                top_k=top_k,
                num_threads=num_threads,
            )
            cal_prob = float(
                self._calibrator.predict_proba(np.array([explanation.raw_score], dtype=np.float64))[
                    0
                ]
            )
            return SingleFlightPrediction(
                raw_score=explanation.raw_score,
                calibrated_probability=cal_prob,
                base_value=explanation.base_value,
                contributions_sum=explanation.contributions_sum,
                top_drivers=explanation.top_drivers,
                feature_registry_version=self._metadata.feature_registry_version,
                calibrator_method=self._calibrator.method,
            )

        raw_score = float(self.predict_raw_scores_from_encoded(x_row, num_threads=num_threads)[0])
        cal_prob = float(self._calibrator.predict_proba(np.array([raw_score], dtype=np.float64))[0])
        return SingleFlightPrediction(
            raw_score=raw_score,
            calibrated_probability=cal_prob,
            base_value=None,
            contributions_sum=None,
            top_drivers=(),
            feature_registry_version=self._metadata.feature_registry_version,
            calibrator_method=self._calibrator.method,
        )

    def save_to_dir(self, output_dir: Path) -> Path:
        """Persist the entire atomic bundle pickle-free into ``output_dir``."""
        target_dir = output_dir.resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        booster_tmp = target_dir / f"{BOOSTER_ARTIFACT_FILENAME}.tmp"
        booster_final = target_dir / BOOSTER_ARTIFACT_FILENAME
        self._booster.save_model(str(booster_tmp))
        os.replace(booster_tmp, booster_final)

        _write_json_atomic(self._encoder.to_dict(), target_dir / ENCODER_ARTIFACT_FILENAME)
        _write_json_atomic(self._calibrator.to_dict(), target_dir / CALIBRATOR_ARTIFACT_FILENAME)
        _write_json_atomic(self._metadata.to_dict(), target_dir / METADATA_ARTIFACT_FILENAME)
        _write_json_atomic(
            self._feature_list_artifact,
            target_dir / FEATURE_LIST_ARTIFACT_FILENAME,
        )
        _write_json_atomic(
            self._data_manifest_artifact,
            target_dir / DATA_MANIFEST_ARTIFACT_FILENAME,
        )
        return target_dir

    @classmethod
    def load_from_dir(
        cls,
        bundle_dir: Path,
        *,
        registry: FeatureRegistry = FEATURE_REGISTRY_V1,
        num_threads: int = DEFAULT_SERVING_NUM_THREADS,
        top_k: int = DEFAULT_TOP_K_DRIVERS,
    ) -> AtomicChampionBundle:
        """Load and validate an atomic champion bundle from ``bundle_dir``."""
        resolved = bundle_dir.resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Atomic champion bundle directory not found: {resolved}")

        missing_files = [
            fname for fname in REQUIRED_BUNDLE_FILENAMES if not (resolved / fname).is_file()
        ]
        if missing_files:
            raise FileNotFoundError(
                f"Atomic champion bundle at {resolved} is missing required file(s): "
                f"{', '.join(missing_files)}."
            )

        booster = lgb.Booster(model_file=str(resolved / BOOSTER_ARTIFACT_FILENAME))
        encoder_payload = json.loads(
            (resolved / ENCODER_ARTIFACT_FILENAME).read_text(encoding="utf-8")
        )
        calibrator_payload = json.loads(
            (resolved / CALIBRATOR_ARTIFACT_FILENAME).read_text(encoding="utf-8")
        )
        metadata_payload = json.loads(
            (resolved / METADATA_ARTIFACT_FILENAME).read_text(encoding="utf-8")
        )
        feature_list_payload = json.loads(
            (resolved / FEATURE_LIST_ARTIFACT_FILENAME).read_text(encoding="utf-8")
        )
        data_manifest_payload = json.loads(
            (resolved / DATA_MANIFEST_ARTIFACT_FILENAME).read_text(encoding="utf-8")
        )

        encoder = ServingCategoricalEncoder.from_dict(encoder_payload)
        calibrator = ServingScoreCalibrator.from_dict(calibrator_payload)
        metadata = AtomicChampionMetadata.from_dict(metadata_payload)

        return cls(
            booster=booster,
            encoder=encoder,
            calibrator=calibrator,
            metadata=metadata,
            feature_list_artifact=feature_list_payload,
            data_manifest_artifact=data_manifest_payload,
            registry=registry,
            num_threads=num_threads,
            top_k=top_k,
        )


def _coerce_pyfunc_input_to_rows_or_matrix(
    model_input: Any,
) -> tuple[Sequence[Mapping[str, Any]] | None, npt.NDArray[np.float64] | None]:
    """Normalize standard MLflow ``pyfunc`` inputs to raw row mappings or encoded float matrix."""
    if isinstance(model_input, Mapping):
        return [model_input], None

    if isinstance(model_input, np.ndarray):
        return None, np.asarray(model_input, dtype=np.float64)

    # Polars DataFrame support via duck typing (zero hard polars import in serving path).
    to_dicts = getattr(model_input, "to_dicts", None)
    if callable(to_dicts):
        rows = to_dicts()
        if isinstance(rows, list):
            return rows, None

    # pandas DataFrame support via duck typing.
    to_dict = getattr(model_input, "to_dict", None)
    if callable(to_dict) and hasattr(model_input, "columns"):
        try:
            records = to_dict(orient="records")
            if isinstance(records, list):
                return records, None
        except TypeError:
            pass

    if isinstance(model_input, Sequence) and not isinstance(model_input, (str, bytes)):
        if len(model_input) == 0:
            raise ValueError("model_input sequence must not be empty.")
        if all(isinstance(item, Mapping) for item in model_input):
            return model_input, None
        return None, np.asarray(model_input, dtype=np.float64)

    raise TypeError(
        f"Unsupported model_input type {type(model_input).__name__}; expected dict, "
        "list[dict], Polars/pandas DataFrame, or encoded numpy.ndarray."
    )


class AtomicChampionPyFuncWrapper:
    """MLflow 3 ``pyfunc`` wrapper returned by :func:`_load_pyfunc`.

    Exposes both standard MLflow ``predict(model_input, params=None)`` returning
    calibrated probabilities in ``[0.0, 1.0]`` and direct typed access to
    :attr:`bundle` for single-flight TreeSHAP inference in ``M2-02``.
    """

    def __init__(self, bundle: AtomicChampionBundle) -> None:
        self._bundle = bundle

    @property
    def bundle(self) -> AtomicChampionBundle:
        """Underlying validated :class:`AtomicChampionBundle`."""
        return self._bundle

    def predict(
        self,
        model_input: Any,
        params: Mapping[str, Any] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Predict calibrated disruption probabilities for ``model_input``."""
        num_threads: int | None = None
        if params is not None and "num_threads" in params and params["num_threads"] is not None:
            num_threads = int(params["num_threads"])

        rows, matrix = _coerce_pyfunc_input_to_rows_or_matrix(model_input)
        if rows is not None:
            return self._bundle.predict_batch_proba(rows, num_threads=num_threads)
        assert matrix is not None
        return self._bundle.predict_proba_from_encoded(matrix, num_threads=num_threads)


def _load_pyfunc(data_path: str) -> AtomicChampionPyFuncWrapper:
    """MLflow ``loader_module`` entrypoint invoked by ``mlflow.pyfunc.load_model``."""
    bundle = AtomicChampionBundle.load_from_dir(Path(data_path))
    return AtomicChampionPyFuncWrapper(bundle)
