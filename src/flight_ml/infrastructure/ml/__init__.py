"""Serving-path ML inference and native LightGBM TreeSHAP utilities (`M1-11`).

Kept decoupled from offline evaluation, training, and rolling-origin modules so
production and 2026 replay serving adapters (`M1-12` / `M2-02`) can import
inference and explainability code without pulling in holdout-firewall
forbidden-caller namespaces.
"""

from __future__ import annotations

from flight_ml.infrastructure.ml.champion_bundle import (
    ATOMIC_BUNDLE_SCHEMA_VERSION,
    BOOSTER_ARTIFACT_FILENAME,
    CALIBRATOR_ARTIFACT_FILENAME,
    DATA_MANIFEST_ARTIFACT_FILENAME,
    ENCODER_ARTIFACT_FILENAME,
    FEATURE_LIST_ARTIFACT_FILENAME,
    METADATA_ARTIFACT_FILENAME,
    REQUIRED_BUNDLE_FILENAMES,
    AtomicChampionBundle,
    AtomicChampionMetadata,
    AtomicChampionPyFuncWrapper,
    ServingCategoricalEncoder,
    ServingScoreCalibrator,
    SingleFlightPrediction,
)
from flight_ml.infrastructure.ml.drift_policy import (
    DEFAULT_DRIFT_THRESHOLDS_REL_PATH,
    load_drift_monitoring_policy,
    save_drift_monitoring_policy,
)
from flight_ml.infrastructure.ml.threshold_policy import (
    DEFAULT_DECISION_THRESHOLDS_REL_PATH,
    load_versioned_threshold_policy,
    save_versioned_threshold_policy,
)
from flight_ml.infrastructure.ml.treeshap import (
    DEFAULT_ADDITIVITY_TOLERANCE,
    DEFAULT_SERVING_NUM_THREADS,
    DEFAULT_TOP_K_DRIVERS,
    TREESHAP_CONTRIBUTION_SCALE,
    TREESHAP_INTERPRETATION_DISCLAIMER,
    TreeShapAdditivityReport,
    TreeShapExplainer,
    TreeShapExplanation,
    extract_top_drivers,
    verify_treeshap_additivity,
)

__all__ = [
    "ATOMIC_BUNDLE_SCHEMA_VERSION",
    "BOOSTER_ARTIFACT_FILENAME",
    "CALIBRATOR_ARTIFACT_FILENAME",
    "DATA_MANIFEST_ARTIFACT_FILENAME",
    "DEFAULT_ADDITIVITY_TOLERANCE",
    "DEFAULT_DECISION_THRESHOLDS_REL_PATH",
    "DEFAULT_DRIFT_THRESHOLDS_REL_PATH",
    "DEFAULT_SERVING_NUM_THREADS",
    "DEFAULT_TOP_K_DRIVERS",
    "ENCODER_ARTIFACT_FILENAME",
    "FEATURE_LIST_ARTIFACT_FILENAME",
    "METADATA_ARTIFACT_FILENAME",
    "REQUIRED_BUNDLE_FILENAMES",
    "TREESHAP_CONTRIBUTION_SCALE",
    "TREESHAP_INTERPRETATION_DISCLAIMER",
    "AtomicChampionBundle",
    "AtomicChampionMetadata",
    "AtomicChampionPyFuncWrapper",
    "ServingCategoricalEncoder",
    "ServingScoreCalibrator",
    "SingleFlightPrediction",
    "TreeShapAdditivityReport",
    "TreeShapExplainer",
    "TreeShapExplanation",
    "extract_top_drivers",
    "load_drift_monitoring_policy",
    "load_versioned_threshold_policy",
    "save_drift_monitoring_policy",
    "save_versioned_threshold_policy",
    "verify_treeshap_additivity",
]
