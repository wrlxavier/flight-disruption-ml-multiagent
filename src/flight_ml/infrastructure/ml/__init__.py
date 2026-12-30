"""Serving-path ML inference and native LightGBM TreeSHAP utilities (`M1-11`).

Kept decoupled from offline evaluation, training, and rolling-origin modules so
production and 2026 replay serving adapters (`M1-12` / `M2-02`) can import
inference and explainability code without pulling in holdout-firewall
forbidden-caller namespaces.
"""

from __future__ import annotations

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
    "DEFAULT_ADDITIVITY_TOLERANCE",
    "DEFAULT_SERVING_NUM_THREADS",
    "DEFAULT_TOP_K_DRIVERS",
    "TREESHAP_CONTRIBUTION_SCALE",
    "TREESHAP_INTERPRETATION_DISCLAIMER",
    "TreeShapAdditivityReport",
    "TreeShapExplainer",
    "TreeShapExplanation",
    "extract_top_drivers",
    "verify_treeshap_additivity",
]
