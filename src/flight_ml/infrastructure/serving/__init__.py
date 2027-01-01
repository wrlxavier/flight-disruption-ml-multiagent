"""Concrete serving infrastructure adapters implementing Layer 1 application ports (`M2-02`).

Adapters exposed:
- :class:`PolarsContextSnapshotAdapter` — implements
  :class:`~flight_ml.application.ports.ContextSnapshotPort` over the unified
  ``M1-07`` point-in-time feature engine.
- :class:`PolarsScheduleRepositoryAdapter` — implements
  :class:`~flight_ml.application.ports.ScheduleRepositoryPort` over the full
  scheduled population (including flights later cancelled), strictly outcome-free.
- :class:`MlflowChampionAdapter` — implements both
  :class:`~flight_ml.application.ports.ModelRegistryPort` and
  :class:`~flight_ml.application.ports.PredictorPort` with atomic MLflow 3
  ``@champion`` alias loading, reload failure resilience, and 1-thread native
  LightGBM TreeSHAP explanations.

Allowed dependencies:
    Standard library, ``flight_ml.domain``, ``flight_ml.application``,
    ``common``, Polars, LightGBM/NumPy, and ``flight_ml.infrastructure`` data/
    feature/ML/MLOps modules. Must never import ``flight_ml.presentation`` or
    offline training/calibration/evaluation modules.
"""

from __future__ import annotations

from flight_ml.infrastructure.serving.champion_adapter import MlflowChampionAdapter
from flight_ml.infrastructure.serving.schedule_adapter import PolarsScheduleRepositoryAdapter
from flight_ml.infrastructure.serving.snapshot_adapter import PolarsContextSnapshotAdapter

__all__ = [
    "MlflowChampionAdapter",
    "PolarsContextSnapshotAdapter",
    "PolarsScheduleRepositoryAdapter",
]
