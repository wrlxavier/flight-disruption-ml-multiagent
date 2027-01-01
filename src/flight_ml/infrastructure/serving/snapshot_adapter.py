"""Polars point-in-time context snapshot adapter implementing :class:`ContextSnapshotPort`.

Delegates 100% of feature calculation to the unified ``M1-07`` point-in-time
function (:func:`~flight_ml.infrastructure.features.point_in_time.build_context_snapshot`),
ensuring exact train/serve feature parity and domain causal cutoff enforcement.

For authorized 2026 operational replay serving, constructs its immutable
:class:`PointInTimeFeatureIndex` exclusively via the firewall-audited
:func:`~flight_ml.infrastructure.data.holdout_entrypoints.build_replay_point_in_time_feature_index`
telemetry reader (never calling ``load_holdout_for_final_evaluation()``, never
exposing raw outcome columns, and never truncating the index at ``2025-12-31``).
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import polars as pl

from flight_ml.domain import (
    CANCELLATION_RESOLUTION_BUFFER,
    FEATURE_REGISTRY_V1,
    LIVE_FEED_LAG,
    METAR_ASOF_TOLERANCE,
    ContextSnapshot,
    FeatureRegistry,
    FeatureStep,
    ScheduledFlight,
    validate_history_lag,
    validate_metar_tolerance,
)
from flight_ml.infrastructure.data.holdout_entrypoints import (
    build_replay_point_in_time_feature_index,
    build_replay_point_in_time_feature_index_from_interim,
)
from flight_ml.infrastructure.features.point_in_time import (
    PointInTimeFeatureIndex,
    build_context_snapshot,
)


class PolarsContextSnapshotAdapter:
    """Concrete :class:`~flight_ml.application.ports.ContextSnapshotPort` over Polars indexes."""

    def __init__(
        self,
        index: PointInTimeFeatureIndex,
        *,
        step: FeatureStep = FeatureStep.STEP_3_WEATHER_METAR,
        history_lag: timedelta = LIVE_FEED_LAG,
        min_cancel_buffer: timedelta = CANCELLATION_RESOLUTION_BUFFER,
        metar_tolerance: timedelta = METAR_ASOF_TOLERANCE,
    ) -> None:
        if not isinstance(index, PointInTimeFeatureIndex):
            raise TypeError(f"index must be a PointInTimeFeatureIndex; got {type(index).__name__}.")
        if not isinstance(step, FeatureStep):
            raise TypeError(f"step must be a FeatureStep; got {type(step).__name__}.")

        self._index = index
        self._step = step
        self._history_lag = validate_history_lag(history_lag, field_name="history_lag")
        self._min_cancel_buffer = validate_history_lag(
            min_cancel_buffer,
            field_name="min_cancel_buffer",
        )
        self._metar_tolerance = validate_metar_tolerance(
            metar_tolerance,
            field_name="metar_tolerance",
        )

    @classmethod
    def from_replay_interim_dir(
        cls,
        interim_dir: Path,
        *,
        registry: FeatureRegistry = FEATURE_REGISTRY_V1,
        step: FeatureStep = FeatureStep.STEP_3_WEATHER_METAR,
        history_lag: timedelta = LIVE_FEED_LAG,
        min_cancel_buffer: timedelta = CANCELLATION_RESOLUTION_BUFFER,
        metar_tolerance: timedelta = METAR_ASOF_TOLERANCE,
    ) -> PolarsContextSnapshotAdapter:
        """Build a 2026 replay snapshot adapter via the firewall-audited telemetry reader."""
        index = build_replay_point_in_time_feature_index_from_interim(
            interim_dir,
            registry=registry,
        )
        return cls(
            index,
            step=step,
            history_lag=history_lag,
            min_cancel_buffer=min_cancel_buffer,
            metar_tolerance=metar_tolerance,
        )

    @classmethod
    def from_replay_sources(
        cls,
        *,
        clean_source: pl.DataFrame | Path,
        scheduled_source: pl.DataFrame | Path,
        metar_source: pl.DataFrame | Path,
        aerodromes_source: pl.DataFrame | Path,
        holidays_source: pl.DataFrame | Path,
        registry: FeatureRegistry = FEATURE_REGISTRY_V1,
        step: FeatureStep = FeatureStep.STEP_3_WEATHER_METAR,
        history_lag: timedelta = LIVE_FEED_LAG,
        min_cancel_buffer: timedelta = CANCELLATION_RESOLUTION_BUFFER,
        metar_tolerance: timedelta = METAR_ASOF_TOLERANCE,
    ) -> PolarsContextSnapshotAdapter:
        """Build a 2026 replay snapshot adapter from explicit Parquet paths or DataFrames."""
        index = build_replay_point_in_time_feature_index(
            clean_source=clean_source,
            scheduled_source=scheduled_source,
            metar_source=metar_source,
            aerodromes_source=aerodromes_source,
            holidays_source=holidays_source,
            registry=registry,
        )
        return cls(
            index,
            step=step,
            history_lag=history_lag,
            min_cancel_buffer=min_cancel_buffer,
            metar_tolerance=metar_tolerance,
        )

    @property
    def registry(self) -> FeatureRegistry:
        """Feature registry governing this snapshot adapter."""
        return self._index.registry

    @property
    def feature_registry_version(self) -> str:
        """Version string of the underlying :class:`FeatureRegistry`."""
        return self._index.registry.version

    @property
    def step(self) -> FeatureStep:
        """Ablation feature step computed for every snapshot."""
        return self._step

    @property
    def history_lag(self) -> timedelta:
        """Operational delay-history availability lag."""
        return self._history_lag

    @property
    def min_cancel_buffer(self) -> timedelta:
        """Minimum causal resolution buffer applied to scheduled cancellation history."""
        return self._min_cancel_buffer

    @property
    def metar_tolerance(self) -> timedelta:
        """Backward as-of join tolerance applied to METAR observations."""
        return self._metar_tolerance

    def get_snapshot(self, flight: ScheduledFlight) -> ContextSnapshot:
        """Build a causal T-2 h :class:`ContextSnapshot` via the unified M1-07 engine."""
        return build_context_snapshot(
            flight,
            index=self._index,
            step=self._step,
            history_lag=self._history_lag,
            min_cancel_buffer=self._min_cancel_buffer,
            metar_tolerance=self._metar_tolerance,
        )
