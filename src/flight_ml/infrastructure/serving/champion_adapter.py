"""Atomic MLflow 3 ``@champion`` registry & predictor adapter (`M2-02`).

Implements both :class:`~flight_ml.application.ports.ModelRegistryPort` and
:class:`~flight_ml.application.ports.PredictorPort` over a single immutable
``_ActiveChampionState`` reference swapped atomically under a lock:

- Loads ``models:/<model-name>@champion`` via MLflow 3 aliases only (zero
  deprecated stages, zero pickle).
- Validates bundle schema compatibility against :data:`FEATURE_REGISTRY_V1`
  and resolves the target column before making a reloaded version active.
- Exposes the resolved ``version`` number through
  :meth:`MlflowChampionAdapter.get_active_champion` and stamps the exact same
  ``version`` onto every :class:`~flight_ml.application.ports.PredictorResult`.
- On any reload failure (missing alias, SQLite/I/O error, corrupted artifact,
  schema incompatibility, or mid-load alias flip), keeps the previously loaded
  version active, logs a structured JSON ``ERROR`` event with
  ``retained_version``, and re-raises the error to the reload caller.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from common.logging import StructuredLogger
from flight_ml.application.ports import ChampionModelInfo, PredictorResult
from flight_ml.domain import (
    FEATURE_REGISTRY_V1,
    ContextSnapshot,
    FeatureRegistry,
    InvalidSnapshotError,
    ModelNotReadyError,
    TargetName,
)
from flight_ml.infrastructure.ml.treeshap import (
    DEFAULT_SERVING_NUM_THREADS,
    DEFAULT_TOP_K_DRIVERS,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import (
    DEFAULT_REGISTERED_MODEL_NAME,
    Mlflow3SqliteTracker,
)
from flight_ml.infrastructure.mlops.model_registry import (
    CHAMPION_ALIAS,
    LoadedChampionArtifact,
    load_atomic_bundle_by_alias,
)

_CHAMPION_LOGGER = StructuredLogger(
    logging.getLogger("flight_disruption.ml_engine.champion_adapter"),
    service="ml-engine",
)


@dataclass(frozen=True, slots=True)
class _ActiveChampionState:
    """Immutable snapshot of the currently active ``@champion`` artifact and metadata."""

    artifact: LoadedChampionArtifact
    info: ChampionModelInfo
    target: TargetName


class MlflowChampionAdapter:
    """Atomic MLflow 3 ``@champion`` loader and single-flight TreeSHAP predictor.

    Satisfies both :class:`~flight_ml.application.ports.ModelRegistryPort` and
    :class:`~flight_ml.application.ports.PredictorPort` over one atomic state
    slot so concurrent predictions never mix model weights and version numbers.
    """

    def __init__(
        self,
        *,
        tracker: Mlflow3SqliteTracker | None = None,
        model_name: str = DEFAULT_REGISTERED_MODEL_NAME,
        alias: str = CHAMPION_ALIAS,
        registry: FeatureRegistry = FEATURE_REGISTRY_V1,
        num_threads: int = DEFAULT_SERVING_NUM_THREADS,
        top_k: int = DEFAULT_TOP_K_DRIVERS,
        load_on_init: bool = False,
        loader: Callable[[], LoadedChampionArtifact] | None = None,
        logger: StructuredLogger | None = None,
    ) -> None:
        cleaned_name = model_name.strip()
        if not cleaned_name or any(ch.isspace() for ch in cleaned_name):
            raise ValueError(
                f"model_name must be a non-empty token without whitespace; got {model_name!r}."
            )
        cleaned_alias = alias.strip().lstrip("@")
        if not cleaned_alias or any(ch.isspace() for ch in cleaned_alias):
            raise ValueError(f"alias must be a non-empty token without whitespace; got {alias!r}.")
        if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 1:
            raise ValueError(f"num_threads must be >= 1; got {num_threads!r}.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be >= 1; got {top_k!r}.")
        if tracker is None and loader is None:
            raise ValueError("MlflowChampionAdapter requires either 'tracker' or 'loader'.")

        self._tracker = tracker
        self._model_name = cleaned_name
        self._alias = cleaned_alias
        self._expected_uri = f"models:/{cleaned_name}@{cleaned_alias}"
        self._registry = registry
        self._num_threads = num_threads
        self._top_k = top_k
        self._logger = logger or _CHAMPION_LOGGER
        self._reload_lock = threading.RLock()
        self._state: _ActiveChampionState | None = None

        if loader is not None:
            self._loader: Callable[[], LoadedChampionArtifact] = loader
        else:
            assert tracker is not None
            self._loader = lambda: load_atomic_bundle_by_alias(
                tracker,
                self._model_name,
                alias=self._alias,
            )

        if load_on_init:
            self.reload_champion()

    @classmethod
    def from_tracking_uri(
        cls,
        tracking_uri: str,
        *,
        model_name: str = DEFAULT_REGISTERED_MODEL_NAME,
        alias: str = CHAMPION_ALIAS,
        base_dir: Path | None = None,
        artifact_root: Path | None = None,
        registry: FeatureRegistry = FEATURE_REGISTRY_V1,
        num_threads: int = DEFAULT_SERVING_NUM_THREADS,
        top_k: int = DEFAULT_TOP_K_DRIVERS,
        load_on_init: bool = False,
        logger: StructuredLogger | None = None,
    ) -> MlflowChampionAdapter:
        """Construct an adapter wired to a local MLflow 3 SQLite tracking store."""
        tracker = Mlflow3SqliteTracker(
            tracking_uri,
            base_dir=base_dir,
            artifact_root=artifact_root,
        )
        return cls(
            tracker=tracker,
            model_name=model_name,
            alias=alias,
            registry=registry,
            num_threads=num_threads,
            top_k=top_k,
            load_on_init=load_on_init,
            logger=logger,
        )

    @property
    def model_name(self) -> str:
        """Configured MLflow registered model name."""
        return self._model_name

    @property
    def alias(self) -> str:
        """Configured MLflow 3 alias (defaults to ``champion``)."""
        return self._alias

    @property
    def model_uri(self) -> str:
        """Configured MLflow 3 alias URI (``models:/<name>@<alias>``)."""
        return self._expected_uri

    @property
    def num_threads(self) -> int:
        """CPU thread count used for single-flight LightGBM TreeSHAP inference."""
        return self._num_threads

    @property
    def top_k(self) -> int:
        """Number of top local TreeSHAP drivers returned per prediction."""
        return self._top_k

    def get_active_champion(self) -> ChampionModelInfo | None:
        """Return active ``@champion`` metadata, or ``None`` if no model is loaded."""
        state = self._state
        return state.info if state is not None else None

    def reload_champion(self) -> ChampionModelInfo:
        """Atomically load ``models:/<name>@<alias>`` and swap the active champion.

        If loading or schema validation fails for any reason, preserves the
        previously loaded version untouched, emits a structured ``ERROR`` log
        recording the failure and retained version, and re-raises the exception.
        """
        with self._reload_lock:
            previous_state = self._state
            previous_version = previous_state.info.version if previous_state is not None else None
            try:
                artifact = self._loader()
                schema_issues = artifact.bundle.validate_schema_compatibility(
                    registry=self._registry
                )
                if schema_issues:
                    raise ValueError(
                        "Loaded champion bundle failed schema compatibility checks: "
                        + "; ".join(schema_issues)
                    )
                target = TargetName(artifact.bundle.metadata.target_column)
                info = ChampionModelInfo(
                    model_name=artifact.version_info.model_name,
                    version=artifact.version_info.version,
                    alias=self._alias,
                    model_uri=artifact.loaded_uri,
                    feature_registry_version=artifact.bundle.metadata.feature_registry_version,
                    loaded_at_utc=datetime.now(UTC),
                )
                new_state = _ActiveChampionState(
                    artifact=artifact,
                    info=info,
                    target=target,
                )
                # Atomic reference swap: concurrent readers see either old or new state whole.
                self._state = new_state
            except Exception as exc:
                self._logger.error(
                    "champion_model_reload_failed",
                    exc_info=exc,
                    model_name=self._model_name,
                    alias=self._alias,
                    model_uri=self._expected_uri,
                    retained_version=previous_version,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                raise

            self._logger.info(
                "champion_model_reloaded",
                model_name=info.model_name,
                alias=info.alias,
                model_uri=info.model_uri,
                version=info.version,
                previous_version=previous_version,
                feature_registry_version=info.feature_registry_version,
                calibrator_method=artifact.bundle.metadata.calibrator_method,
                target=target.value,
            )
            return info

    def try_reload_champion(self) -> ChampionModelInfo | None:
        """Attempt reload without raising, returning ``None`` on failure (for startup probes)."""
        try:
            return self.reload_champion()
        except Exception:
            return None

    def predict(self, snapshot: ContextSnapshot) -> PredictorResult:
        """Score a validated T-2 h :class:`ContextSnapshot` with the active ``@champion``."""
        if not isinstance(snapshot, ContextSnapshot):
            raise InvalidSnapshotError(
                f"snapshot must be a ContextSnapshot; got {type(snapshot).__name__}."
            )

        state = self._state
        if state is None:
            raise ModelNotReadyError(
                f"No active '@{self._alias}' model is loaded for {self._model_name!r}; "
                "tactical inference is unavailable."
            )

        if (
            snapshot.feature_registry_version is not None
            and state.info.feature_registry_version is not None
            and snapshot.feature_registry_version != state.info.feature_registry_version
        ):
            raise InvalidSnapshotError(
                f"Feature registry version mismatch: snapshot has "
                f"{snapshot.feature_registry_version!r}, active champion v{state.info.version} "
                f"requires {state.info.feature_registry_version!r}."
            )

        prediction = state.artifact.bundle.predict_single_flight(
            snapshot.features,
            include_drivers=True,
            top_k=self._top_k,
            num_threads=self._num_threads,
        )
        return PredictorResult(
            calibrated_probability=prediction.calibrated_probability,
            model_version=state.info.version,
            top_drivers=prediction.top_drivers,
            raw_score=prediction.raw_score,
            target=state.target,
        )
