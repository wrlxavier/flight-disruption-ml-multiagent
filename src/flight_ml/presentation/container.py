"""Service dependency container and readiness evaluation for the ML API (`M2-03`).

Holds application-port adapters (schedule repository, point-in-time snapshot
adapter, champion predictor/registry, and versioned threshold policy) and
evaluates ``GET /ready`` per-check health without ever being touched by
``GET /health``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from common.logging import StructuredLogger
from common.settings import Settings
from flight_ml.application import (
    ContextSnapshotPort,
    ModelRegistryPort,
    PredictorPort,
    PredictTactical,
    ScheduleRepositoryPort,
)
from flight_ml.domain import (
    CriticalityThresholdPolicy,
    ModelNotReadyError,
    VersionedThresholdPolicy,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import (
    AERODROMES_BR_FILENAME,
    HOLIDAYS_BR_FILENAME,
    METAR_BR_FILENAME,
)
from flight_ml.infrastructure.data.vra_sanitizer import (
    VRA_CLEAN_FILENAME,
    VRA_SCHEDULED_FILENAME,
)
from flight_ml.infrastructure.ml.threshold_policy import (
    DEFAULT_DECISION_THRESHOLDS_REL_PATH,
    load_versioned_threshold_policy,
)
from flight_ml.infrastructure.serving import (
    MlflowChampionAdapter,
    PolarsContextSnapshotAdapter,
    PolarsScheduleRepositoryAdapter,
)
from flight_ml.presentation.schemas import (
    DEFAULT_SERVICE_NAME,
    ReadinessCheckDetail,
    ReadinessChecks,
    ReadinessResponse,
)

REQUIRED_INTERIM_DATA_FILES: tuple[str, ...] = (
    VRA_CLEAN_FILENAME,
    VRA_SCHEDULED_FILENAME,
    METAR_BR_FILENAME,
    AERODROMES_BR_FILENAME,
    HOLIDAYS_BR_FILENAME,
)


@dataclass
class MlServiceContainer:
    """Dependency container backing the Layer 1 ML Engine FastAPI service."""

    schedule_repo: ScheduleRepositoryPort | None = None
    snapshot_port: ContextSnapshotPort | None = None
    predictor: PredictorPort | None = None
    model_registry: ModelRegistryPort | None = None
    threshold_policy: CriticalityThresholdPolicy | VersionedThresholdPolicy | None = None
    data_interim_dir: Path | None = None
    required_data_files: tuple[str, ...] = ()
    data_init_error: str | None = None
    model_init_error: str | None = None
    data_readiness_check: Callable[[], ReadinessCheckDetail] | None = None
    champion_readiness_check: Callable[[], tuple[ReadinessCheckDetail, str | None]] | None = None

    def check_data_availability(self) -> ReadinessCheckDetail:
        """Evaluate serving data availability for ``GET /ready``."""
        if self.data_readiness_check is not None:
            try:
                return self.data_readiness_check()
            except Exception as exc:
                return ReadinessCheckDetail(
                    status="degraded",
                    detail=f"Data availability check failed: {type(exc).__name__}: {exc}",
                )

        if self.data_init_error is not None:
            metadata: dict[str, Any] = {}
            if self.data_interim_dir is not None:
                metadata["data_interim_dir"] = str(self.data_interim_dir)
            return ReadinessCheckDetail(
                status="degraded",
                detail=self.data_init_error,
                metadata=metadata,
            )

        if self.data_interim_dir is not None and self.required_data_files:
            missing_files = [
                fname
                for fname in self.required_data_files
                if not (self.data_interim_dir / fname).is_file()
            ]
            if missing_files:
                return ReadinessCheckDetail(
                    status="degraded",
                    detail=(
                        "Missing required serving interim data file(s): "
                        + ", ".join(missing_files)
                        + "."
                    ),
                    metadata={
                        "data_interim_dir": str(self.data_interim_dir),
                        "missing_files": missing_files,
                    },
                )

        missing_components: list[str] = []
        if self.schedule_repo is None:
            missing_components.append("schedule_repo")
        if self.snapshot_port is None:
            missing_components.append("snapshot_port")
        if missing_components:
            return ReadinessCheckDetail(
                status="degraded",
                detail=(
                    "Serving data adapter(s) not initialized: "
                    + ", ".join(missing_components)
                    + "."
                ),
                metadata={"missing_components": missing_components},
            )

        ok_metadata: dict[str, Any] = {}
        if self.data_interim_dir is not None:
            ok_metadata["data_interim_dir"] = str(self.data_interim_dir)

        flight_count = getattr(self.schedule_repo, "flight_count", None)
        if isinstance(flight_count, int):
            ok_metadata["flight_count"] = flight_count
            if flight_count <= 0:
                return ReadinessCheckDetail(
                    status="degraded",
                    detail="Schedule repository contains zero scheduled flights.",
                    metadata=ok_metadata,
                )

        feature_registry_version = getattr(self.snapshot_port, "feature_registry_version", None)
        if isinstance(feature_registry_version, str) and feature_registry_version.strip():
            ok_metadata["feature_registry_version"] = feature_registry_version.strip()

        return ReadinessCheckDetail(
            status="ok",
            detail="Serving schedule and point-in-time feature snapshot data available.",
            metadata=ok_metadata,
        )

    def check_champion_model(self) -> tuple[ReadinessCheckDetail, str | None]:
        """Evaluate active ``@champion`` model load for ``GET /ready``."""
        if self.champion_readiness_check is not None:
            try:
                return self.champion_readiness_check()
            except Exception as exc:
                return (
                    ReadinessCheckDetail(
                        status="degraded",
                        detail=f"Champion model check failed: {type(exc).__name__}: {exc}",
                    ),
                    None,
                )

        if self.model_registry is None:
            return (
                ReadinessCheckDetail(
                    status="degraded",
                    detail=self.model_init_error or "Model registry adapter is not initialized.",
                ),
                None,
            )

        try:
            champion = self.model_registry.get_active_champion()
        except Exception as exc:
            return (
                ReadinessCheckDetail(
                    status="degraded",
                    detail=f"Failed to query active @champion model: {type(exc).__name__}: {exc}",
                ),
                None,
            )

        if champion is None:
            return (
                ReadinessCheckDetail(
                    status="degraded",
                    detail=self.model_init_error or "No active @champion model is loaded.",
                ),
                None,
            )

        metadata: dict[str, Any] = {
            "model_name": champion.model_name,
            "alias": champion.alias,
            "model_uri": champion.model_uri,
            "version": champion.version,
        }
        if champion.feature_registry_version is not None:
            metadata["feature_registry_version"] = champion.feature_registry_version
        if champion.loaded_at_utc is not None:
            metadata["loaded_at_utc"] = champion.loaded_at_utc.isoformat()

        return (
            ReadinessCheckDetail(
                status="ok",
                detail=f"Active @{champion.alias} model version {champion.version} loaded.",
                metadata=metadata,
            ),
            champion.version,
        )

    def evaluate_readiness(
        self,
        *,
        service_name: str = DEFAULT_SERVICE_NAME,
    ) -> tuple[ReadinessResponse, bool]:
        """Run all readiness checks independently and return ``(payload, is_ready)``."""
        data_check = self.check_data_availability()
        champion_check, model_version = self.check_champion_model()
        is_ready = data_check.status == "ok" and champion_check.status == "ok"
        payload = ReadinessResponse(
            status="ready" if is_ready else "degraded",
            service=service_name,
            model_version=model_version,
            checks=ReadinessChecks(
                data_availability=data_check,
                champion_model=champion_check,
            ),
        )
        return payload, is_ready

    def build_predict_tactical(self) -> PredictTactical:
        """Build :class:`PredictTactical` from active container ports.

        Raises :class:`ModelNotReadyError` (mapped to HTTP 503 ``MODEL_NOT_READY``)
        when no predictor is configured, and ``HTTPException(503)`` (mapped to
        HTTP 503 ``SERVICE_UNAVAILABLE``) when serving schedule/snapshot adapters
        or the versioned criticality threshold policy are not initialized.
        """
        if self.predictor is None:
            raise ModelNotReadyError(
                self.model_init_error
                or "No active @champion model is loaded; tactical inference is unavailable."
            )
        if self.schedule_repo is None or self.snapshot_port is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    self.data_init_error
                    or "Serving schedule and point-in-time snapshot adapters are not initialized."
                ),
            )
        if self.threshold_policy is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Decision threshold policy is not initialized.",
            )
        return PredictTactical(
            schedule_repo=self.schedule_repo,
            snapshot_port=self.snapshot_port,
            predictor=self.predictor,
            threshold_policy=self.threshold_policy,
            model_registry=self.model_registry,
            enforce_holdout_firewall=True,
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        logger: StructuredLogger,
    ) -> MlServiceContainer:
        """Initialize serving adapters from ``settings`` without crashing on degraded state.

        If interim data files or the MLflow 3 ``@champion`` alias are unavailable
        at startup, the error is captured on the container so the process still
        boots (``GET /health`` returns 200) while ``GET /ready`` returns 503 with
        explicit per-check diagnostics.
        """
        interim_dir = settings.data_interim_dir.resolve()
        schedule_repo: PolarsScheduleRepositoryAdapter | None = None
        snapshot_port: PolarsContextSnapshotAdapter | None = None
        data_init_error: str | None = None

        missing_files = [
            fname for fname in REQUIRED_INTERIM_DATA_FILES if not (interim_dir / fname).is_file()
        ]
        if missing_files:
            data_init_error = (
                f"Missing required serving interim data file(s) in {interim_dir}: "
                + ", ".join(missing_files)
                + "."
            )
            logger.warning(
                "serving_data_unavailable",
                data_interim_dir=str(interim_dir),
                missing_files=missing_files,
            )
        else:
            try:
                schedule_repo = PolarsScheduleRepositoryAdapter.from_replay_interim_dir(
                    interim_dir,
                    logger=logger,
                )
                snapshot_port = PolarsContextSnapshotAdapter.from_replay_interim_dir(interim_dir)
                logger.info(
                    "serving_data_initialized",
                    data_interim_dir=str(interim_dir),
                    flight_count=schedule_repo.flight_count,
                    feature_registry_version=snapshot_port.feature_registry_version,
                )
            except Exception as exc:
                data_init_error = (
                    f"Failed to initialize serving data adapters: {type(exc).__name__}: {exc}"
                )
                logger.error(
                    "serving_data_init_failed",
                    exc_info=exc,
                    data_interim_dir=str(interim_dir),
                    error_type=type(exc).__name__,
                )

        threshold_policy: VersionedThresholdPolicy | None = None
        policy_path = settings.config_dir / DEFAULT_DECISION_THRESHOLDS_REL_PATH.name
        if policy_path.is_file():
            try:
                threshold_policy = load_versioned_threshold_policy(policy_path)
            except Exception as exc:
                logger.warning(
                    "threshold_policy_init_failed",
                    policy_path=str(policy_path),
                    error_type=type(exc).__name__,
                    error=str(exc),
                )

        champion_adapter: MlflowChampionAdapter | None = None
        model_init_error: str | None = None
        try:
            champion_adapter = MlflowChampionAdapter.from_tracking_uri(
                settings.mlflow_tracking_uri,
                model_name=settings.mlflow_model_name,
                alias=settings.mlflow_model_alias,
                load_on_init=False,
                logger=logger,
            )
            champion_adapter.reload_champion()
        except Exception as exc:
            model_init_error = (
                f"Failed to load models:/{settings.mlflow_model_name}"
                f"@{settings.mlflow_model_alias}: {type(exc).__name__}: {exc}"
            )

        return cls(
            schedule_repo=schedule_repo,
            snapshot_port=snapshot_port,
            predictor=champion_adapter,
            model_registry=champion_adapter,
            threshold_policy=threshold_policy,
            data_interim_dir=interim_dir,
            required_data_files=REQUIRED_INTERIM_DATA_FILES,
            data_init_error=data_init_error,
            model_init_error=model_init_error,
        )
