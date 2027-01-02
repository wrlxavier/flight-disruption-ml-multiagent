"""Liveness (``GET /health``) and readiness (``GET /ready``) routes (`M2-03`)."""

from __future__ import annotations

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from common.logging import StructuredLogger
from flight_ml.presentation.container import MlServiceContainer
from flight_ml.presentation.schemas import (
    DEFAULT_SERVICE_NAME,
    HealthResponse,
    ReadinessResponse,
)

router = APIRouter(tags=["observability"])


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Liveness probe",
    description=(
        "Returns HTTP 200 immediately without touching data adapters, "
        "MLflow tracking, or model state."
    ),
)
async def get_health(request: Request) -> HealthResponse:
    """Pure liveness check: never touches external or in-process dependencies."""
    service_name = str(getattr(request.app.state, "service_name", DEFAULT_SERVICE_NAME))
    return HealthResponse(status="ok", service=service_name)


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={
        status.HTTP_200_OK: {
            "model": ReadinessResponse,
            "description": "Data and active @champion model are ready for inference.",
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ReadinessResponse,
            "description": "Service is degraded; per-check failure details are returned.",
        },
    },
    summary="Readiness probe",
    description=(
        "Checks serving data availability and MLflow 3 @champion model load, "
        "returning the resolved model version and per-check diagnostics."
    ),
)
async def get_ready(request: Request) -> ReadinessResponse | JSONResponse:
    """Readiness check: returns 200 when ready, or 503 with per-check detail when degraded."""
    service_name = str(getattr(request.app.state, "service_name", DEFAULT_SERVICE_NAME))
    container: MlServiceContainer = request.app.state.container
    readiness, is_ready = container.evaluate_readiness(service_name=service_name)

    if not is_ready:
        logger: StructuredLogger | None = getattr(request.app.state, "logger", None)
        if logger is not None:
            logger.warning(
                "readiness_degraded",
                data_status=readiness.checks.data_availability.status,
                champion_status=readiness.checks.champion_model.status,
                model_version=readiness.model_version,
            )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=readiness.model_dump(mode="json"),
        )

    return readiness
