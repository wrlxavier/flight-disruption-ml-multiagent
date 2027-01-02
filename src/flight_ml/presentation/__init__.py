"""ML Engine presentation layer.

Responsibility:
    CPU-only FastAPI application, HTTP routes (``/health``, ``/ready``,
    ``/v1/predict/tactical``, ``/v1/replay/scenarios``, backup flights), request and
    response schemas, OpenAPI export, and HTTP error mapping.

Allowed dependencies:
    Python standard library, ``flight_ml.domain``, ``flight_ml.application``,
    ``flight_ml.infrastructure``, ``common``, and approved web/serialization libraries.
"""

from __future__ import annotations

from flight_ml.presentation.app import create_app, create_app_from_env
from flight_ml.presentation.container import REQUIRED_INTERIM_DATA_FILES, MlServiceContainer
from flight_ml.presentation.errors import (
    DOMAIN_ERROR_STATUS_MAP,
    INTERNAL_SERVER_ERROR_CODE,
    REQUEST_VALIDATION_ERROR_CODE,
    resolve_domain_error_status,
)
from flight_ml.presentation.middleware import CorrelationAndAccessLogMiddleware
from flight_ml.presentation.schemas import (
    DEFAULT_SERVICE_NAME,
    MAX_TOP_DRIVERS,
    ErrorDetail,
    ErrorResponse,
    FeatureDriverResponse,
    HealthResponse,
    ReadinessCheckDetail,
    ReadinessChecks,
    ReadinessResponse,
    TacticalPredictionRequest,
    TacticalPredictionResponse,
)

__all__ = [
    "DEFAULT_SERVICE_NAME",
    "DOMAIN_ERROR_STATUS_MAP",
    "INTERNAL_SERVER_ERROR_CODE",
    "MAX_TOP_DRIVERS",
    "REQUEST_VALIDATION_ERROR_CODE",
    "REQUIRED_INTERIM_DATA_FILES",
    "CorrelationAndAccessLogMiddleware",
    "ErrorDetail",
    "ErrorResponse",
    "FeatureDriverResponse",
    "HealthResponse",
    "MlServiceContainer",
    "ReadinessCheckDetail",
    "ReadinessChecks",
    "ReadinessResponse",
    "TacticalPredictionRequest",
    "TacticalPredictionResponse",
    "create_app",
    "create_app_from_env",
    "resolve_domain_error_status",
]
