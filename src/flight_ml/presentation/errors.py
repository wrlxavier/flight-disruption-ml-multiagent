"""Deterministic domain-to-HTTP error mapping and FastAPI exception handlers (`M2-03`).

Every :class:`~flight_ml.domain.DomainError` subclass maps to an explicit HTTP
status code and preserves its stable machine-readable ``DomainError.code``.

Documented status mapping:
- ``403 Forbidden``: ``HoldoutFirewallError`` (``HOLDOUT_FIREWALL_VIOLATION``)
- ``404 Not Found``: ``FlightNotFoundError`` (``FLIGHT_NOT_FOUND``),
  ``ScenarioNotFoundError`` (``SCENARIO_NOT_FOUND``)
- ``409 Conflict``: ``AmbiguousFlightKeyError`` (``AMBIGUOUS_FLIGHT_KEY``)
- ``422 Unprocessable Entity``: validation/invariant domain errors
  (``INVALID_CRITICALITY``, ``INVALID_FLIGHT``, ``INVALID_TIMESTAMP``,
  ``CAUSAL_CUTOFF_VIOLATION``, ``POST_CUTOFF_FEATURE_LEAK``,
  ``INVALID_SNAPSHOT``, ``INVALID_TARGET_VALUE``, ``INVALID_COST``,
  ``INVALID_THRESHOLD_POLICY``, ``INVALID_PROBABILITY``,
  ``INVALID_SPLIT_BOUNDARY``, ``SPLIT_LEAKAGE_VIOLATION``,
  ``INVALID_HISTORY_LAG``, ``INVALID_FEATURE_PARAMETER``,
  ``INVALID_DRIFT_POLICY``, ``INVALID_BACKUP_SEARCH``) and FastAPI
  ``RequestValidationError`` (``REQUEST_VALIDATION_ERROR``)
- ``500 Internal Server Error``: ``InvalidPredictionError`` (``INVALID_PREDICTION``)
  and unexpected unhandled server exceptions (``INTERNAL_SERVER_ERROR``)
- ``503 Service Unavailable``: ``ModelNotReadyError`` (``MODEL_NOT_READY``)
- ``400 Bad Request``: base ``DomainError`` fallback (``DOMAIN_ERROR``)
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from common.correlation import CORRELATION_ID_HEADER, get_correlation_id
from common.logging import StructuredLogger
from flight_ml.domain.errors import (
    AmbiguousFlightKeyError,
    CausalCutoffViolationError,
    DomainError,
    FlightNotFoundError,
    HoldoutFirewallError,
    InvalidBackupSearchError,
    InvalidCostError,
    InvalidCriticalityError,
    InvalidDriftPolicyError,
    InvalidFeatureParameterError,
    InvalidFlightError,
    InvalidHistoryLagError,
    InvalidPredictionError,
    InvalidProbabilityError,
    InvalidSnapshotError,
    InvalidSplitBoundaryError,
    InvalidTargetValueError,
    InvalidThresholdPolicyError,
    InvalidTimestampError,
    ModelNotReadyError,
    PostCutoffFeatureError,
    ScenarioNotFoundError,
    SplitLeakageError,
)
from flight_ml.presentation.schemas import ErrorDetail, ErrorResponse

REQUEST_VALIDATION_ERROR_CODE: str = "REQUEST_VALIDATION_ERROR"
INTERNAL_SERVER_ERROR_CODE: str = "INTERNAL_SERVER_ERROR"

_HTTP_STATUS_ERROR_CODES: Mapping[int, str] = MappingProxyType(
    {
        status.HTTP_400_BAD_REQUEST: "BAD_REQUEST",
        status.HTTP_401_UNAUTHORIZED: "UNAUTHORIZED",
        status.HTTP_403_FORBIDDEN: "FORBIDDEN",
        status.HTTP_404_NOT_FOUND: "NOT_FOUND",
        status.HTTP_405_METHOD_NOT_ALLOWED: "METHOD_NOT_ALLOWED",
        status.HTTP_409_CONFLICT: "CONFLICT",
        status.HTTP_422_UNPROCESSABLE_CONTENT: "UNPROCESSABLE_ENTITY",
        status.HTTP_503_SERVICE_UNAVAILABLE: "SERVICE_UNAVAILABLE",
    }
)

DOMAIN_ERROR_STATUS_MAP: Mapping[type[DomainError], int] = MappingProxyType(
    {
        # Resource & policy boundary errors
        HoldoutFirewallError: status.HTTP_403_FORBIDDEN,
        FlightNotFoundError: status.HTTP_404_NOT_FOUND,
        ScenarioNotFoundError: status.HTTP_404_NOT_FOUND,
        AmbiguousFlightKeyError: status.HTTP_409_CONFLICT,
        ModelNotReadyError: status.HTTP_503_SERVICE_UNAVAILABLE,
        # Internal model-output invariant violation
        InvalidPredictionError: status.HTTP_500_INTERNAL_SERVER_ERROR,
        # Input, causality, and domain invariant validation errors
        InvalidTimestampError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        CausalCutoffViolationError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        PostCutoffFeatureError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        InvalidFlightError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        InvalidSnapshotError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        InvalidTargetValueError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        InvalidCriticalityError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        InvalidCostError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        InvalidThresholdPolicyError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        InvalidProbabilityError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        InvalidSplitBoundaryError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        SplitLeakageError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        InvalidHistoryLagError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        InvalidFeatureParameterError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        InvalidDriftPolicyError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        InvalidBackupSearchError: status.HTTP_422_UNPROCESSABLE_CONTENT,
        # Generic base fallback
        DomainError: status.HTTP_400_BAD_REQUEST,
    }
)


def resolve_domain_error_status(exc: DomainError) -> int:
    """Resolve the documented HTTP status code for a :class:`DomainError` instance."""
    for cls in type(exc).__mro__:
        if cls in DOMAIN_ERROR_STATUS_MAP:
            return DOMAIN_ERROR_STATUS_MAP[cls]
    return status.HTTP_400_BAD_REQUEST


def resolve_http_error_code(status_code: int) -> str:
    """Resolve a stable error code for a generic Starlette/FastAPI HTTPException."""
    return _HTTP_STATUS_ERROR_CODES.get(status_code, f"HTTP_{status_code}")


def extract_domain_error_details(exc: DomainError) -> dict[str, Any]:
    """Extract safe structured diagnostic fields from specialized domain exceptions."""
    if isinstance(exc, CausalCutoffViolationError):
        return {
            "source": exc.source,
            "cutoff_utc": exc.cutoff_utc.isoformat(),
            "observed_at_utc": exc.observed_at_utc.isoformat(),
            "excess_seconds": round(exc.excess.total_seconds(), 6),
        }
    if isinstance(exc, PostCutoffFeatureError):
        return {"forbidden_features": list(exc.forbidden_features)}
    return {}


def _resolve_request_correlation_id(request: Request | None) -> str | None:
    cid = get_correlation_id()
    if cid is not None:
        return cid
    if request is not None:
        state_cid = getattr(request.state, "correlation_id", None)
        if isinstance(state_cid, str) and state_cid.strip():
            return state_cid.strip()
    return None


def build_error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    correlation_id: str | None = None,
    details: dict[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """Construct a uniform :class:`ErrorResponse` JSON payload with correlation header."""
    resolved_cid = correlation_id if correlation_id is not None else get_correlation_id()
    envelope = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            correlation_id=resolved_cid,
            details=dict(details) if details else {},
        )
    )
    response_headers: dict[str, str] = dict(headers) if headers else {}
    if resolved_cid is not None:
        response_headers[CORRELATION_ID_HEADER] = resolved_cid
    return JSONResponse(
        status_code=status_code,
        content=envelope.model_dump(mode="json"),
        headers=response_headers,
    )


def _sanitize_validation_errors(raw_errors: Any) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    if not isinstance(raw_errors, (list, tuple)):
        return sanitized
    for item in raw_errors:
        if not isinstance(item, Mapping):
            continue
        loc = [str(part) for part in item.get("loc", ())]
        sanitized.append(
            {
                "loc": loc,
                "message": str(item.get("msg", "Invalid value")),
                "type": str(item.get("type", "value_error")),
            }
        )
    return sanitized


def register_exception_handlers(app: FastAPI, *, logger: StructuredLogger) -> None:
    """Attach deterministic Domain, Validation, and HTTP exception handlers to ``app``."""

    @app.exception_handler(DomainError)
    async def handle_domain_error(request: Request, exc: DomainError) -> JSONResponse:
        status_code = resolve_domain_error_status(exc)
        correlation_id = _resolve_request_correlation_id(request)
        details = extract_domain_error_details(exc)

        log_fn = logger.error if status_code >= 500 else logger.warning
        log_fn(
            "domain_error",
            correlation_id=correlation_id,
            error_code=exc.code,
            error_type=type(exc).__name__,
            status=status_code,
            method=request.method,
            path=request.url.path,
            message=str(exc),
        )
        return build_error_response(
            status_code=status_code,
            code=exc.code,
            message=str(exc),
            correlation_id=correlation_id,
            details=details,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        correlation_id = _resolve_request_correlation_id(request)
        validation_errors = _sanitize_validation_errors(exc.errors())
        logger.warning(
            "request_validation_error",
            correlation_id=correlation_id,
            error_code=REQUEST_VALIDATION_ERROR_CODE,
            status=status.HTTP_422_UNPROCESSABLE_CONTENT,
            method=request.method,
            path=request.url.path,
            error_count=len(validation_errors),
        )
        return build_error_response(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code=REQUEST_VALIDATION_ERROR_CODE,
            message="Request payload or query parameters failed validation.",
            correlation_id=correlation_id,
            details={"errors": validation_errors},
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        correlation_id = _resolve_request_correlation_id(request)
        error_code = resolve_http_error_code(exc.status_code)
        message = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        log_fn = logger.error if exc.status_code >= 500 else logger.warning
        log_fn(
            "http_exception",
            correlation_id=correlation_id,
            error_code=error_code,
            status=exc.status_code,
            method=request.method,
            path=request.url.path,
            message=message,
        )
        return build_error_response(
            status_code=exc.status_code,
            code=error_code,
            message=message,
            correlation_id=correlation_id,
            headers=exc.headers,
        )
