"""Pydantic v2 HTTP schemas for the ML Engine FastAPI service (`M2-03`).

Defines strict request/response and error envelope models for the service
baseline (``/health``, ``/ready``, and uniform structured error payloads).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_SERVICE_NAME: str = "ml-api"

CheckStatus = Literal["ok", "degraded"]
ReadinessStatus = Literal["ready", "degraded"]


class HealthResponse(BaseModel):
    """Liveness response returned by ``GET /health`` without touching dependencies."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = Field(
        default="ok",
        description="Static liveness indicator confirming the HTTP process is running.",
    )
    service: str = Field(
        default=DEFAULT_SERVICE_NAME,
        description="Logical service name emitting this health response.",
    )


class ReadinessCheckDetail(BaseModel):
    """Outcome and diagnostic detail for one readiness dependency check."""

    model_config = ConfigDict(extra="forbid")

    status: CheckStatus = Field(
        ...,
        description="Per-dependency status: 'ok' when healthy, 'degraded' when unavailable.",
    )
    detail: str = Field(
        ...,
        description="Human-readable status explanation for operators and monitoring.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Non-sensitive structured metadata for this readiness check.",
    )


class ReadinessChecks(BaseModel):
    """Per-check readiness breakdown evaluated by ``GET /ready``."""

    model_config = ConfigDict(extra="forbid")

    data_availability: ReadinessCheckDetail = Field(
        ...,
        description="Serving schedule and point-in-time feature data availability check.",
    )
    champion_model: ReadinessCheckDetail = Field(
        ...,
        description="Active MLflow 3 @champion model load check.",
    )


class ReadinessResponse(BaseModel):
    """Readiness response returned by ``GET /ready`` (200 when ready, 503 when degraded)."""

    model_config = ConfigDict(extra="forbid")

    status: ReadinessStatus = Field(
        ...,
        description="Overall service readiness: 'ready' or 'degraded'.",
    )
    service: str = Field(
        default=DEFAULT_SERVICE_NAME,
        description="Logical service name emitting this readiness response.",
    )
    model_version: str | None = Field(
        default=None,
        description="Resolved MLflow 3 @champion model version when loaded, else null.",
    )
    checks: ReadinessChecks = Field(
        ...,
        description="Individual dependency check outcomes.",
    )


class ErrorDetail(BaseModel):
    """Stable machine-readable error payload returned on 4xx/5xx responses."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(
        ...,
        description="Stable machine-readable error code (e.g. FLIGHT_NOT_FOUND).",
    )
    message: str = Field(
        ...,
        description="Human-readable error description safe for API consumers.",
    )
    correlation_id: str | None = Field(
        default=None,
        description="Active X-Correlation-ID associated with this request.",
    )
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional structured diagnostic metadata (never secrets or stack traces).",
    )


class ErrorResponse(BaseModel):
    """Uniform top-level JSON error envelope across all ML Engine HTTP endpoints."""

    model_config = ConfigDict(extra="forbid")

    error: ErrorDetail = Field(..., description="Structured error object.")
