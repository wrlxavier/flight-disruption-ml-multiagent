"""Pydantic v2 HTTP schemas for the ML Engine FastAPI service (`M2-03`, `M2-04`).

Defines strict request/response and error envelope models for the service
baseline (``/health``, ``/ready``, and uniform structured error payloads) and
tactical disruption prediction (``POST /v1/predict/tactical``).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from flight_ml.domain import (
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    DriverDirection,
    FeatureDriver,
    GateDecision,
    InvalidPredictionError,
    PostCutoffFeatureError,
    TacticalPrediction,
    TargetName,
    TripCriticality,
)

DEFAULT_SERVICE_NAME: str = "ml-api"
MAX_TOP_DRIVERS: int = 3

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


class TacticalPredictionRequest(BaseModel):
    """Request payload for ``POST /v1/predict/tactical`` (`M2-04`).

    Accepts raw ``flight_key`` and ``criticality`` string tokens so domain
    parsers (:meth:`FlightKey.parse` and :meth:`TripCriticality.from_str`)
    emit distinct, stable domain error codes (``INVALID_FLIGHT`` and
    ``INVALID_CRITICALITY``) rather than generic schema validation errors.
    """

    model_config = ConfigDict(extra="forbid")

    flight_key: str = Field(
        ...,
        description=(
            "Canonical scheduled flight key formatted as "
            "<AIRLINE>_<FLIGHT_NUMBER>_<ORIGIN>_<DEST>_<YYYYMMDDTHHMMZ>."
        ),
        examples=["AZU_2401_SBSP_SBRJ_20260409T1300Z"],
    )
    criticality: str = Field(
        ...,
        description=(
            "Trip criticality level governing the asymmetric cost threshold t*: "
            "'routine', 'tight_connection', or 'non_postponable_commitment'."
        ),
        examples=["tight_connection"],
    )


class FeatureDriverResponse(BaseModel):
    """Single local TreeSHAP driver explaining the uncalibrated log-odds score.

    Contributions quantify statistical associations learned by the tree
    ensemble on the uncalibrated log-odds margin (not the calibrated
    probability and not proven physical causation).
    """

    model_config = ConfigDict(extra="forbid")

    feature_name: str = Field(
        ...,
        min_length=1,
        description="Registered T-2 h causal feature identifier.",
    )
    feature_value: float | int | bool | str | None = Field(
        default=None,
        description="Observed pre-cutoff feature value at T-2 h (null when unavailable).",
    )
    contribution: float = Field(
        ...,
        description=(
            "Signed TreeSHAP contribution on the uncalibrated log-odds scale "
            "(statistical association, not physical causation)."
        ),
    )
    direction: DriverDirection = Field(
        ...,
        description="Signed risk direction derived from contribution.",
    )
    label: str = Field(
        ...,
        min_length=1,
        description="Human-readable operational label for the feature.",
    )

    @classmethod
    def from_domain(cls, driver: FeatureDriver) -> FeatureDriverResponse:
        """Convert a domain :class:`FeatureDriver` while guarding against post-cutoff keys."""
        if (
            driver.feature_name.lower() in FORBIDDEN_POST_CUTOFF_FEATURE_NAMES
            or driver.feature_name.startswith("_")
        ):
            raise PostCutoffFeatureError((driver.feature_name,))
        return cls(
            feature_name=driver.feature_name,
            feature_value=driver.feature_value,
            contribution=driver.contribution,
            direction=driver.direction,
            label=driver.label,
        )


class TacticalPredictionResponse(BaseModel):
    """Calibrated, explained, and traceable T-2 h disruption prediction (`M2-04`).

    Structurally excludes every post-cutoff outcome field (actual times,
    realized delays, actual duration, cancellation outcome, and target labels).
    """

    model_config = ConfigDict(extra="forbid")

    flight_key: str = Field(
        ...,
        min_length=1,
        description="Canonical scheduled flight key for the predicted flight leg.",
    )
    criticality: TripCriticality = Field(
        ...,
        description="Resolved trip criticality level used to select threshold t*.",
    )
    target: TargetName = Field(
        default=TargetName.Y_SEV60,
        description="Predicted operational disruption target (y_sev60: arr_delay > 60 min).",
    )
    calibrated_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Calibrated P(arr_delay > 60 min | OPERATED, F_{T-2h}) in [0, 1].",
    )
    decision_threshold: float = Field(
        ...,
        gt=0.0,
        lt=1.0,
        description="Asymmetric relative-cost decision threshold t* = C_FP / (C_FP + C_FN).",
    )
    gate_decision: GateDecision = Field(
        ...,
        description=(
            "Deterministic zero-LLM probabilistic gate decision: "
            "'proceed' when calibrated_probability >= decision_threshold, else 'discarded'."
        ),
    )
    metar_missing: bool = Field(
        ...,
        description=(
            "True when origin or destination lacked a METAR observation within "
            "the 2-hour backward as-of window at cutoff_utc."
        ),
    )
    top_drivers: list[FeatureDriverResponse] = Field(
        default_factory=list,
        max_length=MAX_TOP_DRIVERS,
        description=(
            "Top-3 local C++ TreeSHAP feature drivers on the uncalibrated log-odds scale."
        ),
    )
    historical_cancellation_rate: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=("Causal pre-cutoff historical route cancellation rate (null if unavailable)."),
    )
    cutoff_utc: datetime = Field(
        ...,
        description="Authoritative T-2 h causal cutoff timestamp (dep_sched_utc - 2h) in UTC.",
    )
    model_version: str = Field(
        ...,
        min_length=1,
        description="Resolved MLflow 3 @champion model version that produced this prediction.",
    )

    @classmethod
    def from_domain(cls, prediction: TacticalPrediction) -> TacticalPredictionResponse:
        """Build a validated HTTP response payload from a domain :class:`TacticalPrediction`."""
        if len(prediction.top_drivers) > MAX_TOP_DRIVERS:
            raise InvalidPredictionError(
                f"Expected at most {MAX_TOP_DRIVERS} top_drivers; "
                f"got {len(prediction.top_drivers)}."
            )
        return cls(
            flight_key=prediction.flight_key.value,
            criticality=prediction.criticality,
            target=prediction.target,
            calibrated_probability=prediction.calibrated_probability,
            decision_threshold=prediction.threshold,
            gate_decision=prediction.gate_decision,
            metar_missing=prediction.metar_missing,
            top_drivers=[
                FeatureDriverResponse.from_domain(driver) for driver in prediction.top_drivers
            ],
            historical_cancellation_rate=prediction.historical_cancellation_rate,
            cutoff_utc=prediction.cutoff_utc,
            model_version=prediction.model_version,
        )
