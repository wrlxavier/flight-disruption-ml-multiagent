"""Tactical disruption prediction route (``POST /v1/predict/tactical``, `M2-04`)."""

from __future__ import annotations

from fastapi import APIRouter, Request, status

from common.logging import StructuredLogger
from flight_ml.application import PredictTacticalRequest
from flight_ml.presentation.container import MlServiceContainer
from flight_ml.presentation.schemas import (
    ErrorResponse,
    TacticalPredictionRequest,
    TacticalPredictionResponse,
)

router = APIRouter(prefix="/v1", tags=["prediction"])


@router.post(
    "/predict/tactical",
    response_model=TacticalPredictionResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_200_OK: {
            "model": TacticalPredictionResponse,
            "description": "Calibrated, explained, and traceable T-2 h prediction.",
        },
        status.HTTP_403_FORBIDDEN: {
            "model": ErrorResponse,
            "description": "Requested flight is outside the authorized 2026 holdout window.",
        },
        status.HTTP_404_NOT_FOUND: {
            "model": ErrorResponse,
            "description": "Unknown flight key (FLIGHT_NOT_FOUND).",
        },
        status.HTTP_409_CONFLICT: {
            "model": ErrorResponse,
            "description": "Flight key matches multiple scheduled records (AMBIGUOUS_FLIGHT_KEY).",
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "model": ErrorResponse,
            "description": (
                "Invalid criticality (INVALID_CRITICALITY), malformed flight key "
                "(INVALID_FLIGHT), or request schema error (REQUEST_VALIDATION_ERROR)."
            ),
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ErrorResponse,
            "description": (
                "Champion model not loaded (MODEL_NOT_READY) or serving data/policy "
                "unavailable (SERVICE_UNAVAILABLE)."
            ),
        },
    },
    summary="Predict tactical flight disruption risk at T-2 h",
    description=(
        "Computes the calibrated probability of arrival delay > 60 minutes "
        "(conditioned on the flight being operated) strictly at cutoff_utc = dep_sched_utc - 2h, "
        "applies the criticality-specific asymmetric cost threshold t*, and returns top-3 "
        "C++ TreeSHAP drivers, causal historical cancellation rate, and @champion model version."
    ),
)
def post_predict_tactical(
    payload: TacticalPredictionRequest,
    request: Request,
) -> TacticalPredictionResponse:
    """Execute tactical T-2 h prediction on a worker thread without blocking the event loop."""
    container: MlServiceContainer = request.app.state.container
    use_case = container.build_predict_tactical()
    prediction = use_case.execute(
        PredictTacticalRequest(
            flight_key=payload.flight_key,
            criticality=payload.criticality,
        )
    )
    response = TacticalPredictionResponse.from_domain(prediction)

    logger: StructuredLogger | None = getattr(request.app.state, "logger", None)
    if logger is not None:
        logger.info(
            "tactical_prediction_completed",
            flight_key=response.flight_key,
            criticality=response.criticality.value,
            gate_decision=response.gate_decision.value,
            calibrated_probability=round(response.calibrated_probability, 6),
            decision_threshold=round(response.decision_threshold, 6),
            metar_missing=response.metar_missing,
            model_version=response.model_version,
        )

    return response
