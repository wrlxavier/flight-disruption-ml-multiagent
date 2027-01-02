"""FastAPI route modules for the Layer 1 ML Engine HTTP service."""

from __future__ import annotations

from flight_ml.presentation.routes.health import router as health_router
from flight_ml.presentation.routes.predict import router as predict_router

__all__ = ["health_router", "predict_router"]
