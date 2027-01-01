"""FastAPI route modules for the Layer 1 ML Engine HTTP service."""

from __future__ import annotations

from flight_ml.presentation.routes.health import router as health_router

__all__ = ["health_router"]
