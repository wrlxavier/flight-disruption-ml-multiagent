"""FastAPI application factory for the Layer 1 ML Engine service (`M2-03`).

Wires:
- Structured JSON logging (:mod:`common.logging`) and pure-ASGI
  ``X-Correlation-ID`` propagation + JSON access logs
  (:class:`~flight_ml.presentation.middleware.CorrelationAndAccessLogMiddleware`).
- Deterministic domain, validation, and HTTP error handlers
  (:func:`~flight_ml.presentation.errors.register_exception_handlers`).
- Liveness (``GET /health``) and readiness (``GET /ready``) routes backed by
  :class:`~flight_ml.presentation.container.MlServiceContainer`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from common.correlation import CORRELATION_ID_HEADER
from common.logging import StructuredLogger, configure_logging
from common.settings import LogLevel, Settings, load_settings
from flight_ml.presentation.container import MlServiceContainer
from flight_ml.presentation.errors import register_exception_handlers
from flight_ml.presentation.middleware import CorrelationAndAccessLogMiddleware
from flight_ml.presentation.routes.health import router as health_router
from flight_ml.presentation.routes.predict import router as predict_router
from flight_ml.presentation.schemas import DEFAULT_SERVICE_NAME

APP_TITLE: str = "Flight Disruption ML Engine API"
APP_VERSION: str = "0.1.0"
APP_DESCRIPTION: str = (
    "Layer 1 CPU-only tactical disruption risk (T-2 h), blind 2026 replay, "
    "and scheduled backup-flight service."
)


def create_app(
    *,
    settings: Settings | None = None,
    container: MlServiceContainer | None = None,
    logger: StructuredLogger | None = None,
    auto_initialize: bool = False,
    service_name: str = DEFAULT_SERVICE_NAME,
    version: str = APP_VERSION,
) -> FastAPI:
    """Create and configure the Layer 1 FastAPI application.

    Parameters
    ----------
    settings:
        Optional validated application settings. Used for CORS origin, log level,
        and adapter initialization when ``auto_initialize=True``.
    container:
        Optional pre-built :class:`MlServiceContainer` (recommended for tests and
        explicit dependency injection). When supplied, startup never touches the
        filesystem or MLflow automatically.
    logger:
        Optional pre-configured :class:`StructuredLogger`. Defaults to a JSON
        stdout logger for ``service_name``.
    auto_initialize:
        When ``True`` and ``container`` is ``None``, loads ``settings`` (if not
        provided) and wires concrete serving adapters during ASGI lifespan
        startup via :meth:`MlServiceContainer.from_settings`.
    service_name:
        Logical service identifier included in health/readiness payloads and
        structured JSON logs (defaults to ``"ml-api"``).
    version:
        Semantic API version published in OpenAPI metadata.
    """
    log_level = settings.log_level if settings is not None else LogLevel.INFO
    app_logger = logger or configure_logging(service=service_name, level=log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if application.state.container is None:
            if auto_initialize:
                resolved_settings = settings or load_settings()
                application.state.settings = resolved_settings
                application.state.container = MlServiceContainer.from_settings(
                    resolved_settings,
                    logger=app_logger,
                )
            else:
                application.state.container = MlServiceContainer()

        app_logger.info("service_started", version=version)
        try:
            yield
        finally:
            app_logger.info("service_stopped", version=version)

    app = FastAPI(
        title=APP_TITLE,
        version=version,
        description=APP_DESCRIPTION,
        lifespan=lifespan,
    )

    app.state.service_name = service_name
    app.state.logger = app_logger
    app.state.settings = settings
    app.state.container = (
        container if container is not None else (None if auto_initialize else MlServiceContainer())
    )

    if settings is not None:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[settings.web_ui_origin],
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
            expose_headers=[CORRELATION_ID_HEADER],
        )

    # Added last so it executes outermost, wrapping CORS, routes, and exception handlers.
    app.add_middleware(CorrelationAndAccessLogMiddleware, logger=app_logger)

    register_exception_handlers(app, logger=app_logger)
    app.include_router(health_router)
    app.include_router(predict_router)
    return app


def create_app_from_env() -> FastAPI:
    """ASGI factory entrypoint loading settings from environment / ``.env``."""
    settings = load_settings()
    return create_app(settings=settings, auto_initialize=True)
