"""Aplicación FastAPI."""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from src.api.alerts_ws import AlertHub
from src.api.alerts_ws import router as alerts_ws_router
from src.api.anemona import router as anemona_router
from src.api.health import router as health_router
from src.core.db import Database
from src.core.logging import configure_logging, correlation_id, log_event
from src.core.settings import Settings, get_settings

logger = logging.getLogger(__name__)
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or get_settings()
    configure_logging(config.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.db = Database(config) if config.database_url else None
        app.state.alert_hub = AlertHub(app.state.db) if app.state.db is not None else None
        log_event(logger, "api_started", env=config.app_env, database=app.state.db is not None)
        try:
            yield
        finally:
            if app.state.alert_hub is not None:
                await app.state.alert_hub.close()
            if app.state.db is not None:
                await app.state.db.dispose()
            log_event(logger, "api_stopped")

    app = FastAPI(title="OptimaTrading V2", version="2.0.0", lifespan=lifespan)
    app.state.settings = config
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins,
        allow_methods=["GET"],
        allow_headers=["content-type", "x-correlation-id"],
        expose_headers=["x-correlation-id"],
    )

    @app.middleware("http")
    async def trace(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        supplied = request.headers.get("x-correlation-id", "")
        value = supplied if _SAFE_ID.fullmatch(supplied) else uuid4().hex
        token = correlation_id.set(value)
        start = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["x-correlation-id"] = value
            return response
        finally:
            log_event(
                logger,
                "http_request",
                latency_ms=round((perf_counter() - start) * 1000, 2),
                method=request.method,
                path=request.url.path,
                status=status,
            )
            correlation_id.reset(token)

    app.include_router(health_router)
    app.include_router(health_router, prefix="/api/v1")
    app.include_router(anemona_router)
    app.include_router(alerts_ws_router)
    return app
