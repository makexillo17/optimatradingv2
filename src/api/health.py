"""Liveness y readiness."""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel

from src.core.connector_status import ConnectorState, connector_registry
from src.core.db import Database
from src.core.logging import log_event

logger = logging.getLogger(__name__)
router = APIRouter(tags=["salud"])
DB_TIMEOUT_SECONDS = 3.0


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class Readiness(BaseModel):
    status: Literal["ready", "degraded", "not_ready"]
    database: Literal["ok", "error", "not_configured"]
    connectors: dict[str, ConnectorState]


@router.get("/health")
async def health() -> Health:
    return Health()


@router.get("/ready")
async def ready(request: Request, response: Response) -> Readiness:
    """503 si PostgreSQL no responde. Un conector caído degrada, pero no saca el servicio."""
    db: Database | None = request.app.state.db
    database: Literal["ok", "error", "not_configured"] = "not_configured"
    if db is not None:
        try:
            await asyncio.wait_for(db.ping(), timeout=DB_TIMEOUT_SECONDS)
            database = "ok"
        except Exception as exc:  # cualquier fallo de conexión significa "no listo"
            database = "error"
            log_event(logger, "readiness_failed", level=logging.ERROR, error=type(exc).__name__)
    connectors = connector_registry.snapshot()
    if database != "ok":
        response.status_code = 503
        return Readiness(status="not_ready", database=database, connectors=connectors)
    down = any(state == "down" for state in connectors.values())
    return Readiness(
        status="degraded" if down else "ready", database=database, connectors=connectors
    )
