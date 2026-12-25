"""Liveness y readiness."""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from typing import Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from src.core.clock import utc_now
from src.core.connector_status import ConnectorState, connector_registry
from src.core.db import Database
from src.core.logging import log_event
from src.core.models import ServiceHeartbeat

logger = logging.getLogger(__name__)
router = APIRouter(tags=["salud"])
DB_TIMEOUT_SECONDS = 3.0


# El worker late cada 30 s; el cron, al terminar cada lote (cada 6-12 h).
MAX_BEAT_AGE = {"anemona-worker": timedelta(minutes=3), "anemona-cron": timedelta(hours=25)}


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class Readiness(BaseModel):
    status: Literal["ready", "degraded", "not_ready"]
    database: Literal["ok", "error", "not_configured"]
    connectors: dict[str, ConnectorState]
    services: dict[str, Literal["ok", "stale", "unknown"]] = Field(default_factory=dict)


async def _services(db: Database) -> dict[str, Literal["ok", "stale", "unknown"]]:
    async with db.sessions() as session:
        rows = await session.scalars(select(ServiceHeartbeat))
        beats = {row.service: row.beat_at for row in rows}
    now = utc_now()
    return {
        name: "unknown" if name not in beats else "ok" if now - beats[name] <= age else "stale"
        for name, age in MAX_BEAT_AGE.items()
    }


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
    services: dict[str, Literal["ok", "stale", "unknown"]] = {}
    if db is not None:
        try:
            services = await asyncio.wait_for(_services(db), timeout=DB_TIMEOUT_SECONDS)
        except Exception as exc:  # p. ej. migraciones pendientes: informa, no tumba la API
            services = dict.fromkeys(MAX_BEAT_AGE, "unknown")
            log_event(logger, "services_unknown", level=logging.ERROR, error=type(exc).__name__)
    down = "down" in connectors.values() or "stale" in services.values()
    return Readiness(
        status="degraded" if down else "ready",
        database=database,
        connectors=connectors,
        services=services,
    )
