"""WS /ws/alerts: difunde las alertas que el worker guarda en PostgreSQL."""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import select

from src.api.anemona import describe_alerts
from src.core.clock import utc_now
from src.core.db import Database
from src.core.logging import log_event
from src.core.models import WatchAlert

logger = logging.getLogger(__name__)
router = APIRouter()

POLL_SECONDS = 2.0
MAX_CLIENTS = 200
QUEUE_SIZE = 100
# Una alerta puede confirmarse después que otra con fecha posterior.
OVERLAP = timedelta(seconds=30)
BATCH = 200


class AlertHub:
    """Un solo lector de la base para todos los clientes, activo solo si hay alguno."""

    def __init__(self, db: Database, poll_seconds: float = POLL_SECONDS) -> None:
        self._db = db
        self._poll = poll_seconds
        self._clients: set[asyncio.Queue[dict[str, Any]]] = set()
        self._task: asyncio.Task[None] | None = None

    def join(self) -> asyncio.Queue[dict[str, Any]] | None:
        if len(self._clients) >= MAX_CLIENTS:
            return None
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(QUEUE_SIZE)
        self._clients.add(queue)
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(utc_now()))
        return queue

    async def leave(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._clients.discard(queue)
        if not self._clients:
            await self.close()

    async def close(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    async def _run(self, since: datetime) -> None:
        sent: dict[UUID, datetime] = {}
        start = since
        while True:
            try:
                async with self._db.sessions() as db:
                    query = (
                        select(WatchAlert)
                        .where(
                            WatchAlert.detected_at >= max(start, since - OVERLAP),
                            WatchAlert.alert_id.not_in(sent),
                        )
                        .order_by(WatchAlert.detected_at)
                        .limit(BATCH)
                    )
                    items = await describe_alerts(db, list(await db.scalars(query)))
                for item in items:
                    sent[item.alert_id] = item.detected_at
                    since = max(since, item.detected_at)
                    self._publish({"type": "alert", "data": item.model_dump(mode="json")})
                sent = {k: at for k, at in sent.items() if at >= since - OVERLAP}
            except Exception as exc:
                log_event(logger, "alert_hub_failed", level=logging.ERROR, error=repr(exc)[:200])
            await asyncio.sleep(self._poll)

    def _publish(self, message: dict[str, Any]) -> None:
        for queue in self._clients:
            if queue.full():
                queue.get_nowait()  # cliente lento: pierde la más antigua, no frena al resto
            queue.put_nowait(message)


def _origin_allowed(ws: WebSocket) -> bool:
    """CORS no protege los WebSocket. Sin cabecera Origin no es un navegador."""
    origin = ws.headers.get("origin")
    return origin is None or origin.rstrip("/") in ws.app.state.settings.cors_origins


@router.websocket("/ws/alerts")
async def alerts(ws: WebSocket) -> None:
    hub: AlertHub | None = ws.app.state.alert_hub
    if not _origin_allowed(ws):
        await ws.close(1008)
        return
    queue = hub.join() if hub is not None else None
    if hub is None or queue is None:
        await ws.close(1013)
        return
    try:
        await ws.accept()
        await ws.send_json({"type": "ready"})

        async def push() -> None:
            while True:
                await ws.send_json(await queue.get())

        async def listen() -> None:
            while True:
                if await ws.receive_text() == "ping":
                    await ws.send_json({"type": "pong"})

        tasks = [asyncio.create_task(push()), asyncio.create_task(listen())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                error = task.exception()
                if error is not None and not isinstance(error, WebSocketDisconnect | RuntimeError):
                    raise error
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    except WebSocketDisconnect:
        pass
    finally:
        await hub.leave(queue)
