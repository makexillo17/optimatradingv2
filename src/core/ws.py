"""WebSocket con heartbeat y reconexión automática."""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake

from src.core.http import backoff_delay
from src.core.logging import log_event

logger = logging.getLogger(__name__)


class ReconnectingWebSocket:
    """Itera mensajes de texto y reconecta ante cualquier cierre, incluidos 4002/4003/4008.

    `websockets` responde por sí solo a los ping de protocolo. Además se envía un
    PING de texto periódico y se contesta a los ping de texto del servidor.
    """

    def __init__(
        self,
        url: str,
        on_open: Callable[[ClientConnection], Awaitable[None]],
        *,
        heartbeat_seconds: float = 10.0,
        idle_timeout: float = 60.0,
        open_timeout: float = 5.0,
        max_backoff: float = 30.0,
        base_backoff: float = 0.5,
    ) -> None:
        self._url = url
        self._on_open = on_open
        self._heartbeat = heartbeat_seconds
        self._idle = idle_timeout
        self._open_timeout = open_timeout
        self._cap = max_backoff
        self._base = base_backoff
        self.connections = 0

    async def _beat(self, ws: ClientConnection) -> None:
        with suppress(ConnectionClosed):
            while True:
                await asyncio.sleep(self._heartbeat)
                await ws.send("PING")

    async def messages(self) -> AsyncIterator[str]:
        attempt = 0
        while True:
            reason = "closed"
            code: int | None = None
            try:
                async with connect(
                    self._url, open_timeout=self._open_timeout, ping_interval=20, ping_timeout=20
                ) as ws:
                    self.connections += 1
                    await self._on_open(ws)
                    beat = asyncio.create_task(self._beat(ws))
                    try:
                        while True:
                            raw = await asyncio.wait_for(ws.recv(), timeout=self._idle)
                            attempt = 0
                            text = raw if isinstance(raw, str) else raw.decode()
                            if text.upper() == "PING":
                                await ws.send("PONG")
                            elif text.upper() != "PONG":
                                yield text
                    finally:
                        beat.cancel()
                        with suppress(asyncio.CancelledError):
                            await beat
            except ConnectionClosed as exc:
                code = exc.rcvd.code if exc.rcvd else None
            except TimeoutError:
                reason = "idle_timeout"
            except (OSError, InvalidHandshake) as exc:
                reason = type(exc).__name__
            delay = backoff_delay(attempt, base=self._base, cap=self._cap, u=random.random())
            log_event(
                logger,
                "ws_reconnect",
                level=logging.WARNING,
                reason=reason,
                close_code=code,
                delay_s=round(delay, 2),
            )
            await asyncio.sleep(delay)
            attempt = min(attempt + 1, 10)
