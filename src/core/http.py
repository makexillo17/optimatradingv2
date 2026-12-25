"""Cliente HTTP de solo lectura con timeouts, reintentos y límites de tasa."""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import perf_counter
from typing import Any

import httpx

from src.core.logging import log_event
from src.core.rate_limit import TokenBucketLimiter

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
MAX_RETRY_AFTER_SECONDS = 120.0


class HttpError(RuntimeError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def backoff_delay(attempt: int, *, base: float = 0.5, cap: float = 30.0, u: float) -> float:
    """Backoff exponencial con jitter: entre el 50 % y el 100 % del escalón."""
    step = min(cap, base * float(2**attempt))
    return step * (0.5 + 0.5 * u)


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    """Acepta segundos o fecha HTTP."""
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = (when - (now or datetime.now(UTC))).total_seconds()
    return max(0.0, seconds) if seconds == seconds else None


class ResilientHttpClient:
    def __init__(
        self,
        base_url: str,
        *,
        connect_timeout: float = 5.0,
        read_timeout: float = 15.0,
        max_attempts: int = 5,
        limiters: list[tuple[str, TokenBucketLimiter]] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(read_timeout, connect=connect_timeout),
            transport=transport,
            headers={"accept": "application/json", "user-agent": "optimatrading/2.0"},
        )
        self._max_attempts = max_attempts
        # Se aplican todos los límites cuyo prefijo coincide (general + específico).
        self._limiters = limiters or []
        self._sleep = sleep

    async def __aenter__(self) -> ResilientHttpClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return await self._request("GET", path, params=params)

    async def post_json(self, path: str, body: Any) -> Any:
        """POST de lectura (lotes de libros). También se reintenta: no modifica estado."""
        return await self._request("POST", path, json=body)

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        last_error: Exception | None = None
        for attempt in range(self._max_attempts):
            for prefix, limiter in self._limiters:
                if path.startswith(prefix):
                    await limiter.acquire()
            start = perf_counter()
            status: int | None = None
            retry_after: float | None = None
            try:
                response = await self._client.request(method, path, **kwargs)
                status = response.status_code
                if status < 400:
                    return response.json()
                if status not in RETRYABLE_STATUS:
                    raise HttpError(f"{method} {path} -> {status}: {response.text[:200]}", status)
                last_error = HttpError(f"{method} {path} -> {status}", status)
                retry_after = parse_retry_after(response.headers.get("retry-after"))
            except httpx.TransportError as exc:
                last_error = exc
            except ValueError as exc:  # cuerpo que no es JSON
                raise HttpError(f"{method} {path}: respuesta no JSON", status) from exc
            if attempt + 1 == self._max_attempts:
                break
            if retry_after is not None and retry_after > MAX_RETRY_AFTER_SECONDS:
                raise HttpError(f"{method} {path}: Retry-After de {retry_after:.0f}s", status)
            delay = max(retry_after or 0.0, backoff_delay(attempt, u=random.random()))
            log_event(
                logger,
                "http_retry",
                level=logging.WARNING,
                latency_ms=round((perf_counter() - start) * 1000, 1),
                path=path,
                status=status,
                attempt=attempt + 1,
                delay_s=round(delay, 2),
                error=type(last_error).__name__,
            )
            await self._sleep(delay)
        raise HttpError(
            f"{method} {path}: agotados {self._max_attempts} intentos ({last_error!r})",
            getattr(last_error, "status", None),
        ) from last_error
