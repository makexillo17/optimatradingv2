"""Token bucket asíncrono, sin ráfagas por encima de la capacidad."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from time import monotonic


class TokenBucketLimiter:
    def __init__(
        self,
        rate_per_second: float,
        capacity: float | None = None,
        *,
        clock: Callable[[], float] = monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second debe ser positivo")
        self.rate = rate_per_second
        self.capacity = capacity if capacity is not None else max(1.0, rate_per_second)
        if self.capacity < 1:
            raise ValueError("capacity debe permitir al menos un token")
        self._clock = clock
        self._sleep = sleep
        self._tokens = self.capacity
        self._updated = clock()

    async def acquire(self, tokens: float = 1.0) -> float:
        """Reserva tokens y espera lo necesario. Devuelve los segundos de espera."""
        if tokens > self.capacity:
            raise ValueError("se pidieron más tokens que la capacidad")
        now = self._clock()
        self._tokens = min(self.capacity, self._tokens + (now - self._updated) * self.rate)
        self._updated = now
        # El saldo negativo encola a los siguientes sin necesidad de un lock.
        self._tokens -= tokens
        wait = max(0.0, -self._tokens / self.rate)
        if wait > 0:
            await self._sleep(wait)
        return wait
