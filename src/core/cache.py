"""Caché TTL en memoria, acotada, y circuit breaker de presupuesto diario."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from datetime import date, datetime
from time import monotonic
from typing import Generic, TypeVar

from src.core.clock import utc_now

V = TypeVar("V")


class TTLCache(Generic[V]):
    def __init__(
        self, ttl_seconds: float, max_items: int = 1024, clock: Callable[[], float] = monotonic
    ) -> None:
        self._ttl = ttl_seconds
        self._max = max_items
        self._clock = clock
        self._data: OrderedDict[str, tuple[float, V]] = OrderedDict()

    def get(self, key: str) -> V | None:
        item = self._data.get(key)
        if item is None:
            return None
        if self._clock() >= item[0]:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return item[1]

    def set(self, key: str, value: V) -> None:
        self._data[key] = (self._clock() + self._ttl, value)
        self._data.move_to_end(key)
        while len(self._data) > self._max:
            self._data.popitem(last=False)


class DailyBudgetBreaker:
    """Reserva el costo máximo antes de llamar y lo ajusta al costo real después."""

    def __init__(self, max_daily_usd: float, now: Callable[[], datetime] = utc_now) -> None:
        self.max_daily_usd = max_daily_usd
        self._now = now
        self._day: date = now().date()
        self._spent = 0.0

    def _roll(self) -> None:
        today = self._now().date()
        if today != self._day:
            self._day, self._spent = today, 0.0

    @property
    def spent_usd(self) -> float:
        self._roll()
        return self._spent

    def seed(self, spent_usd: float) -> None:
        """Carga el gasto persistido hoy, para que un reinicio no reabra el presupuesto."""
        self._roll()
        self._spent = max(self._spent, spent_usd)

    def try_reserve(self, usd: float) -> bool:
        self._roll()
        if self._spent + usd > self.max_daily_usd:
            return False
        self._spent += usd
        return True

    def settle(self, reserved_usd: float, actual_usd: float) -> None:
        self._roll()
        self._spent = max(0.0, self._spent - reserved_usd + actual_usd)
