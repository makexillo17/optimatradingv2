"""Contrato común de los venues. El scoring y el worker solo dependen de este módulo.

HyperliquidAdapter queda diferido a la Expansión Fase 2. Restricciones conocidas del venue:
- WebSocket de usuario: máximo 10 direcciones únicas por IP.
- REST userFillsByTime: solo los 10.000 fills más recientes por cuenta, así que el histórico
  completo exige persistirlo de forma incremental desde el primer día.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.optima_quant.market_data import Floats, Ints

FillKind = Literal["trade", "split", "merge"]
ResolutionStatus = Literal["unresolved", "proposed", "challenged", "resolved", "cancelled"]


@dataclass(frozen=True, slots=True)
class Fill:
    venue: str
    address: str
    tx_hash: str
    market_symbol: str  # identificador del instrumento; en Polymarket, el clob_token_id
    condition_id: str
    side: Literal["BUY", "SELL"]
    price: float
    size: float
    timestamp_ms: int
    kind: FillKind = "trade"

    @property
    def notional_usd(self) -> float:
        return self.price * self.size


@dataclass(frozen=True, slots=True)
class PriceSeries:
    """Precio vigente en cada marca. Leer en `t` solo usa puntos con marca <= t."""

    times_ms: Ints
    prices: Floats

    @staticmethod
    def empty() -> PriceSeries:
        return PriceSeries(np.array([], dtype=np.int64), np.array([], dtype=np.float64))

    def at(self, timestamp_ms: int, max_age_ms: int) -> float | None:
        index = int(np.searchsorted(self.times_ms, timestamp_ms, side="right")) - 1
        if index < 0 or timestamp_ms - int(self.times_ms[index]) > max_age_ms:
            return None
        return float(self.prices[index])


@dataclass(frozen=True, slots=True)
class MarketMetadata:
    venue: str
    condition_id: str
    market_id: str
    event_id: str
    question: str
    slug: str
    event_slug: str
    rules: str
    token_ids: tuple[str, ...]
    outcomes: tuple[str, ...]
    tick_size: float
    taker_fee_rate: float
    negative_risk_group_id: str | None
    end_time_ms: int | None
    resolution_status: ResolutionStatus = "unresolved"
    payouts: tuple[float, ...] | None = None  # por acción, solo si está resuelto
    resolved_at_ms: int | None = None
    volume_usd: float = 0.0

    @property
    def correlation_key(self) -> str:
        """Los mercados de un mismo evento se consideran correlacionados."""
        return self.negative_risk_group_id or self.event_id or self.condition_id

    @property
    def url(self) -> str:
        return f"https://polymarket.com/event/{self.event_slug or self.slug}"

    def payout(self, token_id: str) -> float | None:
        if self.resolution_status != "resolved" or self.payouts is None:
            return None
        return self.payouts[self.token_ids.index(token_id)]


class BaseVenueAdapter(ABC):
    venue: str

    @abstractmethod
    async def fetch_historical_fills(
        self, address: str, start_ms: int, end_ms: int
    ) -> list[Fill]: ...

    @abstractmethod
    async def fetch_market_price_series(
        self, market_symbol: str, start_ms: int, end_ms: int
    ) -> PriceSeries: ...

    @abstractmethod
    async def fetch_market_metadata(
        self, condition_ids: Sequence[str]
    ) -> dict[str, MarketMetadata]: ...

    @abstractmethod
    def stream_entity_events(
        self, addresses: Callable[[], Collection[str]]
    ) -> AsyncGenerator[Fill]: ...
