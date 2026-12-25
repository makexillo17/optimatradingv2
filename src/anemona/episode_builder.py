"""Reconstrucción FIFO de episodios (round-turns) y markouts causales."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal

from src.connectors.base import Fill, MarketMetadata, PriceSeries
from src.core.clock import DAY_MS, HOUR_MS

Direction = Literal["long", "short", "yes", "no"]
Action = Literal["open", "add", "trim", "close"]

DUST_USD = 50.0
# Restos de redondeo: por debajo de esto la posición se considera liquidada.
FLAT_SHARES = 0.01
FLAT_FRACTION = 0.001
HORIZONS_MS = {
    "1h": HOUR_MS,
    "6h": 6 * HOUR_MS,
    "24h": 24 * HOUR_MS,
    "7d": 7 * DAY_MS,
}
MAX_PRICE_AGE_MS = 6 * HOUR_MS


@dataclass
class Episode:
    market_symbol: str
    condition_id: str
    direction: Direction
    opened_at_ms: int
    first_price: float
    closed_at_ms: int | None = None
    close_reason: Literal["sold", "resolved"] | None = None
    bought: float = 0.0
    cost: float = 0.0
    sold: float = 0.0
    proceeds: float = 0.0
    realized_pnl: float = 0.0
    fills_count: int = 0
    peak_shares: float = 0.0
    incomplete: bool = False  # vende más de lo comprado: falta historial previo
    tx_hashes: list[str] = field(default_factory=list)
    markouts: dict[str, float | None] = field(default_factory=dict)

    @property
    def avg_entry(self) -> float:
        return self.cost / self.bought if self.bought else 0.0

    @property
    def avg_exit(self) -> float | None:
        return self.proceeds / self.sold if self.sold else None

    @property
    def open_shares(self) -> float:
        return self.bought - self.sold

    @property
    def holding_seconds(self) -> int | None:
        if self.closed_at_ms is None:
            return None
        return (self.closed_at_ms - self.opened_at_ms) // 1000

    @property
    def is_closed(self) -> bool:
        return self.closed_at_ms is not None


class PositionTracker:
    """Lotes FIFO de un instrumento. También la usa el worker para clasificar cada evento."""

    def __init__(self, direction: Direction) -> None:
        self.direction = direction
        self.episodes: list[Episode] = []
        self._lots: deque[tuple[float, float]] = deque()  # (acciones, precio)
        self._current: Episode | None = None

    @property
    def current(self) -> Episode | None:
        return self._current

    def apply(self, fill: Fill) -> Action | None:
        return self._buy(fill) if fill.side == "BUY" else self._sell(fill)

    def _buy(self, fill: Fill) -> Action:
        action: Action = "add"
        if self._current is None:
            action = "open"
            self._current = Episode(
                fill.market_symbol,
                fill.condition_id,
                self.direction,
                fill.timestamp_ms,
                fill.price,
            )
            self.episodes.append(self._current)
        episode = self._current
        self._lots.append((fill.size, fill.price))
        episode.bought += fill.size
        episode.cost += fill.notional_usd
        episode.peak_shares = max(episode.peak_shares, episode.open_shares)
        self._touch(episode, fill)
        return action

    def _sell(self, fill: Fill) -> Action | None:
        episode = self._current
        if episode is None:
            return None  # venta sin compra conocida: anterior al historial disponible
        sold = self._consume(fill.size, fill.price, episode)
        if fill.size - sold > max(FLAT_SHARES, FLAT_FRACTION * episode.peak_shares):
            episode.incomplete = True
        self._touch(episode, fill)
        if episode.open_shares <= max(FLAT_SHARES, FLAT_FRACTION * episode.peak_shares):
            self._close(fill.timestamp_ms, "sold")
            return "close"
        return "trim"

    def _consume(self, size: float, price: float, episode: Episode) -> float:
        remaining = size
        while remaining > 1e-12 and self._lots:
            lot_size, lot_price = self._lots.popleft()
            used = min(lot_size, remaining)
            episode.realized_pnl += used * (price - lot_price)
            episode.sold += used
            episode.proceeds += used * price
            remaining -= used
            if lot_size - used > 1e-12:
                self._lots.appendleft((lot_size - used, lot_price))
        return size - remaining

    @staticmethod
    def _touch(episode: Episode, fill: Fill) -> None:
        episode.fills_count += 1
        if fill.tx_hash and fill.tx_hash not in episode.tx_hashes:
            episode.tx_hashes.append(fill.tx_hash)

    def _close(self, timestamp_ms: int, reason: Literal["sold", "resolved"]) -> None:
        episode = self._current
        if episode is not None:
            episode.closed_at_ms = timestamp_ms
            episode.close_reason = reason
        self._current = None
        self._lots.clear()

    def settle(self, payout: float, timestamp_ms: int) -> None:
        """Liquida lo que quede abierto al pago de la resolución."""
        episode = self._current
        if episode is None:
            return
        self._consume(episode.open_shares, payout, episode)
        self._close(max(timestamp_ms, episode.opened_at_ms), "resolved")


def token_direction(market: MarketMetadata | None, token_id: str) -> Direction:
    if market is None or token_id not in market.token_ids:
        return "long"
    return "yes" if market.token_ids.index(token_id) == 0 else "no"


def build_episodes(
    fills: Iterable[Fill],
    markets: Mapping[str, MarketMetadata],
    as_of_ms: int,
    dust_usd: float = DUST_USD,
) -> list[Episode]:
    """Episodios de una cuenta usando solo hechos conocidos en `as_of_ms`.

    El umbral de polvo se aplica al episodio completo. Quitar antes las ejecuciones pequeñas
    descuadraría el inventario FIFO.
    """
    trackers: dict[str, PositionTracker] = {}
    condition_of: dict[str, str] = {}
    ordered = sorted(
        (f for f in fills if f.timestamp_ms <= as_of_ms),
        # A igual marca, primero las compras: un split y su venta comparten transacción.
        key=lambda f: (f.timestamp_ms, f.side == "SELL", f.tx_hash),
    )
    for fill in ordered:
        market = markets.get(fill.condition_id)
        resolved = market.resolved_at_ms if market is not None else None
        if resolved is not None and fill.timestamp_ms > resolved:
            continue  # operaciones posteriores a la resolución: canje, no información
        symbol = fill.market_symbol
        if symbol not in trackers:
            trackers[symbol] = PositionTracker(token_direction(market, symbol))
            condition_of[symbol] = fill.condition_id
        trackers[symbol].apply(fill)
    episodes: list[Episode] = []
    for symbol, tracker in trackers.items():
        market = markets.get(condition_of[symbol])
        if (
            market is not None
            and market.resolved_at_ms is not None
            and market.resolved_at_ms <= as_of_ms
            and symbol in market.token_ids
        ):
            payout = market.payout(symbol)
            if payout is not None:
                tracker.settle(payout, market.resolved_at_ms)
        episodes.extend(e for e in tracker.episodes if e.cost >= dust_usd)
    return sorted(episodes, key=lambda e: (e.opened_at_ms, e.market_symbol))


def price_at(
    series: PriceSeries, market: MarketMetadata | None, token: str, timestamp_ms: int
) -> float | None:
    """Precio conocido en la marca; tras la resolución, el pago definitivo."""
    if (
        market is not None
        and market.resolved_at_ms is not None
        and timestamp_ms >= market.resolved_at_ms
        and token in market.token_ids
    ):
        return market.payout(token)
    return series.at(timestamp_ms, MAX_PRICE_AGE_MS)


def compute_markouts(
    episode: Episode, series: PriceSeries, market: MarketMetadata | None, as_of_ms: int
) -> dict[str, float | None]:
    """Cambio relativo de la probabilidad implícita desde la primera compra.

    Un horizonte que aún no ha transcurrido en `as_of_ms` queda en None.
    """
    result: dict[str, float | None] = {}
    for name, horizon in HORIZONS_MS.items():
        target = episode.opened_at_ms + horizon
        later = (
            price_at(series, market, episode.market_symbol, target) if target <= as_of_ms else None
        )
        result[name] = None if later is None else later / episode.first_price - 1
    return result
