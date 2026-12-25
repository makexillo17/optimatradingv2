"""Exclusión de bots, creadores de mercado y direcciones de infraestructura."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from statistics import median

from src.anemona.episode_builder import Episode
from src.connectors.base import Fill
from src.core.clock import DAY_MS

MAX_TRADES_PER_DAY = 25.0
MIN_MEDIAN_HOLDING_SECONDS = 300
MAX_TWO_SIDED_SHARE = 0.5


@dataclass(frozen=True, slots=True)
class BotVerdict:
    trades_per_day: float
    median_holding_seconds: float | None
    two_sided_share: float
    reasons: tuple[str, ...]

    @property
    def is_bot(self) -> bool:
        return bool(self.reasons)


def trades_per_day(fills: Sequence[Fill]) -> float:
    """Transacciones por día natural del periodo observado (mínimo, un día)."""
    if not fills:
        return 0.0
    times = [f.timestamp_ms for f in fills]
    days = max((max(times) - min(times)) / DAY_MS, 1.0)
    return len({f.tx_hash for f in fills}) / days


def two_sided_share(episodes: Sequence[Episode]) -> float:
    """Proporción de mercados donde se mantuvieron a la vez los dos resultados."""
    by_condition: dict[str, list[Episode]] = defaultdict(list)
    for episode in episodes:
        by_condition[episode.condition_id].append(episode)
    if not by_condition:
        return 0.0
    never = 2**62

    def overlaps(items: list[Episode]) -> bool:
        return any(
            a.market_symbol != b.market_symbol
            and a.opened_at_ms < (b.closed_at_ms or never)
            and b.opened_at_ms < (a.closed_at_ms or never)
            for i, a in enumerate(items)
            for b in items[i + 1 :]
        )

    return sum(overlaps(items) for items in by_condition.values()) / len(by_condition)


def classify(
    address: str,
    fills: Sequence[Fill],
    episodes: Sequence[Episode],
    ignored_addresses: Collection[str] = (),
) -> BotVerdict:
    frequency = trades_per_day(fills)
    holdings = [e.holding_seconds for e in episodes if e.holding_seconds is not None]
    holding = float(median(holdings)) if holdings else None
    both = two_sided_share(episodes)
    reasons = []
    if address.lower() in {a.lower() for a in ignored_addresses}:
        reasons.append("infrastructure_address")
    if frequency > MAX_TRADES_PER_DAY:
        reasons.append("high_frequency")
    if holding is not None and holding < MIN_MEDIAN_HOLDING_SECONDS:
        reasons.append("short_holding")
    if len(episodes) >= 6 and both > MAX_TWO_SIDED_SHARE:
        reasons.append("two_sided_arbitrage")
    return BotVerdict(frequency, holding, both, tuple(reasons))
