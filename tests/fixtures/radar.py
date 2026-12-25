"""Constructores deterministas de ejecuciones, mercados y episodios."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.anemona.episode_builder import Episode
from src.connectors.base import Fill, MarketMetadata, PriceSeries

HOUR = 3_600_000
DAY = 24 * HOUR
T0 = 1_780_000_000_000 - 1_780_000_000_000 % HOUR


def fill(side: str, size: float, price: float, at: int, **extra: Any) -> Fill:
    values: dict[str, Any] = {
        "venue": "polymarket",
        "address": "0xa",
        "tx_hash": f"tx{at}{side}",
        "market_symbol": "yes1",
        "condition_id": "c1",
        "side": side,
        "price": price,
        "size": size,
        "timestamp_ms": T0 + at,
    }
    return Fill(**{**values, **extra})


def market(index: str = "1", **extra: Any) -> MarketMetadata:
    values: dict[str, Any] = {
        "venue": "polymarket",
        "condition_id": f"c{index}",
        "market_id": index,
        "event_id": f"e{index}",
        "question": f"¿Ocurrirá {index}?",
        "slug": f"m{index}",
        "event_slug": f"ev{index}",
        "rules": "reglas",
        "token_ids": (f"yes{index}", f"no{index}"),
        "outcomes": ("Yes", "No"),
        "tick_size": 0.01,
        "taker_fee_rate": 0.05,
        "negative_risk_group_id": None,
        "end_time_ms": None,
    }
    return MarketMetadata(**{**values, **extra})


def resolved(index: str, payout_yes: float, at: int) -> MarketMetadata:
    return market(
        index,
        resolution_status="resolved",
        payouts=(payout_yes, 1 - payout_yes),
        resolved_at_ms=T0 + at,
    )


def series(prices: list[float], start: int = 0) -> PriceSeries:
    return PriceSeries(
        T0 + start + np.arange(len(prices), dtype=np.int64) * HOUR, np.array(prices, dtype=float)
    )


def episode(
    pnl: float,
    opened: int = 0,
    held: int | None = DAY,
    markout: float | None = 0.1,
    **extra: Any,
) -> Episode:
    values: dict[str, Any] = {
        "market_symbol": f"t{opened}",
        "condition_id": f"c{opened}",
        "direction": "yes",
        "opened_at_ms": T0 + opened,
        "first_price": 0.5,
        "closed_at_ms": None if held is None else T0 + opened + held,
        "bought": 200.0,
        "cost": 100.0,
        "realized_pnl": pnl,
        "markouts": {"24h": markout},
    }
    return Episode(**{**values, **extra})
