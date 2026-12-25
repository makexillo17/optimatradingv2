"""Lote completo contra PostgreSQL con un venue simulado."""

from __future__ import annotations

from datetime import timedelta
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from sqlalchemy import func, select

from src.anemona import batch as batch_module
from src.anemona.batch import BatchPipeline
from src.connectors.base import Fill, MarketMetadata, PriceSeries
from src.core.clock import from_ms
from src.core.db import Database
from src.core.models import EntityEpisode, EntityScoreSnapshot, TrackedEntity, VenueFill
from src.core.settings import Settings
from tests.fixtures.radar import DAY, HOUR, T0, fill, resolved

pytestmark = pytest.mark.postgres
GOOD, BOT = "0xgood", "0xbot"


class FakeVenue:
    """La cuenta buena compra a 0,40 un día antes de que el mercado salte y resuelva a 1."""

    venue = "polymarket"

    def __init__(self) -> None:
        self.markets: dict[str, MarketMetadata] = {}
        self.fills: list[Fill] = []
        self.price_calls = 0

    def add_round(self, number: int, opened: int, payout: float = 1.0) -> None:
        self.markets[f"c{number}"] = resolved(str(number), payout, opened + 2 * DAY)
        self.fills.append(
            fill(
                "BUY",
                1_000,
                0.40,
                opened,
                address=GOOD,
                condition_id=f"c{number}",
                market_symbol=f"yes{number}",
                tx_hash=f"g{number}",
            )
        )

    async def fetch_recent_large_trades(self, *_: Any) -> list[Fill]:
        noise = [fill("BUY", 9_000, 0.5, i, address=BOT, tx_hash=f"b{i}") for i in range(3)]
        return [f for f in self.fills if f.address == GOOD] + noise

    async def fetch_historical_fills(
        self, address: str, start: int, end: int, _: int | None = None
    ) -> list[Fill]:
        if address == BOT:
            return [
                fill("BUY", 200, 0.5, i * 60_000, address=BOT, tx_hash=f"b{i}") for i in range(500)
            ]
        return [f for f in self.fills if f.address == address and start <= f.timestamp_ms <= end]

    async def fetch_market_metadata(self, ids: list[str]) -> dict[str, MarketMetadata]:
        return {i: self.markets[i] for i in ids if i in self.markets}

    async def fetch_market_price_series(self, symbol: str, start: int, end: int) -> PriceSeries:
        self.price_calls += 1
        opened = next(f.timestamp_ms for f in self.fills if f.market_symbol == symbol)
        up = self.markets["c" + symbol.removeprefix("yes")].payouts == (1.0, 0.0)
        times = np.arange(opened - 14 * DAY, opened + 2 * DAY, HOUR, dtype=np.int64)
        wave = 0.40 + 0.01 * np.sin(np.arange(len(times)))
        later = 0.80 if up else 0.10
        return PriceSeries(times, np.where(times > opened + 2 * HOUR, later, wave))


@pytest.fixture
def clock() -> Any:
    state = {"now": T0 + 60 * DAY}
    with (
        patch.object(batch_module, "now_ms", lambda: state["now"]),
        patch.object(batch_module, "from_ms", from_ms),
    ):
        yield state


def pipeline(db: Database, venue: FakeVenue) -> BatchPipeline:
    return BatchPipeline(db, venue, Settings(_env_file=None))  # type: ignore[arg-type,call-arg]


async def entity(db: Database, address: str) -> TrackedEntity:
    async with db.sessions() as session:
        found = await session.scalar(select(TrackedEntity).where(TrackedEntity.address == address))
    assert found is not None
    return found


async def test_full_lifecycle_requires_out_of_sample_episodes(
    db: Database, clock: dict[str, int]
) -> None:
    venue = FakeVenue()
    rng = np.random.default_rng(1)
    for i in range(8):
        venue.add_round(i, int(i * 6 * DAY + rng.integers(0, DAY)))
    job = pipeline(db, venue)

    first = await job.run()
    assert (first.discovered, first.processed, first.failed, first.bots) == (2, 2, 0, 1)
    good, bot = await entity(db, GOOD), await entity(db, BOT)
    assert good.status == "probation" and good.promoted_at == from_ms(clock["now"])
    assert bot.status == "candidate"
    assert (bot.metadata_json or {})["bot_reasons"] == ["high_frequency"]

    # Repetir el lote no duplica nada ni salta la cuarentena.
    calls = venue.price_calls
    clock["now"] += HOUR
    again = await job.run()
    assert (again.discovered, again.processed, again.transitions) == (0, 1, 0)
    assert venue.price_calls == calls
    async with db.sessions() as session:
        assert await session.scalar(select(func.count()).select_from(VenueFill)) == 8
        assert await session.scalar(select(func.count()).select_from(EntityEpisode)) == 8
        assert await session.scalar(select(func.count(EntityEpisode.episode_id.distinct()))) == 8
        oos = select(func.count()).where(EntityEpisode.is_out_of_sample)
        assert await session.scalar(oos) == 0

    # Cuatro episodios nuevos no bastan; el quinto la activa.
    for i in range(4):
        venue.add_round(100 + i, 61 * DAY + i * 4 * DAY + i * i * HOUR)
    clock["now"] = T0 + 80 * DAY
    await job.run()
    assert (await entity(db, GOOD)).status == "probation"
    venue.add_round(104, 81 * DAY)
    clock["now"] = T0 + 85 * DAY
    await job.run()
    assert (await entity(db, GOOD)).status == "active"
    async with db.sessions() as session:
        assert await session.scalar(oos) == 5
        latest = await session.scalar(
            select(EntityScoreSnapshot).order_by(EntityScoreSnapshot.snapshot_id.desc())
        )
    assert latest is not None and latest.oos_episodes_n == 5

    # Tres pérdidas consecutivas la degradan y sale de la vigilancia.
    for i in range(3):
        venue.add_round(200 + i, 86 * DAY + i * DAY, payout=0.0)
    clock["now"] = T0 + 95 * DAY
    await job.run()
    decayed = await entity(db, GOOD)
    assert decayed.status == "decayed" and decayed.decayed_at is not None
    assert (decayed.metadata_json or {})["last_transition"]["reason"] == "oos_failure_streak"
    assert decayed.promoted_at == good.promoted_at
    assert decayed.decayed_at - decayed.promoted_at == timedelta(days=35)


async def test_one_failing_account_does_not_stop_the_batch(
    db: Database, clock: dict[str, int]
) -> None:
    venue = FakeVenue()
    venue.add_round(1, 0)
    original = venue.fetch_historical_fills

    async def flaky(address: str, *args: Any) -> list[Fill]:
        if address == BOT:
            raise ConnectionError("caído")
        return await original(address, *args)

    venue.fetch_historical_fills = flaky  # type: ignore[method-assign]
    report = await pipeline(db, venue).run()
    assert (report.processed, report.failed) == (1, 1)
