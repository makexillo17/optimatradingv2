"""Worker contra PostgreSQL con venue, IA y canales simulados."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection
from typing import Any

import httpx
import numpy as np
import pytest
from sqlalchemy import func, select

from src.ai_auditor.client import Completion
from src.ai_auditor.service import AIAuditor, ModelTier
from src.anemona import repository as repo
from src.anemona.notifier import Notifier
from src.anemona.watch_worker import WatchWorker
from src.connectors.base import Fill, MarketMetadata
from src.core.cache import DailyBudgetBreaker
from src.core.clock import from_ms, now_ms
from src.core.db import Database
from src.core.models import (
    EntityEpisode,
    RiskReview,
    ServiceHeartbeat,
    TrackedEntity,
    VenueFill,
    WatchAlert,
)
from src.core.settings import Settings
from src.optima_quant.context_service import BookSnapshot, PredictionMarketView
from tests.fixtures.radar import DAY, HOUR, market
from tests.unit.test_ai_auditor import VALID

pytestmark = pytest.mark.postgres


class FakeVenue:
    venue = "polymarket"
    last_poll_ms: int | None = None

    def __init__(self) -> None:
        self.queue: list[Fill] = []
        self.opened = 0

    async def fetch_market_metadata(self, ids: list[str]) -> dict[str, MarketMetadata]:
        return {i: market(i.removeprefix("c")) for i in ids}

    async def stream_entity_events(
        self, addresses: Callable[[], Collection[str]]
    ) -> AsyncGenerator[Fill]:
        self.opened += 1
        for item in list(self.queue):
            if item.address in addresses():
                yield item
        await asyncio.sleep(3600)


class FakeProvider:
    def __init__(self) -> None:
        self.models: list[str] = []

    async def complete(self, *, model: str, **_: Any) -> Completion:
        self.models.append(model)
        return Completion(json.dumps(VALID), "end_turn", model, 100, 50)


class Rig:
    def __init__(self, db: Database, jump: bool = False) -> None:
        self.db, self.venue, self.provider = db, FakeVenue(), FakeProvider()
        self.sent: list[dict[str, Any]] = []
        self.channel_status = 204
        self.jump = jump

        def receive(request: httpx.Request) -> httpx.Response:
            self.sent.append(json.loads(request.content))
            return httpx.Response(self.channel_status)

        settings = Settings(  # type: ignore[call-arg]
            _env_file=None,
            discord_webhook_url="https://discord.test/secreto",  # type: ignore[arg-type]
            anemona_poll_seconds=5,
            ai_min_notional_usd=1_000,
        )
        auditor = AIAuditor(
            self.provider,
            {"fast": ModelTier("rapido", 1, 1), "reasoning": ModelTier("profundo", 1, 1)},
            DailyBudgetBreaker(10),
            1,
        )
        self.worker = WatchWorker(
            db,
            self.venue,  # type: ignore[arg-type]
            auditor,
            Notifier(settings, httpx.MockTransport(receive)),
            settings,
            self.view,
        )

    async def view(self, _: MarketMetadata | None, fill: Fill) -> PredictionMarketView:
        now = now_ms()
        prices = [0.40, 0.40, 0.40, 0.85 if self.jump else 0.41]
        times = np.array([now - 3 * HOUR, now - 2 * HOUR, now - HOUR, now], dtype=np.int64)
        mid = prices[-1]
        book = BookSnapshot(now, ((mid - 0.005, 9_999.0),), ((mid + 0.005, 9_999.0),), 0.01)
        return PredictionMarketView(times, np.array(prices), book)

    async def track(self, address: str, status: str) -> TrackedEntity:
        async with self.db.sessions.begin() as session:
            entity = TrackedEntity(
                venue="polymarket",
                address=address,
                status=status,
                first_seen_at=from_ms(now_ms() - 90 * DAY),
                promoted_at=from_ms(now_ms() - 40 * DAY),
                last_activity_at=from_ms(now_ms()),
            )
            session.add(entity)
        await self.worker.reload()
        return entity

    async def alerts(self) -> list[WatchAlert]:
        async with self.db.sessions() as session:
            return list(await session.scalars(select(WatchAlert).order_by(WatchAlert.detected_at)))


def trade(address: str = "0xa", side: str = "BUY", ago: int = 5_000, **extra: Any) -> Fill:
    values: dict[str, Any] = {
        "venue": "polymarket",
        "address": address,
        "tx_hash": f"{address}{side}{ago}",
        "market_symbol": "yes1",
        "condition_id": "c1",
        "side": side,
        "price": 0.41,
        "size": 5_000.0,
        "timestamp_ms": now_ms() - ago,
    }
    return Fill(**{**values, **extra})


async def test_active_entity_alert_is_enriched_and_delivered_once(db: Database) -> None:
    rig = Rig(db)
    await rig.track("0xa", "active")
    event = trade()
    assert await rig.worker.handle(event) is not None
    for _ in range(3):
        assert await rig.worker.handle(event) is None  # reenvío idéntico
    [alert] = await rig.alerts()
    assert (alert.action, alert.direction, alert.severity) == ("open", "yes", "notify")
    assert alert.idempotency_key == repo.idempotency_key(
        "polymarket", "0xa", event.tx_hash, "yes1", "open"
    )
    assert alert.optima_context["environment_allows_entry"] is True
    assert alert.optima_context["event"]["is_out_of_sample"] is True
    assert alert.ai_audit["classification"] == "RETAIL_CHASE"
    assert alert.delivered and alert.delivered_at is not None
    assert rig.provider.models == ["profundo"]
    assert len(rig.sent) == 1
    body = rig.sent[0]["content"]
    assert "[PAPER]" in body and "https://polymarket.com/event/ev1" in body
    assert rig.sent[0]["allowed_mentions"] == {"parse": []}
    assert rig.worker.stats.duplicates == 3


async def test_probation_is_logged_with_fast_triage_and_never_notified(db: Database) -> None:
    rig = Rig(db)
    await rig.track("0xa", "probation")
    await rig.worker.handle(trade())
    [alert] = await rig.alerts()
    assert alert.severity == "log" and not alert.delivered
    assert rig.provider.models == ["rapido"] and not rig.sent


async def test_late_chase_is_flagged_and_skips_the_expensive_model(db: Database) -> None:
    rig = Rig(db, jump=True)
    await rig.track("0xa", "active")
    await rig.worker.handle(trade(price=0.85))
    [alert] = await rig.alerts()
    assert alert.optima_context["blocking_reasons"] == ["OVEREXTENDED_KALMAN"]
    assert alert.risk_decision["authorized_usd"] == 0 and alert.severity == "notify"
    assert rig.provider.models == ["rapido"]


async def test_actions_follow_the_position_and_dust_only_updates_inventory(db: Database) -> None:
    rig = Rig(db)
    await rig.track("0xa", "active")
    steps = [
        trade(ago=9_000),
        trade(ago=8_000, size=10.0),  # polvo
        trade(ago=7_000),
        trade(side="SELL", ago=6_000),
        trade(side="SELL", ago=5_000, size=5_010.0),
        trade(side="SELL", ago=4_000),  # sin inventario
    ]
    for step in steps:
        await rig.worker.handle(step)
    alerts = await rig.alerts()
    assert [a.action for a in alerts] == ["open", "add", "trim", "close"]
    assert alerts[-1].ai_audit["status"] == "skipped"
    async with db.sessions() as session:
        assert await session.scalar(select(func.count()).select_from(VenueFill)) == 6


async def test_consensus_is_consolidated_without_adding_notional(db: Database) -> None:
    rig = Rig(db)
    for address in ("0xa", "0xb", "0xd"):
        await rig.track(address, "active")
    for i, address in enumerate(("0xa", "0xb", "0xd", "0xa")):
        await rig.worker.handle(trade(address, ago=5_000 - i))
    await rig.worker.handle(trade("0xb", ago=100, market_symbol="no1"))
    decisions = [a.risk_decision for a in await rig.alerts()]
    assert [d["conviction"] for d in decisions] == ["single", "high", "high", "high", "single"]
    assert sum(d["authorized_usd"] for d in decisions) == 1_000
    severities = [a.severity for a in await rig.alerts()]
    assert severities == ["notify", "notify", "log", "log", "notify"]


async def test_blocked_entry_does_not_hide_a_later_valid_one(db: Database) -> None:
    rig = Rig(db, jump=True)
    await rig.track("0xa", "active")
    await rig.worker.handle(trade(ago=9_000))
    await rig.worker.handle(trade(ago=8_000))
    rig.jump = False
    await rig.worker.handle(trade(ago=7_000))
    alerts = await rig.alerts()
    assert [a.risk_decision["conviction"] for a in alerts] == ["blocked", "blocked", "single"]
    assert [a.severity for a in alerts] == ["notify", "log", "notify"]
    assert [a.risk_decision["authorized_usd"] for a in alerts] == [0, 0, 1_000]


async def add_oos_losses(db: Database, entity: TrackedEntity, count: int, pnl: float) -> None:
    async with db.sessions.begin() as session:
        for i in range(count):
            opened = from_ms(now_ms() - (30 - i) * DAY)
            session.add(
                EntityEpisode(
                    entity_id=entity.entity_id,
                    market_symbol=f"viejo{i}",
                    direction="yes",
                    opened_at=opened,
                    closed_at=opened,
                    avg_entry_price=0.5,
                    notional_usd=100,
                    realized_pnl_usd=pnl,
                    is_out_of_sample=True,
                )
            )


async def test_drawdown_halves_then_pauses_until_human_review(db: Database) -> None:
    rig = Rig(db)
    entity = await rig.track("0xa", "active")
    await add_oos_losses(db, entity, 1, -50)
    await rig.worker.reload()
    await rig.worker.handle(trade(ago=9_000))
    [first] = await rig.alerts()
    assert first.risk_decision["state"] == "reduced"
    assert first.risk_decision["authorized_usd"] == pytest.approx(475)  # 10 % de 9.500, a la mitad

    await add_oos_losses(db, await rig.track("0xb", "active"), 6, -100)
    await rig.worker.reload()
    await rig.worker.handle(trade(ago=8_000, condition_id="c2", market_symbol="yes2"))
    paused = (await rig.alerts())[-1]
    assert paused.risk_decision["state"] == "paused"
    assert (paused.severity, paused.risk_decision["authorized_usd"]) == ("log", 0)

    async with db.sessions.begin() as session:
        session.add(RiskReview(cohort="polymarket:active", note="revisado"))
    await rig.worker.reload()
    await rig.worker.handle(trade(ago=7_000, condition_id="c3", market_symbol="yes3"))
    assert (await rig.alerts())[-1].severity == "notify"


async def until(condition: Callable[[], Awaitable[bool]]) -> None:
    async with asyncio.timeout(10):
        while not await condition():  # noqa: ASYNC110
            await asyncio.sleep(0.02)


async def test_unknown_address_is_ignored(db: Database) -> None:
    rig = Rig(db)
    await rig.track("0xa", "candidate")
    assert await rig.worker.handle(trade()) is None
    assert not await rig.alerts()


async def test_failed_delivery_stays_pending(db: Database) -> None:
    rig = Rig(db)
    await rig.track("0xa", "active")
    rig.channel_status = 400
    await rig.worker.handle(trade())
    [alert] = await rig.alerts()
    assert not alert.delivered
    rig.channel_status = 204
    assert await rig.worker.deliver(alert.alert_id)
    assert (await rig.alerts())[0].delivered


async def test_run_loop_retries_failures_and_stops_cleanly(
    db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = Rig(db)
    monkeypatch.setattr(rig.worker._settings, "anemona_poll_seconds", 0.01)
    await rig.track("0xa", "active")
    rig.venue.queue = [trade(ago=6_000), trade(ago=5_000)]
    real, failures = rig.worker._load_view, 2

    async def unstable(info: MarketMetadata | None, fill: Fill) -> PredictionMarketView:
        nonlocal failures
        if failures:
            failures -= 1
            raise ConnectionError("libro no disponible")
        return await real(info, fill)

    rig.worker._load_view = unstable
    stop = asyncio.Event()
    task = asyncio.create_task(rig.worker.run(stop))

    async def both() -> bool:
        return len(await rig.alerts()) == 2

    await until(both)
    stop.set()
    await asyncio.wait_for(task, 10)
    assert rig.venue.opened == 3 and rig.worker.stats.failures == 2
    async with db.sessions() as session:
        beat = await session.get(ServiceHeartbeat, "anemona-worker")
    assert beat is not None and beat.detail["alerts"] == 2


async def test_poison_event_is_set_aside_without_blocking_the_rest(
    db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = Rig(db)
    monkeypatch.setattr(rig.worker._settings, "anemona_poll_seconds", 0.01)
    await rig.track("0xa", "active")
    rig.venue.queue = [trade(ago=6_000, market_symbol="yes9", condition_id="c9"), trade()]
    real = rig.worker._load_view

    async def broken(info: MarketMetadata | None, fill: Fill) -> PredictionMarketView:
        if fill.market_symbol == "yes9":
            raise ValueError("siempre falla")
        return await real(info, fill)

    rig.worker._load_view = broken
    stop = asyncio.Event()
    task = asyncio.create_task(rig.worker.run(stop))

    async def any_alert() -> bool:
        return bool(await rig.alerts())

    await until(any_alert)
    stop.set()
    await asyncio.wait_for(task, 10)
    assert [a.market_symbol for a in await rig.alerts()] == ["yes1"]
