"""Contratos REST y difusión de alertas contra PostgreSQL."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import datetime, timedelta
from typing import Any
from uuid import uuid4

import httpx
import pytest

from src.anemona import repository as repo
from src.api.alerts_ws import AlertHub
from src.api.app import create_app
from src.core.clock import utc_now
from src.core.db import Database
from src.core.models import (
    EntityEpisode,
    EntityScoreSnapshot,
    ServiceHeartbeat,
    TrackedEntity,
    WalkForwardReport,
    WatchAlert,
)
from src.core.settings import Settings
from tests.fixtures.radar import market

pytestmark = pytest.mark.postgres


@pytest.fixture
async def client(db: Database) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(Settings(_env_file=None))  # type: ignore[call-arg]
    app.state.db = db
    transport = httpx.ASGITransport(app)
    async with httpx.AsyncClient(transport=transport, base_url="http://api") as http:
        yield http


async def add(db: Database, *rows: Any) -> None:
    async with db.sessions.begin() as session:
        session.add_all(rows)


async def entity(db: Database, address: str = "0xa", status: str = "active") -> TrackedEntity:
    now = utc_now()
    item = TrackedEntity(
        venue="polymarket",
        address=address,
        status=status,
        first_seen_at=now,
        last_activity_at=now,
    )
    await add(db, item)
    return item


def alert(owner: TrackedEntity, severity: str = "notify", at: datetime | None = None) -> WatchAlert:
    return WatchAlert(
        idempotency_key=uuid4().hex,
        entity_id=owner.entity_id,
        detected_at=at or utc_now(),
        action="open",
        market_symbol="yes1",
        direction="yes",
        notional_usd=100,
        trigger_price=0.4,
        optima_context={"environment_allows_entry": True},
        ai_audit={},
        risk_decision={"state": "normal"},
        severity=severity,
    )


def snapshot(owner: TrackedEntity, score: float, minutes: int) -> EntityScoreSnapshot:
    return EntityScoreSnapshot(
        entity_id=owner.entity_id,
        computed_at=utc_now() + timedelta(minutes=minutes),
        episodes_n=9,
        win_rate_raw=0.8,
        wilson_lb=0.55,
        profit_factor=2,
        timing_zscore=1,
        top_trade_share=0.2,
        human_cadence_score=0.5,
        composite_score=score,
    )


async def test_entities_are_filtered_and_carry_their_latest_score(
    db: Database, client: httpx.AsyncClient
) -> None:
    owner = await entity(db)
    await entity(db, "0xb", "candidate")
    await add(db, snapshot(owner, 0.7, -5), snapshot(owner, 0.8, 0))
    query = "/api/v1/entities?status=active&venue=polymarket&limit=50"
    [item] = (await client.get(query)).json()
    assert (item["address"], item["latest_score"]["composite_score"]) == ("0xa", 0.8)
    assert len((await client.get("/api/v1/entities")).json()) == 2
    assert (await client.get("/api/v1/entities?venue=otro")).json() == []
    history = (await client.get(f"/api/v1/entities/{owner.entity_id}/scores")).json()
    assert [s["composite_score"] for s in history] == [0.7, 0.8]


async def test_episodes_and_alerts_describe_the_market(
    db: Database, client: httpx.AsyncClient
) -> None:
    owner = await entity(db)
    now = utc_now()
    await add(
        db,
        EntityEpisode(
            entity_id=owner.entity_id,
            market_symbol="no1",
            direction="no",
            opened_at=now,
            avg_entry_price=0.4,
            notional_usd=100,
            markout_24h=0.1,
        ),
        alert(owner),
        alert(owner, "log", now - timedelta(days=2)),
    )
    async with db.sessions.begin() as session:
        await repo.save_markets(session, [market("1")])
    [episode] = (await client.get(f"/api/v1/entities/{owner.entity_id}/episodes")).json()
    assert episode["market"]["outcome"] == "No" and episode["closed_at"] is None
    [item] = (await client.get("/api/v1/alerts/feed?severity=notify&limit=50")).json()
    assert item["market"] == {
        "question": "¿Ocurrirá 1?",
        "outcome": "Yes",
        "url": "https://polymarket.com/event/ev1",
    }
    assert len((await client.get("/api/v1/alerts/feed")).json()) == 2
    counts = (await client.get("/api/v1/stats/overview")).json()
    assert counts == {"entities": {"active": 1}, "alerts_24h": {"notify": 1}}


async def test_invalid_requests_are_rejected(client: httpx.AsyncClient) -> None:
    missing = uuid4()
    for path, code in {
        "/api/v1/entities?status=otro": 422,
        "/api/v1/entities?limit=5000": 422,
        "/api/v1/alerts/feed?severity=x": 422,
        f"/api/v1/entities/{missing}/episodes": 404,
        f"/api/v1/entities/{missing}/scores": 404,
        "/api/v1/entities/no-es-uuid/scores": 422,
        "/api/v1/stats/walk-forward": 404,
    }.items():
        assert (await client.get(path)).status_code == code, path


async def test_latest_walk_forward_is_served(db: Database, client: httpx.AsyncClient) -> None:
    await add(db, WalkForwardReport(report={"n": 1}))
    await add(db, WalkForwardReport(report={"n": 2}))
    assert (await client.get("/api/v1/stats/walk-forward")).json()["report"] == {"n": 2}


async def test_readiness_reports_a_silent_worker(db: Database, client: httpx.AsyncClient) -> None:
    body = (await client.get("/api/v1/ready")).json()
    assert body["status"] == "ready" and body["services"]["anemona-worker"] == "unknown"
    old = utc_now() - timedelta(minutes=10)
    await add(db, ServiceHeartbeat(service="anemona-worker", beat_at=old, started_at=old))
    reply = await client.get("/api/v1/ready")
    assert reply.status_code == 200
    assert (reply.json()["status"], reply.json()["services"]["anemona-worker"]) == (
        "degraded",
        "stale",
    )


async def test_hub_delivers_each_new_alert_once_to_every_client(db: Database) -> None:
    owner = await entity(db)
    await add(db, alert(owner, at=utc_now() - timedelta(seconds=5)))  # anterior a la conexión
    hub = AlertHub(db, poll_seconds=0.02)
    queues = [hub.join(), hub.join()]
    await asyncio.sleep(0.05)
    first = alert(owner, at=utc_now())
    late = alert(owner, "log", at=utc_now() + timedelta(seconds=1))
    await add(db, late)
    await asyncio.sleep(0.1)
    await add(db, first)  # confirmada después, con fecha anterior
    await asyncio.sleep(0.2)
    for queue in queues:
        assert queue is not None
        received = [queue.get_nowait()["data"]["alert_id"] for _ in range(queue.qsize())]
        assert received == [str(late.alert_id), str(first.alert_id)]
        await hub.leave(queue)
    assert hub._task is None
