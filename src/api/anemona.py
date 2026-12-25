"""Contratos REST de Anémona para el panel web. Solo lectura."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.db import Database
from src.core.models import (
    EntityEpisode,
    EntityScoreSnapshot,
    TrackedEntity,
    VenueMarket,
    WalkForwardReport,
    WatchAlert,
)

router = APIRouter(prefix="/api/v1", tags=["anemona"])

Status = Literal["candidate", "probation", "active", "decayed", "ignored"]
Limit = Annotated[int, Query(ge=1, le=200)]


async def session(request: Request) -> AsyncIterator[AsyncSession]:
    db: Database | None = request.app.state.db
    if db is None:
        raise HTTPException(503, "Base de datos no configurada")
    async with db.sessions() as opened:
        yield opened


Session = Annotated[AsyncSession, Depends(session)]


class Row(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class ScoreOut(Row):
    computed_at: datetime
    window_days: int
    episodes_n: int
    oos_episodes_n: int
    win_rate_raw: float
    wilson_lb: float
    profit_factor: float
    timing_zscore: float
    top_trade_share: float
    human_cadence_score: float
    composite_score: float


class EntityOut(Row):
    entity_id: UUID
    venue: str
    address: str
    status: Status
    cluster_id: UUID | None
    first_seen_at: datetime
    promoted_at: datetime | None
    decayed_at: datetime | None
    last_activity_at: datetime
    latest_score: ScoreOut | None = None


class MarketRef(BaseModel):
    question: str
    outcome: str | None
    url: str


class EpisodeOut(Row):
    episode_id: UUID
    market_symbol: str
    market: MarketRef | None = None
    direction: str
    opened_at: datetime
    closed_at: datetime | None
    avg_entry_price: float
    avg_exit_price: float | None
    notional_usd: float
    fills_count: int
    holding_seconds: int | None
    realized_pnl_usd: float | None
    markout_1h: float | None
    markout_6h: float | None
    markout_24h: float | None
    markout_7d: float | None
    is_out_of_sample: bool


class AlertOut(Row):
    alert_id: UUID
    entity_id: UUID
    detected_at: datetime
    action: str
    market_symbol: str
    market: MarketRef | None = None
    direction: str
    notional_usd: float
    trigger_price: float
    optima_context: dict[str, Any]
    ai_audit: dict[str, Any]
    risk_decision: dict[str, Any]
    severity: Literal["log", "notify"]
    delivered: bool


class WalkForwardOut(BaseModel):
    generated_at: datetime
    report: dict[str, Any]


async def market_refs(db: AsyncSession, symbols: Sequence[str]) -> dict[str, MarketRef]:
    wanted = set(symbols)
    if not wanted:
        return {}
    rows = await db.scalars(select(VenueMarket).where(VenueMarket.token_ids.overlap(list(wanted))))
    refs = {}
    for row in rows:
        for i, token in enumerate(row.token_ids):
            if token in wanted:
                refs[token] = MarketRef(
                    question=row.question,
                    outcome=row.outcomes[i] if i < len(row.outcomes) else None,
                    url=f"https://polymarket.com/event/{row.event_slug or row.slug}",
                )
    return refs


async def describe_alerts(db: AsyncSession, rows: Sequence[WatchAlert]) -> list[AlertOut]:
    refs = await market_refs(db, [r.market_symbol for r in rows])
    items = [AlertOut.model_validate(r) for r in rows]
    for item in items:
        item.market = refs.get(item.market_symbol)
    return items


async def _require_entity(db: AsyncSession, entity_id: UUID) -> None:
    if await db.get(TrackedEntity, entity_id) is None:
        raise HTTPException(404, "Entidad no encontrada")


@router.get("/entities")
async def entities(
    db: Session, status: Status | None = None, venue: str | None = None, limit: Limit = 50
) -> list[EntityOut]:
    query = select(TrackedEntity).order_by(
        TrackedEntity.last_activity_at.desc(), TrackedEntity.entity_id
    )
    if status is not None:
        query = query.where(TrackedEntity.status == status)
    if venue is not None:
        query = query.where(TrackedEntity.venue == venue)
    found = [EntityOut.model_validate(e) for e in await db.scalars(query.limit(limit))]
    scores = await db.scalars(
        select(EntityScoreSnapshot)
        .where(EntityScoreSnapshot.entity_id.in_([e.entity_id for e in found]))
        .ext(distinct_on(EntityScoreSnapshot.entity_id))
        .order_by(
            EntityScoreSnapshot.entity_id,
            EntityScoreSnapshot.computed_at.desc(),
            EntityScoreSnapshot.snapshot_id.desc(),
        )
    )
    latest = {s.entity_id: ScoreOut.model_validate(s) for s in scores}
    for item in found:
        item.latest_score = latest.get(item.entity_id)
    return found


@router.get("/entities/{entity_id}/episodes")
async def episodes(db: Session, entity_id: UUID, limit: Limit = 50) -> list[EpisodeOut]:
    await _require_entity(db, entity_id)
    rows = list(
        await db.scalars(
            select(EntityEpisode)
            .where(EntityEpisode.entity_id == entity_id)
            .order_by(EntityEpisode.opened_at.desc(), EntityEpisode.episode_id)
            .limit(limit)
        )
    )
    refs = await market_refs(db, [r.market_symbol for r in rows])
    items = [EpisodeOut.model_validate(r) for r in rows]
    for item in items:
        item.market = refs.get(item.market_symbol)
    return items


@router.get("/entities/{entity_id}/scores")
async def scores(db: Session, entity_id: UUID, limit: Limit = 100) -> list[ScoreOut]:
    """Los `limit` cálculos más recientes, del más antiguo al más nuevo."""
    await _require_entity(db, entity_id)
    rows = await db.scalars(
        select(EntityScoreSnapshot)
        .where(EntityScoreSnapshot.entity_id == entity_id)
        .order_by(EntityScoreSnapshot.computed_at.desc(), EntityScoreSnapshot.snapshot_id.desc())
        .limit(limit)
    )
    return [ScoreOut.model_validate(r) for r in rows][::-1]


@router.get("/alerts/feed")
async def alerts_feed(
    db: Session, severity: Literal["log", "notify"] | None = None, limit: Limit = 50
) -> list[AlertOut]:
    query = select(WatchAlert).order_by(WatchAlert.detected_at.desc(), WatchAlert.alert_id)
    if severity is not None:
        query = query.where(WatchAlert.severity == severity)
    return await describe_alerts(db, list(await db.scalars(query.limit(limit))))


class Counts(BaseModel):
    entities: dict[str, int]
    alerts_24h: dict[str, int]


@router.get("/stats/overview")
async def overview(db: Session) -> Counts:
    by_status = await db.execute(
        select(TrackedEntity.status, func.count()).group_by(TrackedEntity.status)
    )
    by_severity = await db.execute(
        select(WatchAlert.severity, func.count())
        .where(WatchAlert.detected_at >= func.now() - func.make_interval(0, 0, 0, 1))
        .group_by(WatchAlert.severity)
    )
    return Counts(entities={k: n for k, n in by_status}, alerts_24h={k: n for k, n in by_severity})


@router.get("/stats/walk-forward")
async def walk_forward(db: Session) -> WalkForwardOut:
    row = await db.scalar(
        select(WalkForwardReport).order_by(WalkForwardReport.report_id.desc()).limit(1)
    )
    if row is None:
        raise HTTPException(404, "Todavía no hay ningún walk-forward guardado")
    return WalkForwardOut(generated_at=row.generated_at, report=row.report)
