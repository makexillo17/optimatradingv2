"""Acceso a PostgreSQL. Las escrituras son idempotentes para poder repetir cualquier lote."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import numpy as np
from sqlalchemy import func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.anemona.episode_builder import Episode
from src.anemona.scoring_engine import ScoreCard
from src.connectors.base import Fill, MarketMetadata, PriceSeries, ResolutionStatus
from src.core.clock import from_ms, to_ms, utc_now
from src.core.models import (
    EntityEpisode,
    EntityScoreSnapshot,
    ServiceHeartbeat,
    TrackedEntity,
    VenueFill,
    VenueMarket,
    VenuePriceSpan,
)

CHUNK = 1_000


def _chunks(rows: Sequence[Any], size: int = CHUNK) -> Iterable[Sequence[Any]]:
    return (rows[i : i + size] for i in range(0, len(rows), size))


def _digest(*parts: str) -> str:
    return hashlib.sha256(":".join(parts).encode()).hexdigest()


def fill_key(fill: Fill) -> str:
    return _digest(fill.venue, fill.address, fill.tx_hash, fill.market_symbol, fill.side, fill.kind)


def idempotency_key(venue: str, address: str, tx_hash: str, market_symbol: str, action: str) -> str:
    return _digest(venue, address, tx_hash, market_symbol, action)


async def add_candidates(
    session: AsyncSession, venue: str, seen: Mapping[str, tuple[int, int]]
) -> int:
    """`seen`: dirección -> (primera, última actividad) en ms. Conserva las ya registradas."""
    if not seen:
        return 0
    rows = [
        {
            "venue": venue,
            "address": address.lower(),
            "first_seen_at": from_ms(first),
            "last_activity_at": from_ms(last),
        }
        for address, (first, last) in seen.items()
    ]
    statement = insert(TrackedEntity).values(rows).on_conflict_do_nothing()
    result = await session.execute(statement.returning(TrackedEntity.entity_id))
    return len(result.all())


async def save_fills(session: AsyncSession, fills: Sequence[Fill]) -> int:
    inserted = 0
    for chunk in _chunks(fills):
        rows = [
            {
                "fill_key": fill_key(f),
                "venue": f.venue,
                "address": f.address,
                "tx_hash": f.tx_hash,
                "market_symbol": f.market_symbol,
                "condition_id": f.condition_id,
                "side": f.side,
                "kind": f.kind,
                "price": f.price,
                "size": f.size,
                "ts": from_ms(f.timestamp_ms),
            }
            for f in chunk
        ]
        statement = insert(VenueFill).values(rows).on_conflict_do_nothing()
        inserted += len((await session.execute(statement.returning(VenueFill.fill_key))).all())
    return inserted


async def load_fills(
    session: AsyncSession, venue: str, address: str, market_symbol: str | None = None
) -> list[Fill]:
    query = select(VenueFill).where(VenueFill.venue == venue, VenueFill.address == address)
    if market_symbol is not None:
        query = query.where(VenueFill.market_symbol == market_symbol)
    rows = await session.scalars(query.order_by(VenueFill.ts, VenueFill.fill_key))
    return [
        Fill(
            r.venue,
            r.address,
            r.tx_hash,
            r.market_symbol,
            r.condition_id,
            "BUY" if r.side == "BUY" else "SELL",
            r.price,
            r.size,
            to_ms(r.ts),
            "split" if r.kind == "split" else "merge" if r.kind == "merge" else "trade",
        )
        for r in rows
    ]


async def save_markets(session: AsyncSession, markets: Iterable[MarketMetadata]) -> None:
    rows = [
        {
            "condition_id": m.condition_id,
            "venue": m.venue,
            "market_id": m.market_id,
            "event_id": m.event_id,
            "question": m.question,
            "slug": m.slug,
            "event_slug": m.event_slug,
            "rules": m.rules,
            "token_ids": list(m.token_ids),
            "outcomes": list(m.outcomes),
            "tick_size": m.tick_size,
            "taker_fee_rate": m.taker_fee_rate,
            "negative_risk_group_id": m.negative_risk_group_id,
            "end_time": from_ms(m.end_time_ms) if m.end_time_ms is not None else None,
            "resolution_status": m.resolution_status,
            "payouts": list(m.payouts) if m.payouts is not None else None,
            "resolved_at": from_ms(m.resolved_at_ms) if m.resolved_at_ms is not None else None,
            "volume_usd": m.volume_usd,
            "updated_at": utc_now(),
        }
        for m in markets
    ]
    for chunk in _chunks(rows):
        statement = insert(VenueMarket).values(list(chunk))
        fresh = {k: statement.excluded[k] for k in chunk[0] if k != "condition_id"}
        await session.execute(
            statement.on_conflict_do_update(
                index_elements=[VenueMarket.condition_id],
                set_=fresh,
                # Una resolución definitiva no se degrada por una respuesta parcial posterior.
                where=(VenueMarket.resolution_status != "resolved")
                | (statement.excluded.resolution_status == "resolved"),
            )
        )


def _market(row: VenueMarket) -> MarketMetadata:
    statuses: dict[str, ResolutionStatus] = {
        "proposed": "proposed",
        "challenged": "challenged",
        "resolved": "resolved",
        "cancelled": "cancelled",
    }
    return MarketMetadata(
        venue=row.venue,
        condition_id=row.condition_id,
        market_id=row.market_id,
        event_id=row.event_id,
        question=row.question,
        slug=row.slug,
        event_slug=row.event_slug,
        rules=row.rules,
        token_ids=tuple(row.token_ids),
        outcomes=tuple(row.outcomes),
        tick_size=row.tick_size,
        taker_fee_rate=row.taker_fee_rate,
        negative_risk_group_id=row.negative_risk_group_id,
        end_time_ms=to_ms(row.end_time) if row.end_time else None,
        resolution_status=statuses.get(row.resolution_status, "unresolved"),
        payouts=tuple(row.payouts) if row.payouts else None,
        resolved_at_ms=to_ms(row.resolved_at) if row.resolved_at else None,
        volume_usd=row.volume_usd,
    )


async def load_markets(
    session: AsyncSession, condition_ids: Iterable[str]
) -> dict[str, MarketMetadata]:
    found: dict[str, MarketMetadata] = {}
    for chunk in _chunks(sorted(set(condition_ids))):
        query = select(VenueMarket).where(VenueMarket.condition_id.in_(chunk))
        found.update({r.condition_id: _market(r) for r in await session.scalars(query)})
    return found


async def save_prices(
    session: AsyncSession, market_symbol: str, series: PriceSeries, start_ms: int, end_ms: int
) -> None:
    if len(series.times_ms):
        await session.execute(
            text(
                "INSERT INTO venue_prices (market_symbol, ts, price) "
                "SELECT :symbol, t, p FROM unnest(CAST(:times AS timestamptz[]), "
                "CAST(:prices AS double precision[])) AS x(t, p) ON CONFLICT DO NOTHING"
            ),
            {
                "symbol": market_symbol,
                "times": [from_ms(t) for t in series.times_ms.tolist()],
                "prices": series.prices.tolist(),
            },
        )
    span = insert(VenuePriceSpan).values(
        market_symbol=market_symbol, start_ts=from_ms(start_ms), end_ts=from_ms(end_ms)
    )
    await session.execute(
        span.on_conflict_do_update(
            index_elements=[VenuePriceSpan.market_symbol],
            set_={
                "start_ts": func.least(VenuePriceSpan.start_ts, span.excluded.start_ts),
                "end_ts": func.greatest(VenuePriceSpan.end_ts, span.excluded.end_ts),
            },
        )
    )


async def load_price_spans(
    session: AsyncSession, symbols: Sequence[str]
) -> dict[str, tuple[int, int]]:
    spans: dict[str, tuple[int, int]] = {}
    for chunk in _chunks(symbols):
        query = select(VenuePriceSpan).where(VenuePriceSpan.market_symbol.in_(chunk))
        for row in await session.scalars(query):
            spans[row.market_symbol] = (to_ms(row.start_ts), to_ms(row.end_ts))
    return spans


async def load_prices(session: AsyncSession, symbols: Sequence[str]) -> dict[str, PriceSeries]:
    result: dict[str, PriceSeries] = {}
    for chunk in _chunks(symbols, 200):
        rows = await session.execute(
            text(
                "SELECT market_symbol, array_agg(ts ORDER BY ts), array_agg(price ORDER BY ts) "
                "FROM venue_prices WHERE market_symbol = ANY(:symbols) GROUP BY market_symbol"
            ),
            {"symbols": list(chunk)},
        )
        for symbol, times, prices in rows:
            result[symbol] = PriceSeries(
                np.array([to_ms(t) for t in times], dtype=np.int64),
                np.array(prices, dtype=np.float64),
            )
    return result


async def save_episodes(
    session: AsyncSession,
    entity_id: UUID,
    episodes: Sequence[Episode],
    promoted_at: datetime | None,
) -> None:
    def clip(value: float | None) -> float | None:
        return None if value is None else min(value, 9_999.0)

    rows = {}
    for e in episodes:
        opened = from_ms(e.opened_at_ms)
        exit_price = e.avg_exit
        # Dos episodios del mismo instrumento abiertos en el mismo segundo: se conserva el último.
        rows[(e.market_symbol, opened)] = {
            "entity_id": entity_id,
            "market_symbol": e.market_symbol,
            "direction": e.direction,
            "opened_at": opened,
            "closed_at": from_ms(e.closed_at_ms) if e.closed_at_ms is not None else None,
            "avg_entry_price": e.avg_entry,
            "avg_exit_price": exit_price,
            "notional_usd": e.cost,
            "fills_count": e.fills_count,
            "holding_seconds": e.holding_seconds,
            "realized_pnl_usd": e.realized_pnl if e.is_closed and not e.incomplete else None,
            "markout_1h": clip(e.markouts.get("1h")),
            "markout_6h": clip(e.markouts.get("6h")),
            "markout_24h": clip(e.markouts.get("24h")),
            "markout_7d": clip(e.markouts.get("7d")),
            "is_out_of_sample": promoted_at is not None and opened > promoted_at,
            "source_tx_hashes": e.tx_hashes,
        }
    for chunk in _chunks(list(rows.values())):
        statement = insert(EntityEpisode).values(list(chunk))
        keys = ("entity_id", "market_symbol", "opened_at")
        await session.execute(
            statement.on_conflict_do_update(
                constraint="uq_episode_identity",
                set_={k: statement.excluded[k] for k in chunk[0] if k not in keys},
            )
        )


async def save_score(
    session: AsyncSession,
    entity_id: UUID,
    score: ScoreCard,
    oos_episodes_n: int,
    window_days: int,
    computed_at: datetime,
) -> None:
    session.add(
        EntityScoreSnapshot(
            entity_id=entity_id,
            computed_at=computed_at,
            window_days=window_days,
            episodes_n=score.episodes_n,
            oos_episodes_n=oos_episodes_n,
            win_rate_raw=score.win_rate_raw,
            wilson_lb=score.wilson_lb,
            profit_factor=min(score.profit_factor, 999_999.0),
            timing_zscore=max(-9_999.0, min(9_999.0, score.timing_zscore)),
            top_trade_share=score.top_trade_share,
            human_cadence_score=score.human_cadence_score,
            composite_score=score.composite_score,
        )
    )


async def set_status(
    session: AsyncSession, entity_id: UUID, expected: str, target: str, at: datetime
) -> bool:
    """Transición condicionada al estado leído: evita pisar un cambio concurrente."""
    values: dict[str, Any] = {"status": target}
    if target == "probation":
        values["promoted_at"] = at
    elif target == "decayed":
        values["decayed_at"] = at
    result = await session.execute(
        update(TrackedEntity)
        .where(TrackedEntity.entity_id == entity_id, TrackedEntity.status == expected)
        .values(**values)
        .returning(TrackedEntity.entity_id)
    )
    return result.first() is not None


async def beat(
    session: AsyncSession,
    service: str,
    started_at: datetime,
    failures: int,
    detail: dict[str, Any],
) -> None:
    statement = insert(ServiceHeartbeat).values(
        service=service,
        beat_at=utc_now(),
        started_at=started_at,
        failures=min(failures, 32_000),
        detail=detail,
    )
    await session.execute(
        statement.on_conflict_do_update(
            index_elements=[ServiceHeartbeat.service],
            set_={
                k: statement.excluded[k] for k in ("beat_at", "started_at", "failures", "detail")
            },
        )
    )
