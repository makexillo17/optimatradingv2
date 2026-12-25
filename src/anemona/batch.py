"""Lote de anemona-cron: descubre cuentas, acumula histórico, puntúa y cambia estados.

Uso: python -m src.anemona.batch
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

from sqlalchemy import func, select, text, update

from src.anemona import repository as repo
from src.anemona.bot_filters import MAX_TRADES_PER_DAY, classify, trades_per_day
from src.anemona.episode_builder import Episode, build_episodes, compute_markouts
from src.anemona.scoring_engine import score_episodes
from src.anemona.state_machine import (
    MIN_EPISODES,
    Snapshot,
    Status,
    Transition,
    next_transition,
    oos_stats,
)
from src.connectors.base import MarketMetadata, PriceSeries
from src.connectors.polymarket import PolymarketAdapter
from src.core.clock import DAY_MS, HOUR_MS, from_ms, now_ms, to_ms, utc_now
from src.core.db import Database
from src.core.http import HttpError
from src.core.logging import configure_logging, log_event, new_correlation_id
from src.core.models import TrackedEntity
from src.core.settings import Settings, get_settings

logger = logging.getLogger(__name__)

WINDOW_DAYS = 90
BACKFILL_DAYS = 180
REFERENCE_DAYS = 14  # historia previa a cada entrada, para el z-score de timing
MARKOUT_DAYS = 8
OVERLAP_MS = 2 * HOUR_MS
MAX_FILLS = 5_000
PROBE_FILLS = 1_000
BOT_RECHECK_DAYS = 30
MAX_FEED_TRADES = 10  # más operaciones grandes en unas horas delatan automatización
LOCK_ID = 7_266_301  # evita dos lotes simultáneos


@dataclass
class BatchReport:
    discovered: int = 0
    processed: int = 0
    failed: int = 0
    bots: int = 0
    transitions: int = 0


class BatchPipeline:
    def __init__(self, database: Database, adapter: PolymarketAdapter, settings: Settings) -> None:
        self._db = database
        self._api = adapter
        self._settings = settings
        self._slots = asyncio.Semaphore(6)

    async def run(self) -> BatchReport:
        report = BatchReport()
        async with self._db.engine.connect() as lock:
            taken = await lock.scalar(text("SELECT pg_try_advisory_lock(:id)"), {"id": LOCK_ID})
            await lock.commit()
            if not taken:
                log_event(logger, "batch_skipped", reason="another_run_in_progress")
                return report
            try:
                report.discovered = await self.discover()
                async with self._db.sessions() as session:
                    entities = list(
                        await session.scalars(
                            select(TrackedEntity)
                            .where(
                                TrackedEntity.venue == self._api.venue,
                                TrackedEntity.status.in_(("candidate", "probation", "active")),
                                func.coalesce(
                                    TrackedEntity.metadata_json["recheck_after_ms"].as_float(), 0
                                )
                                <= now_ms(),
                            )
                            .order_by(TrackedEntity.status.desc(), TrackedEntity.created_at.desc())
                            .limit(self._settings.anemona_max_entities_per_run)
                        )
                    )
                await asyncio.gather(*(self._guarded(e, report) for e in entities))
            finally:
                await lock.execute(text("SELECT pg_advisory_unlock(:id)"), {"id": LOCK_ID})
                await lock.commit()
        log_event(logger, "batch_finished", **asdict(report))
        return report

    async def _guarded(self, entity: TrackedEntity, report: BatchReport) -> None:
        """El fallo de una cuenta no detiene el lote."""
        async with self._slots:
            new_correlation_id()
            try:
                transition, is_bot = await self.process_entity(entity)
            except Exception as exc:
                report.failed += 1
                log_event(
                    logger,
                    "entity_failed",
                    level=logging.ERROR,
                    entity_id=str(entity.entity_id),
                    error=f"{type(exc).__name__}: {str(exc)[:200]}",
                )
                return
            report.processed += 1
            report.bots += is_bot
            report.transitions += transition is not None

    async def discover(self) -> int:
        """Cuentas con operaciones grandes recientes, primero las activas en más mercados.

        La selección ignora el resultado: elegir por beneficio pasado sesgaría el score.
        """
        fills = await self._api.fetch_recent_large_trades(
            self._settings.anemona_discovery_min_usd, 5_000
        )
        conditions: dict[str, set[str]] = defaultdict(set)
        transactions: dict[str, set[str]] = defaultdict(set)
        seen: dict[str, tuple[int, int]] = {}
        for fill in fills:
            conditions[fill.address].add(fill.condition_id)
            transactions[fill.address].add(fill.tx_hash)
            first, last = seen.get(fill.address, (fill.timestamp_ms, fill.timestamp_ms))
            seen[fill.address] = (min(first, fill.timestamp_ms), max(last, fill.timestamp_ms))
        async with self._db.sessions.begin() as session:
            known = set(
                await session.scalars(
                    select(TrackedEntity.address).where(TrackedEntity.venue == self._api.venue)
                )
            )
            ranked = sorted(
                (a for a in seen if a not in known and len(transactions[a]) <= MAX_FEED_TRADES),
                key=lambda a: (-len(conditions[a]), a),
            )
            chosen = ranked[: self._settings.anemona_max_new_candidates]
            return await repo.add_candidates(session, self._api.venue, {a: seen[a] for a in chosen})

    async def process_entity(self, entity: TrackedEntity) -> tuple[Transition | None, bool]:
        now = now_ms()
        venue, address = entity.venue, entity.address
        async with self._db.sessions() as session:
            stored = await repo.load_fills(session, venue, address)
        start = stored[-1].timestamp_ms - OVERLAP_MS if stored else now - BACKFILL_DAYS * DAY_MS
        if entity.status == "candidate" and not stored:
            # Una página basta para reconocer a un bot sin descargar todo su historial.
            probe = await self._api.fetch_historical_fills(address, start, now, PROBE_FILLS)
            if trades_per_day(probe) > MAX_TRADES_PER_DAY:
                await self._park_bot(entity, trades_per_day(probe), now)
                return None, True
        fresh = await self._api.fetch_historical_fills(address, start, now, MAX_FILLS)
        async with self._db.sessions.begin() as session:
            await repo.save_fills(session, fresh)
        async with self._db.sessions() as session:
            fills = await repo.load_fills(session, venue, address)
        if not fills:
            return None, False

        markets = await self._markets({f.condition_id for f in fills})
        episodes = build_episodes(fills, markets, now)
        recent = [f for f in fills if f.timestamp_ms >= now - WINDOW_DAYS * DAY_MS]
        verdict = classify(address, recent, episodes, self._settings.anemona_ignored_addresses)
        promoted_ms = to_ms(entity.promoted_at) if entity.promoted_at else None
        window = [
            e
            for e in episodes
            if e.closed_at_ms is not None and e.closed_at_ms >= now - WINDOW_DAYS * DAY_MS
        ]
        # Las series son la parte cara: solo se piden para cuentas que pueden avanzar.
        relevant = entity.status != "candidate" or (
            not verdict.is_bot and len(window) >= MIN_EPISODES
        )
        series: dict[str, PriceSeries] = {}
        if relevant:
            cutoff = min(now - WINDOW_DAYS * DAY_MS, promoted_ms or now)
            measured = [e for e in episodes if e.closed_at_ms is None or e.closed_at_ms >= cutoff]
            series = await self._prices(measured, now)
            for episode in measured:
                episode.markouts = compute_markouts(
                    episode,
                    series.get(episode.market_symbol, PriceSeries.empty()),
                    markets.get(episode.condition_id),
                    now,
                )
        event_of = {c: m.correlation_key for c, m in markets.items()}
        score = score_episodes(window, series, event_of)
        oos = oos_stats(episodes, promoted_ms)
        metadata = dict(entity.metadata_json or {})
        week = [f for f in fills if f.timestamp_ms >= now - 7 * DAY_MS]
        status: Status = _status(entity.status)
        transition = next_transition(
            Snapshot(
                status=status,
                score=score,
                oos=oos,
                is_bot=verdict.is_bot,
                is_infrastructure=bool(
                    {"infrastructure_address", "two_sided_arbitrage"} & set(verdict.reasons)
                ),
                promoted_at_ms=promoted_ms,
                last_activity_ms=fills[-1].timestamp_ms,
                trades_per_day=len({f.tx_hash for f in week}) / 7,
                baseline_trades_per_day=metadata.get("baseline_trades_per_day"),
            ),
            now,
        )
        moment = from_ms(now)
        async with self._db.sessions.begin() as session:
            await repo.save_episodes(session, entity.entity_id, episodes, entity.promoted_at)
            await repo.save_score(
                session, entity.entity_id, score, oos.episodes_n, WINDOW_DAYS, moment
            )
            metadata["bot_reasons"] = list(verdict.reasons)
            metadata["trades_per_day"] = round(verdict.trades_per_day, 3)
            if transition is not None:
                if transition.target == "probation":
                    metadata["baseline_trades_per_day"] = verdict.trades_per_day
                metadata["last_transition"] = {
                    "from": entity.status,
                    "to": transition.target,
                    "reason": transition.reason,
                    "at": moment.isoformat(),
                }
                changed = await repo.set_status(
                    session, entity.entity_id, entity.status, transition.target, moment
                )
                if not changed:
                    transition = None
            await session.execute(
                update(TrackedEntity)
                .where(TrackedEntity.entity_id == entity.entity_id)
                .values(metadata_json=metadata, last_activity_at=from_ms(fills[-1].timestamp_ms))
            )
        if transition is not None:
            log_event(
                logger,
                "entity_transition",
                entity_id=str(entity.entity_id),
                source=entity.status,
                target=transition.target,
                reason=transition.reason,
            )
        return transition, verdict.is_bot

    async def _park_bot(self, entity: TrackedEntity, frequency: float, now: int) -> None:
        metadata = {
            **(entity.metadata_json or {}),
            "bot_reasons": ["high_frequency"],
            "trades_per_day": round(frequency, 3),
            "recheck_after_ms": now + BOT_RECHECK_DAYS * DAY_MS,
        }
        async with self._db.sessions.begin() as session:
            await session.execute(
                update(TrackedEntity)
                .where(TrackedEntity.entity_id == entity.entity_id)
                .values(metadata_json=metadata)
            )

    async def _markets(self, condition_ids: set[str]) -> dict[str, MarketMetadata]:
        async with self._db.sessions() as session:
            known = await repo.load_markets(session, condition_ids)
        pending = [c for c in condition_ids if c not in known or known[c].payouts is None]
        if pending:
            loaded = await self._api.fetch_market_metadata(pending)
            async with self._db.sessions.begin() as session:
                await repo.save_markets(session, loaded.values())
            known.update(loaded)
        return known

    async def _prices(self, episodes: Sequence[Episode], now: int) -> dict[str, PriceSeries]:
        wanted: dict[str, tuple[int, int]] = {}
        for e in episodes:
            start = e.opened_at_ms - REFERENCE_DAYS * DAY_MS
            end = min(now, e.opened_at_ms + MARKOUT_DAYS * DAY_MS)
            low, high = wanted.get(e.market_symbol, (start, end))
            wanted[e.market_symbol] = (min(low, start), max(high, end))
        async with self._db.sessions() as session:
            spans = await repo.load_price_spans(session, list(wanted))

        async def load(symbol: str, start: int, end: int) -> None:
            have = spans.get(symbol)
            if have is not None:
                if have[0] <= start and have[1] >= end - HOUR_MS:
                    return
                # Un solo intervalo contiguo por instrumento: se amplía, no se fragmenta.
                start, end = min(start, have[0]), max(end, have[1])
            try:
                series = await self._api.fetch_market_price_series(symbol, start, end)
            except HttpError as exc:
                log_event(
                    logger,
                    "price_series_unavailable",
                    level=logging.WARNING,
                    market_symbol=symbol,
                    status=exc.status,
                )
                return
            async with self._db.sessions.begin() as session:
                await repo.save_prices(session, symbol, series, start, end)

        await asyncio.gather(*(load(s, a, b) for s, (a, b) in wanted.items()))
        async with self._db.sessions() as session:
            return await repo.load_prices(session, list(wanted))


def _status(value: str) -> Status:
    allowed: Mapping[str, Status] = {
        "candidate": "candidate",
        "probation": "probation",
        "active": "active",
        "decayed": "decayed",
        "ignored": "ignored",
    }
    return allowed[value]


async def main(interval_hours: float | None) -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    database = Database(settings)
    adapter = PolymarketAdapter()
    started = utc_now()
    failures = 0
    try:
        await adapter.log_region()
        while True:
            try:
                report = await BatchPipeline(database, adapter, settings).run()
                detail = asdict(report)
            except Exception as exc:
                if interval_hours is None:
                    raise
                failures += 1
                detail = {"error": type(exc).__name__}
                log_event(logger, "batch_failed", level=logging.ERROR, error=repr(exc)[:300])
            async with database.sessions.begin() as session:
                await repo.beat(session, "anemona-cron", started, failures, detail)
            if interval_hours is None:
                return
            await asyncio.sleep(interval_hours * 3600)
    finally:
        await adapter.aclose()
        await database.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--every-hours", type=float, default=None, help="repetir cada N horas")
    asyncio.run(main(parser.parse_args().every_hours))
