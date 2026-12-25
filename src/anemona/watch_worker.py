"""Vigilancia en tiempo real de las cuentas en cuarentena y activas. Solo alertas simuladas.

Uso: python -m src.anemona.watch_worker
"""

from __future__ import annotations

import asyncio
import logging
import signal
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import Any, Literal, Protocol
from uuid import UUID

import numpy as np
from sqlalchemy import func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.ai_auditor.schemas import AIAuditInput
from src.ai_auditor.service import AIAuditor, build_auditor, select_tier
from src.anemona import repository as repo
from src.anemona.episode_builder import DUST_USD, Action, PositionTracker, token_direction
from src.anemona.notifier import AlertMessage, Notifier
from src.anemona.scoring_engine import profit_factor
from src.connectors.base import Fill, MarketMetadata
from src.connectors.polymarket import PolymarketAdapter
from src.core.clock import DAY_MS, from_ms, now_ms, to_ms, utc_now
from src.core.db import Database
from src.core.logging import configure_logging, log_event, new_correlation_id
from src.core.models import EntityEpisode, RiskReview, TrackedEntity, VenueMarket, WatchAlert
from src.core.settings import Settings, get_settings
from src.optima_quant.context_service import (
    ContextEvaluation,
    ContextService,
    MappingSource,
    PredictionMarketView,
)
from src.optima_quant.risk_governor import PaperSignal, RiskGovernor

logger = logging.getLogger(__name__)

SERVICE = "anemona-worker"
LOCK_ID = 7_266_302  # un solo worker activo por base de datos
CONSENSUS_WINDOW = timedelta(hours=1)
REDELIVERY_WINDOW = timedelta(hours=1)
PRICE_HISTORY_MS = 14 * DAY_MS
MAX_ATTEMPTS = 3
HEARTBEAT_SECONDS = 30.0
PAPER_REQUEST_USD = 1_000.0


class ViewLoader(Protocol):
    async def __call__(self, market: MarketMetadata | None, fill: Fill) -> PredictionMarketView: ...


@dataclass(frozen=True, slots=True)
class Watched:
    entity_id: UUID
    address: str
    status: Literal["probation", "active"]
    promoted_at_ms: int | None
    actor: str
    oos: dict[str, Any]


@dataclass
class WorkerStats:
    events: int = 0
    alerts: int = 0
    duplicates: int = 0
    dust: int = 0
    failures: int = 0


@dataclass
class _State:
    entities: dict[str, Watched] = field(default_factory=dict)
    governor: RiskGovernor = field(default_factory=RiskGovernor)
    ready: bool = False


def polymarket_view_loader(adapter: PolymarketAdapter) -> ViewLoader:
    async def load(market: MarketMetadata | None, fill: Fill) -> PredictionMarketView:
        now = now_ms()
        history, books, volume = await asyncio.gather(
            adapter.fetch_market_price_series(fill.market_symbol, now - PRICE_HISTORY_MS, now),
            adapter.fetch_books([fill.market_symbol]),
            adapter.fetch_hourly_volume(fill.condition_id, now),
        )
        book = books.get(fill.market_symbol)
        times, prices = history.times_ms, history.prices
        if book is not None:
            # El venue fecha el libro en su último cambio; lo observado es vigente ahora.
            book = replace(book, timestamp_ms=now)
            if book.mid is not None:
                # La serie es horaria: sin el punto actual no se vería un salto reciente.
                times, prices = np.append(times, now), np.append(prices, book.mid)
        return PredictionMarketView(times, prices, book, volume)

    return load


class WatchWorker:
    def __init__(
        self,
        database: Database,
        adapter: PolymarketAdapter,
        auditor: AIAuditor,
        notifier: Notifier,
        settings: Settings,
        view_loader: ViewLoader | None = None,
    ) -> None:
        self._db = database
        self._adapter = adapter
        self._auditor = auditor
        self._notifier = notifier
        self._settings = settings
        self._load_view = view_loader or polymarket_view_loader(adapter)
        self._state = _State()
        self._attempts: Counter[str] = Counter()
        self._started = utc_now()
        self.stats = WorkerStats()

    # --- Ciclo de vida ----------------------------------------------------------------------

    async def run(self, stop: asyncio.Event) -> None:
        """Termina al activarse `stop`, después de completar el evento en curso."""
        async with self._db.engine.connect() as lock:
            while not await lock.scalar(text("SELECT pg_try_advisory_lock(:id)"), {"id": LOCK_ID}):
                await lock.rollback()
                log_event(logger, "worker_waiting", level=logging.WARNING, reason="lock_held")
                if await _wait(stop, 10):
                    return
            await lock.commit()
            log_event(logger, "worker_started")
            background = [
                asyncio.create_task(
                    self._every(self._settings.anemona_reload_seconds, self.reload)
                ),
                asyncio.create_task(self._every(HEARTBEAT_SECONDS, self._beat)),
            ]
            try:
                await self._consume(stop)
            finally:
                for task in background:
                    task.cancel()
                await asyncio.gather(*background, return_exceptions=True)
                with suppress(Exception):
                    await self._beat()
                with suppress(Exception):
                    await lock.execute(text("SELECT pg_advisory_unlock(:id)"), {"id": LOCK_ID})
                    await lock.commit()
                log_event(logger, "worker_stopped", **vars(self.stats))

    async def _every(self, seconds: float, job: Any) -> None:
        while True:
            try:
                await job()
            except Exception as exc:
                self.stats.failures += 1
                log_event(
                    logger,
                    "periodic_job_failed",
                    level=logging.ERROR,
                    job=job.__name__,
                    error=repr(exc)[:300],
                )
            await asyncio.sleep(seconds)

    async def _consume(self, stop: asyncio.Event) -> None:
        stopping = asyncio.create_task(stop.wait())
        try:
            while not stop.is_set():
                if not self._state.ready:
                    # Sin padrón ni estado de riesgo no se procesa nada.
                    if await _wait(stop, 0.2):
                        return
                    continue
                stream = self._adapter.stream_entity_events(lambda: self._state.entities.keys())
                try:
                    while True:
                        following = asyncio.ensure_future(anext(stream))
                        await asyncio.wait(
                            {following, stopping}, return_when=asyncio.FIRST_COMPLETED
                        )
                        if stop.is_set() and not following.done():
                            following.cancel()
                            with suppress(asyncio.CancelledError):
                                await following
                            return
                        if not await self._attempt(following.result()):
                            break  # reabre el flujo: vuelve a leer la última hora
                except StopAsyncIteration:
                    return
                except Exception as exc:
                    self.stats.failures += 1
                    log_event(logger, "stream_failed", level=logging.ERROR, error=repr(exc)[:300])
                finally:
                    await stream.aclose()
                await _wait(stop, min(30.0, self._settings.anemona_poll_seconds))
        finally:
            stopping.cancel()

    async def _attempt(self, fill: Fill) -> bool:
        """Falso si hay que releer. Un evento que falla siempre se aparta tras tres intentos."""
        key = repo.fill_key(fill)
        if self._attempts[key] >= MAX_ATTEMPTS:
            return True
        try:
            await self.handle(fill)
        except Exception as exc:
            self._attempts[key] += 1
            self.stats.failures += 1
            log_event(
                logger,
                "event_failed" if self._attempts[key] < MAX_ATTEMPTS else "event_abandoned",
                level=logging.ERROR,
                tx_hash=fill.tx_hash,
                attempt=self._attempts[key],
                error=repr(exc)[:300],
            )
            return False
        self._attempts.pop(key, None)
        return True

    async def _beat(self) -> None:
        polled = self._adapter.last_poll_ms
        detail = {**vars(self.stats), "entities": len(self._state.entities), "last_poll_ms": polled}
        async with self._db.sessions.begin() as session:
            await repo.beat(session, SERVICE, self._started, self.stats.failures, detail)

    # --- Padrón y riesgo --------------------------------------------------------------------

    async def reload(self) -> None:
        """Relee el padrón y reconstruye el drawdown simulado a partir de los episodios OOS."""
        async with self._db.sessions() as session:
            entities = list(
                await session.scalars(
                    select(TrackedEntity).where(
                        TrackedEntity.venue == self._adapter.venue,
                        TrackedEntity.status.in_(("probation", "active")),
                    )
                )
            )
            episodes = list(
                await session.scalars(
                    select(EntityEpisode)
                    .where(
                        EntityEpisode.entity_id.in_([e.entity_id for e in entities]),
                        EntityEpisode.is_out_of_sample,
                        EntityEpisode.realized_pnl_usd.is_not(None),
                    )
                    .order_by(EntityEpisode.closed_at, EntityEpisode.episode_id)
                )
            )
            reviews: dict[str, Any] = {
                cohort: at
                for cohort, at in await session.execute(
                    select(RiskReview.cohort, func.max(RiskReview.reviewed_at)).group_by(
                        RiskReview.cohort
                    )
                )
            }
        cohort_of = {e.entity_id: f"{e.venue}:{e.status}" for e in entities}
        governor = RiskGovernor(self._settings.anemona_cohort_capital_usd)
        by_entity: dict[UUID, list[EntityEpisode]] = {}
        for episode in episodes:
            by_entity.setdefault(episode.entity_id, []).append(episode)
            cohort = cohort_of[episode.entity_id]
            reviewed = reviews.get(cohort)
            if reviewed is not None and episode.closed_at and episode.closed_at <= reviewed:
                continue
            size = governor.paper_notional(cohort, PAPER_REQUEST_USD)
            governor.record_pnl(
                cohort, size * (episode.realized_pnl_usd or 0.0) / episode.notional_usd
            )
        watched: dict[str, Watched] = {}
        for e in entities:
            watched[e.address] = Watched(
                e.entity_id,
                e.address,
                "active" if e.status == "active" else "probation",
                to_ms(e.promoted_at) if e.promoted_at else None,
                str(e.cluster_id or e.entity_id),
                _oos_summary(by_entity.get(e.entity_id, [])),
            )
        self._state = _State(watched, governor, True)
        log_event(logger, "roster_reloaded", entities=len(watched))
        await self.redeliver()

    # --- Procesamiento de un evento ---------------------------------------------------------

    async def handle(self, fill: Fill) -> UUID | None:
        """Devuelve el ID de la alerta nueva, o None si no correspondía emitirla."""
        entity = self._state.entities.get(fill.address)
        if entity is None:
            return None
        new_correlation_id()
        self.stats.events += 1
        market = await self._market(fill.condition_id)
        async with self._db.sessions() as session:
            action = await self._classify(session, fill, market)
            key = (
                repo.idempotency_key(
                    fill.venue, fill.address, fill.tx_hash, fill.market_symbol, action
                )
                if action
                else ""
            )
            known = select(WatchAlert.alert_id).where(WatchAlert.idempotency_key == key)
            if action and await session.scalar(known) is not None:
                self.stats.duplicates += 1
                return None
        if action is None or fill.notional_usd < DUST_USD:
            # Se guarda para que el inventario FIFO siga cuadrando, pero no genera alerta.
            self.stats.dust += 1
            async with self._db.sessions.begin() as session:
                await repo.save_fills(session, [fill])
            return None

        now = now_ms()
        direction: Literal["long", "short"] = "long" if fill.side == "BUY" else "short"
        view = await self._load_view(market, fill)
        context = ContextService(MappingSource({fill.market_symbol: view})).evaluate_context(
            fill.market_symbol, max(now, now_ms()), direction
        )
        opening = action in ("open", "add")
        audit = await self._audit(entity, fill, market, context, now) if opening else SKIPPED
        cohort = f"{fill.venue}:{entity.status}"
        signal_ = PaperSignal(
            actor=entity.actor,
            cohort=cohort,
            correlation_key=market.correlation_key if market else fill.condition_id,
            outcome=fill.market_symbol,
            side=direction,
            notional_usd=min(PAPER_REQUEST_USD, fill.notional_usd),
            timestamp_ms=now,
        )
        position = token_direction(market, fill.market_symbol)
        event = {
            "tx_hash": fill.tx_hash,
            "traded_at": from_ms(fill.timestamp_ms).isoformat(),
            "detection_latency_ms": now - fill.timestamp_ms,
            "is_out_of_sample": entity.promoted_at_ms is not None
            and fill.timestamp_ms > entity.promoted_at_ms,
        }
        async with self._db.sessions.begin() as session:
            decision = await self._decide(
                session, signal_, opening, context.environment_allows_entry
            )
            notify = entity.status == "active" and decision["notify"]
            await repo.save_fills(session, [fill])
            inserted = await session.execute(
                insert(WatchAlert)
                .values(
                    idempotency_key=key,
                    entity_id=entity.entity_id,
                    detected_at=utc_now(),
                    action=action,
                    market_symbol=fill.market_symbol,
                    direction=position,
                    notional_usd=fill.notional_usd,
                    trigger_price=fill.price,
                    optima_context={**context.model_dump(mode="json"), "event": event},
                    ai_audit=audit,
                    risk_decision=decision,
                    severity="notify" if notify else "log",
                )
                .on_conflict_do_nothing(index_elements=[WatchAlert.idempotency_key])
                .returning(WatchAlert.alert_id)
            )
            alert_id = inserted.scalar_one_or_none()
        if alert_id is None:
            self.stats.duplicates += 1
            return None
        self.stats.alerts += 1
        log_event(
            logger,
            "alert_created",
            latency_ms=now_ms() - now,
            alert_id=str(alert_id),
            action=action,
            severity="notify" if notify else "log",
        )
        if notify and self._notifier.enabled:
            await self.deliver(alert_id)
        return alert_id

    async def _market(self, condition_id: str) -> MarketMetadata | None:
        async with self._db.sessions() as session:
            market = (await repo.load_markets(session, [condition_id])).get(condition_id)
        if market is None:
            loaded = await self._adapter.fetch_market_metadata([condition_id])
            market = loaded.get(condition_id)
            if market is not None:
                async with self._db.sessions.begin() as session:
                    await repo.save_markets(session, [market])
        return market

    async def _classify(
        self, session: AsyncSession, fill: Fill, market: MarketMetadata | None
    ) -> Action | None:
        """Acción según las ejecuciones anteriores. Es determinista al reprocesar el evento."""
        tracker = PositionTracker(token_direction(market, fill.market_symbol))
        for past in await repo.load_fills(session, fill.venue, fill.address, fill.market_symbol):
            if past.timestamp_ms < fill.timestamp_ms or (
                past.timestamp_ms == fill.timestamp_ms and past.tx_hash < fill.tx_hash
            ):
                tracker.apply(past)
        return tracker.apply(fill)

    async def _audit(
        self,
        entity: Watched,
        fill: Fill,
        market: MarketMetadata | None,
        context: ContextEvaluation,
        now: int,
    ) -> dict[str, Any]:
        tier = select_tier(
            entity.status,
            context.environment_allows_entry,
            fill.notional_usd,
            self._settings.ai_min_notional_usd,
        )
        outcome = _outcome(market, fill.market_symbol)
        result = await self._auditor.audit(
            AIAuditInput(
                venue=fill.venue,
                market_symbol=f"{market.question if market else fill.market_symbol} [{outcome}]",
                direction="long",
                notional_usd=round(fill.notional_usd, 2),
                optima_regime=context.regime.regime_type,
                kalman_deviation_zscore=round(context.regime.kalman_deviation_zscore, 3),
                resolution_rules=market.rules if market else "",
            ),
            tier,
            now,
        )
        return result.model_dump(mode="json")

    async def _decide(
        self, session: AsyncSession, item: PaperSignal, opening: bool, allowed: bool
    ) -> dict[str, Any]:
        """Consolida con las alertas recientes de la misma tesis sin sumar su nocional."""
        governor = self._state.governor
        base = {
            "cohort": item.cohort,
            "state": governor.state(item.cohort),
            "drawdown": round(governor.drawdown(item.cohort), 4),
            "actor": item.actor,
            "correlation_key": item.correlation_key,
            "requested_usd": item.notional_usd,
        }
        if not opening:
            return {**base, "conviction": "exit", "authorized_usd": 0.0, "notify": True}
        rows = await session.execute(
            select(
                WatchAlert.risk_decision,
                WatchAlert.detected_at,
                WatchAlert.market_symbol,
                WatchAlert.optima_context["environment_allows_entry"].as_boolean(),
            ).where(
                WatchAlert.detected_at >= utc_now() - CONSENSUS_WINDOW,
                WatchAlert.risk_decision["correlation_key"].astext == item.correlation_key,
                WatchAlert.action.in_(("open", "add")),
            )
        )
        earlier = [
            (
                PaperSignal(
                    d["actor"],
                    d["cohort"],
                    d["correlation_key"],
                    symbol,
                    item.side,
                    d["requested_usd"],
                    to_ms(at),
                ),
                float(d["authorized_usd"]),
            )
            for d, at, symbol, entry_allowed in rows
            if entry_allowed or not allowed
        ]
        if base["state"] == "paused":
            return {**base, "conviction": "paused", "authorized_usd": 0.0, "notify": False}
        # El consenso exige la misma tesis; el nocional se comparte entre todo el evento.
        related = [s for s, _ in earlier if s.outcome == item.outcome]
        if not allowed:
            # Con el entorno en contra no se simula entrada; solo se avisa la primera vez.
            return {**base, "conviction": "blocked", "authorized_usd": 0.0, "notify": not related}
        [alert] = governor.consolidate(
            [*related, item], window_ms=int(CONSENSUS_WINDOW.total_seconds() * 1000) + 60_000
        )
        previous = {s.actor for s in related if governor.state(s.cohort) != "paused"}
        # Solo avisan la primera señal de la tesis y la que la convierte en consenso.
        fresh = not previous or (alert.conviction == "high" and len(previous) == 1)
        return {
            **base,
            "conviction": alert.conviction,
            "actors": len(alert.actors),
            "authorized_usd": round(max(0.0, alert.notional_usd - sum(a for _, a in earlier)), 2),
            "notify": fresh,
        }

    # --- Entrega ----------------------------------------------------------------------------

    async def deliver(self, alert_id: UUID) -> bool:
        async with self._db.sessions() as session:
            alert = await session.get_one(WatchAlert, alert_id)
            address = await session.scalar(
                select(TrackedEntity.address).where(TrackedEntity.entity_id == alert.entity_id)
            )
            row = await session.scalar(
                select(VenueMarket).where(VenueMarket.token_ids.contains([alert.market_symbol]))
            )
        entity = self._state.entities.get(address or "")
        path = (row.event_slug or row.slug) if row else ""
        outcome = alert.direction.upper()
        if row and alert.market_symbol in row.token_ids:
            outcome = row.outcomes[row.token_ids.index(alert.market_symbol)]
        message = AlertMessage(
            alert_id=str(alert_id),
            question=row.question if row else alert.market_symbol,
            outcome=outcome,
            url=f"https://polymarket.com/event/{path}" if path else "https://polymarket.com",
            action=alert.action,
            notional_usd=alert.notional_usd,
            price=alert.trigger_price,
            context=alert.optima_context,
            ai_audit=alert.ai_audit,
            risk=alert.risk_decision,
            oos=entity.oos if entity else {},
        )
        if not await self._notifier.send(message):
            return False
        async with self._db.sessions.begin() as session:
            await session.execute(
                update(WatchAlert)
                .where(WatchAlert.alert_id == alert_id)
                .values(delivered=True, delivered_at=utc_now())
            )
        return True

    async def redeliver(self) -> None:
        """Reintenta avisos recientes que ningún canal aceptó."""
        if not self._notifier.enabled:
            return
        now = utc_now()
        async with self._db.sessions() as session:
            pending = list(
                await session.scalars(
                    select(WatchAlert.alert_id).where(
                        WatchAlert.severity == "notify",
                        WatchAlert.delivered.is_(False),
                        WatchAlert.detected_at >= now - REDELIVERY_WINDOW,
                        # Margen para no competir con la primera entrega.
                        WatchAlert.detected_at <= now - timedelta(minutes=1),
                    )
                )
            )
        for alert_id in pending:
            await self.deliver(alert_id)


SKIPPED: dict[str, Any] = {"status": "skipped", "reason": "exit_event"}


def _outcome(market: MarketMetadata | None, token_id: str) -> str:
    if market is None or token_id not in market.token_ids:
        return "?"
    index = market.token_ids.index(token_id)
    return market.outcomes[index] if index < len(market.outcomes) else "?"


def _oos_summary(episodes: list[EntityEpisode]) -> dict[str, Any]:
    pnls = [e.realized_pnl_usd or 0.0 for e in episodes]
    markouts = [e.markout_24h for e in episodes if e.markout_24h is not None]
    return {
        "episodes_n": len(pnls),
        "profit_factor": profit_factor(pnls) if pnls else None,
        "mean_markout_24h": sum(markouts) / len(markouts) if markouts else None,
    }


async def _wait(stop: asyncio.Event, seconds: float) -> bool:
    with suppress(TimeoutError):
        await asyncio.wait_for(stop.wait(), seconds)
    return stop.is_set()


def install_signal_handlers(stop: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for name in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(name, stop.set)
        except NotImplementedError:  # Windows
            signal.signal(name, lambda *_: loop.call_soon_threadsafe(stop.set))


async def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    database = Database(settings)
    adapter = PolymarketAdapter(poll_seconds=settings.anemona_poll_seconds)
    notifier = Notifier(settings)
    stop = asyncio.Event()
    install_signal_handlers(stop)
    try:
        await adapter.log_region()
        auditor = await build_auditor(settings, database)
        await WatchWorker(database, adapter, auditor, notifier, settings).run(stop)
    finally:
        await notifier.aclose()
        await adapter.aclose()
        await database.dispose()


if __name__ == "__main__":
    asyncio.run(main())
