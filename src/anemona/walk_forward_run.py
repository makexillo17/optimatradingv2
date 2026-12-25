"""Descarga causal de datos y ejecución del walk-forward. Ver src/anemona/walk_forward.py."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import pickle
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Iterable, Sequence
from functools import partial
from pathlib import Path
from random import Random
from typing import Any, TypeVar

from src.anemona.bot_filters import MAX_TRADES_PER_DAY, classify, trades_per_day
from src.anemona.episode_builder import Episode, build_episodes, compute_markouts
from src.anemona.scoring_engine import score_episodes
from src.anemona.state_machine import (
    MIN_EPISODES,
    PROMOTE_PROFIT_FACTOR,
    PROMOTE_WILSON,
    Snapshot,
    next_transition,
    oos_stats,
)
from src.anemona.walk_forward import (
    LATENCIES_S,
    MAX_WAIT_MS,
    OOS_DAYS,
    PRIMARY_LATENCY_S,
    Fold,
    Signal,
    Tape,
    evaluate,
    make_folds,
)
from src.anemona.walk_forward_report import render_markdown, verdict
from src.connectors.base import Fill, MarketMetadata, PriceSeries
from src.connectors.polymarket import PolymarketAdapter
from src.core.clock import DAY_MS, HOUR_MS, from_ms, now_ms
from src.core.db import Database
from src.core.http import HttpError
from src.core.logging import configure_logging, log_event
from src.core.models import WalkForwardReport
from src.core.settings import get_settings

logger = logging.getLogger("src.anemona.walk_forward")
T = TypeVar("T")

SEED = 20261225
SETTLE_DAYS = 14  # margen tras la última ventana para que cierren posiciones
SAMPLE_MIN_USD = 500.0
SAMPLE_PRICE_RANGE = (0.05, 0.95)
MIN_MARKET_VOLUME_USD = 50_000.0
PROBE_ROWS = 1_000
MAX_ROWS = 5_000
TAPE_MIN_USD = 50.0
TAPE_MAX_PAGES = 25
REFERENCE_DAYS = 14
MARKOUT_DAYS = 8


class DiskCache:
    """Resultados de la API ya descargados. Solo lee archivos que escribió este mismo script."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    async def get(self, key: str, load: Callable[[], Awaitable[T]]) -> T:
        path = self._folder / f"{hashlib.sha256(key.encode()).hexdigest()}.pkl"
        if path.exists():
            cached: T = pickle.loads(path.read_bytes())  # noqa: S301 - carpeta del usuario
            return cached
        value = await load()
        unfinished = path.with_suffix(".tmp")
        unfinished.write_bytes(pickle.dumps(value))
        unfinished.replace(path)
        return value


async def bounded(jobs: Iterable[Callable[[], Awaitable[T]]], limit: int = 24) -> list[T]:
    slots = asyncio.Semaphore(limit)

    async def one(job: Callable[[], Awaitable[T]]) -> T:
        async with slots:
            return await job()

    return list(await asyncio.gather(*(one(j) for j in jobs)))


class Loader:
    def __init__(self, api: PolymarketAdapter, cache: DiskCache, as_of_ms: int) -> None:
        self._api = api
        self._cache = cache
        self._as_of = as_of_ms
        self.markets: dict[str, MarketMetadata] = {}
        self.errors: Counter[str] = Counter()

    async def universe(self, fold: Fold, markets: int, accounts: int) -> list[str]:
        """Muestra aleatoria de quienes operaron en mercados resueltos durante el descubrimiento.

        No se parte de la clasificación actual de ganadores: ya contiene el resultado posterior.
        """
        listed = await self._cache.get(
            f"markets:{fold}:{markets}",
            lambda: self._api.fetch_resolved_markets(
                fold.discovery_start_ms, fold.split_ms, MIN_MARKET_VOLUME_USD, markets
            ),
        )
        known = [m for m in listed if m.resolved_at_ms and m.resolved_at_ms <= fold.split_ms]
        trades = await bounded([partial(self._sample, m.condition_id) for m in known])
        low, high = SAMPLE_PRICE_RANGE
        found = {
            f.address
            for group in trades
            for f in group
            if low <= f.price <= high and fold.discovery_start_ms <= f.timestamp_ms < fold.split_ms
        }
        ordered = sorted(found)
        Random(SEED + fold.index).shuffle(ordered)
        return ordered[:accounts]

    async def _sample(self, condition: str) -> list[Fill]:
        return await self._cache.get(
            f"sample:{condition}:{SAMPLE_MIN_USD}",
            lambda: self._api.fetch_market_trades(condition, SAMPLE_MIN_USD, 1_000),
        )

    async def fills(self, address: str, start: int, end: int) -> list[Fill] | None:
        """None si es de alta frecuencia: su historial completo no aporta nada."""

        async def load() -> list[Fill] | None:
            probe = await self._api.fetch_historical_fills(address, start, end, PROBE_ROWS)
            if len(probe) >= 50 and trades_per_day(probe) > MAX_TRADES_PER_DAY:
                return None
            if len(probe) < PROBE_ROWS // 2:
                return probe
            return await self._api.fetch_historical_fills(address, start, end, MAX_ROWS)

        try:
            return await self._cache.get(f"fills:{address}:{start}:{end}", load)
        except HttpError:
            self.errors["fills"] += 1
            return None

    async def load_markets(self, conditions: Iterable[str]) -> None:
        missing = sorted(set(conditions) - self.markets.keys())
        for i in range(0, len(missing), 1_000):
            part = missing[i : i + 1_000]
            digest = hashlib.sha256(",".join(part).encode()).hexdigest()
            self.markets.update(
                await self._cache.get(
                    f"meta:{digest}", partial(self._api.fetch_market_metadata, part)
                )
            )

    async def prices(self, token: str, start: int, end: int) -> PriceSeries:
        try:
            return await self._cache.get(
                f"prices:{token}:{start}:{end}",
                lambda: self._api.fetch_market_price_series(token, start, end),
            )
        except HttpError:
            self.errors["prices"] += 1
            return PriceSeries.empty()

    async def tape(self, condition: str, since: int) -> tuple[list[Fill], int | None]:
        try:
            return await self._cache.get(
                f"tape:{condition}:{since}:{TAPE_MIN_USD}:{TAPE_MAX_PAGES}",
                lambda: self._api.fetch_tape(condition, since, TAPE_MIN_USD, TAPE_MAX_PAGES),
            )
        except HttpError:
            self.errors["tape"] += 1
            return [], None

    # --- Selección ---------------------------------------------------------------------------

    async def select(self, fold: Fold, accounts: Sequence[str]) -> tuple[list[str], list[str], int]:
        """(seleccionadas, grupo de control, cuentas medibles), con lo conocido en el corte."""
        start, split = fold.discovery_start_ms, fold.split_ms
        histories = dict(
            zip(
                accounts,
                await bounded([partial(self.fills, a, start, split) for a in accounts]),
                strict=True,
            )
        )
        usable = {a: f for a, f in histories.items() if f}
        await self.load_markets({f.condition_id for fills in usable.values() for f in fills})
        eligible: dict[str, tuple[list[Fill], list[Episode]]] = {}
        for address, fills in usable.items():
            episodes = build_episodes(fills, self.markets, split)
            closed = [e for e in episodes if e.is_closed and not e.incomplete]
            if len(closed) >= MIN_EPISODES and not classify(address, fills, episodes).is_bot:
                eligible[address] = (fills, episodes)

        async def passes(address: str) -> bool:
            fills, episodes = eligible[address]
            event_of = {
                c: self.markets[c].correlation_key
                for c in {e.condition_id for e in episodes}
                if c in self.markets
            }
            # Requisitos necesarios que no dependen de precios: evitan descargas inútiles.
            quick = score_episodes(episodes, {}, event_of)
            if quick.wilson_lb < PROMOTE_WILSON or quick.profit_factor < PROMOTE_PROFIT_FACTOR:
                return False
            spans: dict[str, tuple[int, int]] = {}
            for e in episodes:
                low = e.opened_at_ms - REFERENCE_DAYS * DAY_MS
                high = min(split, e.opened_at_ms + MARKOUT_DAYS * DAY_MS)
                first, last = spans.get(e.market_symbol, (low, high))
                spans[e.market_symbol] = (min(first, low), max(last, high))
            loaded = await asyncio.gather(*(self.prices(t, *span) for t, span in spans.items()))
            series = dict(zip(spans, loaded, strict=True))
            for e in episodes:
                e.markouts = compute_markouts(
                    e, series[e.market_symbol], self.markets.get(e.condition_id), split
                )
            step = next_transition(
                Snapshot(
                    status="candidate",
                    score=score_episodes(episodes, series, event_of),
                    oos=oos_stats([], None),
                    is_bot=False,
                    is_infrastructure=False,
                    promoted_at_ms=None,
                    last_activity_ms=fills[-1].timestamp_ms,
                    trades_per_day=trades_per_day(fills),
                    baseline_trades_per_day=None,
                ),
                split,
            )
            return step is not None and step.target == "probation"

        names = sorted(eligible)
        verdicts = await bounded([partial(passes, a) for a in names], 16)
        chosen = [a for a, ok in zip(names, verdicts, strict=True) if ok]
        rest = [a for a, ok in zip(names, verdicts, strict=True) if not ok]
        Random(SEED + 100 + fold.index).shuffle(rest)
        return chosen, sorted(rest[: len(chosen)]), len(eligible)

    async def signals(self, fold: Fold, accounts: Sequence[str]) -> list[Signal]:
        """Aperturas de la ventana OOS con el cierre posterior que hizo cada cuenta."""
        histories = await bounded(
            [partial(self.fills, a, fold.split_ms, self._as_of) for a in accounts]
        )
        await self.load_markets({f.condition_id for fills in histories for f in fills or []})
        result = []
        for address, fills in zip(accounts, histories, strict=True):
            opened_before = {
                f.market_symbol
                for f in await self.fills(address, fold.discovery_start_ms, fold.split_ms) or []
            }
            by_split = {(f.market_symbol, f.timestamp_ms) for f in fills or [] if f.kind == "split"}
            for e in build_episodes(fills or [], self.markets, self._as_of):
                market = self.markets.get(e.condition_id)
                if (
                    market is None
                    or not fold.split_ms < e.opened_at_ms <= fold.oos_end_ms
                    # Con posición previa, esta compra sería una ampliación, no una apertura.
                    or e.market_symbol in opened_before
                    # Un split emite los dos resultados: no expresa ninguna dirección.
                    or (e.market_symbol, e.opened_at_ms) in by_split
                    or e.market_symbol not in market.token_ids
                ):
                    continue
                actor = hashlib.sha256(address.encode()).hexdigest()[:12]
                result.append(Signal(fold.index, actor, e, market))
        return result

    async def tapes(self, signals: Sequence[Signal]) -> dict[str, Tape]:
        first: dict[str, int] = {}
        tokens: dict[str, set[str]] = defaultdict(set)
        for s in signals:
            condition = s.market.condition_id
            tokens[condition].add(s.token)
            since = s.episode.opened_at_ms - DAY_MS
            first[condition] = min(first.get(condition, since), since)
        names = sorted(first)
        loaded = await bounded([partial(self.tape, c, first[c]) for c in names])
        return {
            token: Tape.build(trades, token, covered)
            for condition, (trades, covered) in zip(names, loaded, strict=True)
            if covered is not None and trades
            for token in tokens[condition]
        }


def write_report(report: dict[str, Any], out: Path) -> str:
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    (out / "walk_forward.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    markdown = render_markdown(report)
    (out / "WALK_FORWARD_REPORT.md").write_text(markdown, encoding="utf-8", newline="\n")
    return text


async def run(args: argparse.Namespace) -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    # Corte fijo por día: repetir el mismo día reutiliza las descargas.
    as_of = now_ms() // DAY_MS * DAY_MS
    folds = make_folds(as_of - SETTLE_DAYS * DAY_MS, args.folds)
    api = PolymarketAdapter()
    cache = DiskCache(Path.home() / ".cache" / "optima_walk_forward" / str(as_of))
    loader = Loader(api, cache, as_of)
    signals: list[Signal] = []
    control: list[Signal] = []
    selection = []
    try:
        for fold in folds:
            accounts = await loader.universe(fold, args.markets, args.accounts)
            chosen, rest, eligible = await loader.select(fold, accounts)
            mine = await loader.signals(fold, chosen)
            other = await loader.signals(fold, rest)
            signals += mine
            control += other
            row: dict[str, Any] = {
                "fold": fold.index,
                "sampled": len(accounts),
                "eligible": eligible,
                "selected": len(chosen),
                "signals": len(mine),
                "control_signals": len(other),
            }
            selection.append(row)
            log_event(logger, "fold_selected", **row)
        tapes = await loader.tapes([*signals, *control])
        log_event(logger, "tapes_loaded", tokens=len(tapes))
    finally:
        await api.aclose()
    report: dict[str, Any] = {
        "generated_at": from_ms(now_ms()).isoformat(),
        "as_of": from_ms(as_of).isoformat(),
        "venue": "polymarket",
        "folds": [
            {
                "fold": f.index,
                "discovery_start": from_ms(f.discovery_start_ms).isoformat(),
                "split": from_ms(f.split_ms).isoformat(),
                "oos_end": from_ms(f.oos_end_ms).isoformat(),
            }
            for f in folds
        ],
        "parameters": {
            "markets_per_fold": args.markets,
            "accounts_per_fold": args.accounts,
            "oos_days": OOS_DAYS,
            "latencies_s": LATENCIES_S,
            "primary_latency_s": PRIMARY_LATENCY_S,
            "max_wait_hours": MAX_WAIT_MS / HOUR_MS,
            "tape_min_usd": TAPE_MIN_USD,
            "seed": SEED,
        },
        "selection": selection,
        "download_errors": dict(loader.errors),
        **evaluate(signals, control, tapes, folds, as_of),
    }
    report["verdict"] = verdict(report)
    text = write_report(report, Path(args.out))
    if args.save:
        database = Database(settings)
        try:
            async with database.sessions.begin() as session:
                session.add(WalkForwardReport(report=json.loads(text)))
        finally:
            await database.dispose()
    log_event(logger, "walk_forward_finished", out=args.out)
