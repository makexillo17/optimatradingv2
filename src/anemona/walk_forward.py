"""Validación walk-forward de la copia de cuentas seleccionadas por el score.

Uso: python -m src.anemona.walk_forward --folds 4 --out audit/phase6

Cada ventana selecciona cuentas con 90 días de historia y mide los 30 días siguientes.
Estrategias:
  A  copia teórica al precio de la cuenta, sin costos ni latencia
  B  copia ciega: latencia, comisión taker, impacto y precio de ejecuciones reales posteriores
  C  B, solo cuando ContextEvaluation autoriza la entrada
  D  C, con el tamaño y los frenos de RiskGovernor
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from src.anemona.episode_builder import Episode
from src.connectors.base import Fill, MarketMetadata
from src.core.clock import DAY_MS, HOUR_MS
from src.optima_quant.context_service import (
    BookSnapshot,
    ContextService,
    MappingSource,
    PredictionMarketView,
)
from src.optima_quant.market_data import Floats, Ints
from src.optima_quant.metrics import max_drawdown, profit_factor, sharpe, sortino
from src.optima_quant.risk_governor import RiskGovernor

DISCOVERY_DAYS = 90
OOS_DAYS = 30
LATENCIES_S = (60, 180, 300)
PRIMARY_LATENCY_S = 180  # fijada antes de ver resultados
STAKE_USD = 100.0
MIN_CAPITAL_USD = 10_000.0
MAX_WAIT_MS = HOUR_MS  # espera máxima a una ejecución comparable
IMPACT_COEFFICIENT = 0.7  # ley de la raíz cuadrada: k · sigma · sqrt(orden / volumen)
MAX_IMPACT = 0.05
CONSENSUS_MS = HOUR_MS
CONTEXT_HISTORY_MS = 14 * DAY_MS
BOOTSTRAP_SAMPLES = 2_000

Strategy = Literal["A", "B", "C", "D"]


# --- Ventanas -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Fold:
    index: int
    discovery_start_ms: int
    split_ms: int
    oos_end_ms: int


def make_folds(end_ms: int, count: int) -> list[Fold]:
    """Ventanas OOS consecutivas y sin solapamiento; la última termina en `end_ms`."""
    if count < 1:
        raise ValueError("se necesita al menos una ventana")
    folds = []
    for i in range(count):
        oos_end = end_ms - (count - 1 - i) * OOS_DAYS * DAY_MS
        split = oos_end - OOS_DAYS * DAY_MS
        folds.append(Fold(i, split - DISCOVERY_DAYS * DAY_MS, split, oos_end))
    return folds


# --- Cinta de ejecuciones -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Tape:
    """Ejecuciones taker de un mercado, expresadas en el precio de un token.

    `lifts_ask` indica que el taker compró ese token o su equivalente: vender el token
    contrario a q consume la misma liquidez que comprar este a 1 - q.
    """

    times_ms: Ints
    prices: Floats
    usd: Floats
    lifts_ask: npt.NDArray[np.bool_]
    covered_from_ms: int

    @staticmethod
    def build(trades: Iterable[Fill], token: str, covered_from_ms: int) -> Tape:
        rows = sorted(trades, key=lambda f: f.timestamp_ms)
        same = [f.market_symbol == token for f in rows]
        return Tape(
            np.array([f.timestamp_ms for f in rows], dtype=np.int64),
            np.array(
                [f.price if s else 1 - f.price for f, s in zip(rows, same, strict=True)],
                dtype=np.float64,
            ),
            np.array([f.notional_usd for f in rows], dtype=np.float64),
            np.array([(f.side == "BUY") == s for f, s in zip(rows, same, strict=True)], dtype=bool),
            covered_from_ms,
        )

    def known(self, at_ms: int) -> int:
        """Número de ejecuciones con marca <= at_ms."""
        return int(np.searchsorted(self.times_ms, at_ms, side="right"))


def estimated_spread(tape: Tape, at_ms: int, tick: float) -> float:
    """Diferencia entre las últimas compras y ventas taker conocidas; mínimo, un tick."""
    end = tape.known(at_ms)
    recent = slice(max(0, end - 40), end)
    prices, asks = tape.prices[recent], tape.lifts_ask[recent]
    if not asks.any() or asks.all():
        return tick
    gap = float(np.median(prices[asks][-10:]) - np.median(prices[~asks][-10:]))
    return max(gap, tick)


def impact(tape: Tape, at_ms: int, stake_usd: float) -> float:
    """Deslizamiento en puntos de probabilidad, con volumen y volatilidad de las 24 h previas."""
    end = tape.known(at_ms)
    start = tape.known(at_ms - DAY_MS)
    volume = float(tape.usd[start:end].sum())
    if volume <= 0:
        return MAX_IMPACT
    moves = np.diff(tape.prices[start:end])
    sigma = float(np.sqrt(np.sum(moves**2))) if len(moves) else 0.0
    # La suma de cuadrados incluye el rebote entre compra y venta: es una cota superior.
    return min(MAX_IMPACT, IMPACT_COEFFICIENT * sigma * float(np.sqrt(stake_usd / volume)))


@dataclass(frozen=True, slots=True)
class Execution:
    price: float
    timestamp_ms: int
    observed: bool  # hay una ejecución real comparable; si no, precio estimado


def execute(tape: Tape, at_ms: int, buy: bool, stake_usd: float, tick: float) -> Execution | None:
    """Precio de la primera ejecución taker del mismo lado desde `at_ms`, más el impacto."""
    slip = impact(tape, at_ms, stake_usd)
    start = int(np.searchsorted(tape.times_ms, at_ms, side="left"))
    end = tape.known(at_ms + MAX_WAIT_MS)
    matches = np.flatnonzero(tape.lifts_ask[start:end] == buy)
    if len(matches):
        i = start + int(matches[0])
        price, when, observed = float(tape.prices[i]), int(tape.times_ms[i]), True
    else:
        last = tape.known(at_ms) - 1
        if last < 0:
            return None
        half = estimated_spread(tape, at_ms, tick) / 2
        price = float(tape.prices[last]) + (half if buy else -half)
        when, observed = at_ms, False
    price += slip if buy else -slip
    return Execution(min(1 - tick, max(tick, price)), when, observed)


def context_view(tape: Tape, at_ms: int, tick: float) -> PredictionMarketView:
    """Vista causal para ContextService. El venue no publica libros históricos.

    El libro se estima con la cinta: el diferencial, con las últimas compras y ventas; la
    profundidad, con el volumen ejecutado en la hora previa.
    """
    end = tape.known(at_ms)
    if end == 0:
        return PredictionMarketView(tape.times_ms[:0], tape.prices[:0], None)
    times, prices = tape.times_ms[:end], tape.prices[:end]
    grid = np.arange(max(int(times[0]), at_ms - CONTEXT_HISTORY_MS), at_ms, HOUR_MS, dtype=np.int64)
    grid = np.append(grid, at_ms)
    sampled = prices[np.searchsorted(times, grid, side="right") - 1]
    half = estimated_spread(tape, at_ms, tick) / 2
    mid = min(1 - tick, max(tick, float(prices[-1])))
    bid, ask = max(tick / 2, mid - half), min(1 - tick / 2, mid + half)
    traded = float(tape.usd[tape.known(at_ms - HOUR_MS) : end].sum())
    book = BookSnapshot(at_ms, ((bid, traded / bid),), ((ask, traded / ask),), tick)
    return PredictionMarketView(grid, sampled, book if traded > 0 else None)


# --- Copia de una señal ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Signal:
    """Apertura de una cuenta seguida, con el cierre que hizo después."""

    fold: int
    actor: str
    episode: Episode
    market: MarketMetadata

    @property
    def token(self) -> str:
        return self.episode.market_symbol


@dataclass(frozen=True, slots=True)
class Trade:
    fold: int
    actor: str
    event: str
    token: str
    opened_ms: int
    closed_ms: int
    entry: float
    exit: float
    gross_return: float  # sobre el nocional, antes de comisión
    fee_return: float
    stake_usd: float
    exit_kind: Literal["sold", "resolved", "marked"]
    observed: bool
    allowed: bool = True

    @property
    def net_return(self) -> float:
        return self.gross_return - self.fee_return

    @property
    def pnl_usd(self) -> float:
        return self.stake_usd * self.net_return


def theoretical_trade(signal: Signal, tape: Tape, as_of_ms: int) -> Trade | None:
    e = signal.episode
    exit_price, kind, closed = _actor_exit(signal, tape, as_of_ms)
    if exit_price is None:
        return None
    return Trade(
        signal.fold,
        signal.actor,
        signal.market.correlation_key,
        signal.token,
        e.opened_at_ms,
        closed,
        e.first_price,
        exit_price,
        exit_price / e.first_price - 1,
        0.0,
        STAKE_USD,
        kind,
        True,
    )


def _actor_exit(
    signal: Signal, tape: Tape, as_of_ms: int
) -> tuple[float | None, Literal["sold", "resolved", "marked"], int]:
    e, market = signal.episode, signal.market
    if e.closed_at_ms is not None and e.closed_at_ms <= as_of_ms:
        if e.close_reason == "resolved":
            return market.payout(signal.token), "resolved", e.closed_at_ms
        return e.avg_exit, "sold", e.closed_at_ms
    last = tape.known(as_of_ms) - 1
    return (float(tape.prices[last]) if last >= 0 else None), "marked", as_of_ms


def realistic_trade(
    signal: Signal, tape: Tape, latency_ms: int, as_of_ms: int, stake_usd: float = STAKE_USD
) -> Trade | None:
    """None si el mercado ya estaba resuelto o no hay ningún precio conocido."""
    market, e = signal.market, signal.episode
    resolved = market.resolved_at_ms
    at = e.opened_at_ms + latency_ms
    if resolved is not None and at >= resolved:
        return None
    entry = execute(tape, at, True, stake_usd, market.tick_size)
    if entry is None or (resolved is not None and entry.timestamp_ms >= resolved):
        return None
    shares = stake_usd / entry.price
    fee = market.taker_fee_rate * entry.price * (1 - entry.price) * shares
    kind: Literal["sold", "resolved", "marked"] = "marked"
    closed, price, observed = as_of_ms, None, entry.observed
    sold_at = e.closed_at_ms + latency_ms if e.closed_at_ms and e.close_reason == "sold" else None
    if sold_at is not None and sold_at <= entry.timestamp_ms:
        sold_at = entry.timestamp_ms + 1  # la cuenta salió antes de completarse la copia
    if sold_at is not None and sold_at <= as_of_ms and (resolved is None or sold_at < resolved):
        out = execute(tape, sold_at, False, stake_usd, market.tick_size)
        if out is not None and (resolved is None or out.timestamp_ms < resolved):
            kind, closed, price = "sold", max(out.timestamp_ms, entry.timestamp_ms), out.price
            observed = observed and out.observed
    if price is None and resolved is not None and resolved <= as_of_ms:
        kind, closed, price = "resolved", resolved, market.payout(signal.token)
    if price is None:
        last = tape.known(as_of_ms) - 1
        half = estimated_spread(tape, as_of_ms, market.tick_size) / 2
        price = max(0.0, float(tape.prices[last]) - half)
    if kind != "resolved":
        fee += market.taker_fee_rate * price * (1 - price) * shares
    return Trade(
        signal.fold,
        signal.actor,
        market.correlation_key,
        signal.token,
        entry.timestamp_ms,
        closed,
        entry.price,
        price,
        price / entry.price - 1,
        fee / stake_usd,
        stake_usd,
        kind,
        observed,
    )


def context_allows(signal: Signal, tape: Tape, latency_ms: int) -> tuple[bool, list[str]]:
    at = signal.episode.opened_at_ms + latency_ms
    view = context_view(tape, at, signal.market.tick_size)
    result = ContextService(MappingSource({signal.token: view})).evaluate_context(
        signal.token, at, "long"
    )
    return result.environment_allows_entry, list(result.blocking_reasons)


# --- Gobierno del riesgo --------------------------------------------------------------------


def apply_governor(trades: Sequence[Trade], capital_usd: float) -> list[Trade]:
    """Tamaño y frenos en orden cronológico. El PnL solo se conoce al cerrar cada posición.

    Una cohorte pausada exige revisión humana, así que no vuelve a operar en esa ventana.
    """
    result = []
    by_fold: dict[int, list[Trade]] = defaultdict(list)
    for trade in trades:
        by_fold[trade.fold].append(trade)
    for fold, items in sorted(by_fold.items()):
        governor = RiskGovernor(capital_usd)
        cohort = f"fold{fold}"
        open_: list[Trade] = []
        last_seen: dict[str, int] = {}
        for trade in sorted(items, key=lambda t: (t.opened_ms, t.actor, t.token)):
            for done in sorted(
                (t for t in open_ if t.closed_ms <= trade.opened_ms), key=lambda t: t.closed_ms
            ):
                governor.record_pnl(cohort, done.pnl_usd)
                open_.remove(done)
            previous = last_seen.get(trade.token)
            last_seen[trade.token] = trade.opened_ms
            if previous is not None and trade.opened_ms - previous <= CONSENSUS_MS:
                continue  # misma tesis: el consenso no suma nocional
            room = governor.paper_notional(cohort, capital_usd) - sum(
                t.stake_usd for t in open_ if t.event == trade.event
            )
            size = min(governor.paper_notional(cohort, trade.stake_usd), max(room, 0.0))
            if size <= 0:
                continue
            sized = replace(trade, stake_usd=size)
            open_.append(sized)
            result.append(sized)
    return result


# --- Métricas -------------------------------------------------------------------------------


def peak_exposure(trades: Sequence[Trade]) -> float:
    changes = [(t.opened_ms, t.stake_usd) for t in trades]
    changes += [(t.closed_ms, -t.stake_usd) for t in trades]
    level = peak = 0.0
    for _, change in sorted(changes):
        level += change
        peak = max(peak, level)
    return peak


def daily_returns(
    trades: Sequence[Trade], start_ms: int, end_ms: int, capital_usd: float
) -> Floats:
    """PnL realizado por día natural sobre un capital fijo, con los días sin cierres a cero."""
    days = max(1, (end_ms - start_ms + DAY_MS - 1) // DAY_MS)
    result = np.zeros(days)
    for trade in trades:
        day = min(days - 1, max(0, (trade.closed_ms - start_ms) // DAY_MS))
        result[day] += trade.pnl_usd / capital_usd
    return result


def clustered_interval(trades: Sequence[Trade], seed: int = 7) -> tuple[float, float] | None:
    """IC del 95 % de la expectativa neta, remuestreando eventos completos.

    Varias cuentas en el mismo evento no son observaciones independientes.
    """
    groups: dict[str, list[float]] = defaultdict(list)
    for trade in trades:
        groups[trade.event].append(trade.net_return)
    if len(groups) < 5:
        return None
    sums = np.array([sum(g) for g in groups.values()])
    counts = np.array([len(g) for g in groups.values()])
    picks = np.random.default_rng(seed).integers(0, len(sums), (BOOTSTRAP_SAMPLES, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


@dataclass(frozen=True, slots=True)
class Summary:
    trades: int
    events: int
    sharpe: float
    sortino: float
    max_drawdown: float
    profit_factor: float
    expectancy: float
    expectancy_ci95: tuple[float, float] | None
    win_rate: float
    total_return: float
    fees_usd: float
    estimated_price_share: float
    marked_share: float


def summarize(
    trades: Sequence[Trade], start_ms: int, end_ms: int, capital_usd: float
) -> Summary | None:
    if not trades:
        return None
    returns = daily_returns(trades, start_ms, end_ms, capital_usd)
    pnls = np.array([t.pnl_usd for t in trades])
    count = len(trades)
    return Summary(
        trades=count,
        events=len({t.event for t in trades}),
        sharpe=sharpe(returns, 365),
        sortino=sortino(returns, 365),
        max_drawdown=max_drawdown(np.concatenate([[1.0], 1 + np.cumsum(returns)])),
        profit_factor=profit_factor(pnls),
        expectancy=float(np.mean([t.net_return for t in trades])),
        expectancy_ci95=clustered_interval(trades),
        win_rate=float((pnls > 0).mean()),
        total_return=float(returns.sum()),
        fees_usd=float(sum(t.fee_return * t.stake_usd for t in trades)),
        estimated_price_share=sum(not t.observed for t in trades) / count,
        marked_share=sum(t.exit_kind == "marked" for t in trades) / count,
    )


@dataclass(frozen=True, slots=True)
class FilterOutcome:
    """Qué habría pasado con las operaciones que el contexto bloqueó."""

    blocked: int
    blocked_share: float
    avoided_losers_share: float | None  # evitadas con éxito: habrían perdido
    blocked_expectancy: float | None
    allowed_expectancy: float | None


def filter_outcome(blind: Sequence[Trade]) -> FilterOutcome:
    blocked = [t.net_return for t in blind if not t.allowed]
    allowed = [t.net_return for t in blind if t.allowed]
    return FilterOutcome(
        len(blocked),
        len(blocked) / len(blind) if blind else 0.0,
        sum(r < 0 for r in blocked) / len(blocked) if blocked else None,
        float(np.mean(blocked)) if blocked else None,
        float(np.mean(allowed)) if allowed else None,
    )


def evaluate(
    signals: Sequence[Signal],
    control: Sequence[Signal],
    tapes: Mapping[str, Tape],
    folds: Sequence[Fold],
    as_of_ms: int,
) -> dict[str, Any]:
    """Compara las estrategias sobre las mismas señales con cinta completa."""

    def covered(items: Sequence[Signal]) -> list[Signal]:
        return [
            s
            for s in items
            if s.token in tapes and tapes[s.token].covered_from_ms <= s.episode.opened_at_ms
        ]

    usable, usable_control = covered(signals), covered(control)
    start, end = folds[0].split_ms, as_of_ms
    reasons: dict[str, int] = defaultdict(int)

    def blind(items: Sequence[Signal], latency_s: int, count: bool = False) -> list[Trade]:
        trades = []
        for s in items:
            trade = realistic_trade(s, tapes[s.token], latency_s * 1000, as_of_ms)
            if trade is None:
                continue
            allowed, why = context_allows(s, tapes[s.token], latency_s * 1000)
            if count:
                for reason in why:
                    reasons[reason] += 1
            trades.append(replace(trade, allowed=allowed))
        return trades

    by_latency = {lat: blind(usable, lat, lat == PRIMARY_LATENCY_S) for lat in LATENCIES_S}
    capital = max(MIN_CAPITAL_USD, *(peak_exposure(t) for t in by_latency.values()))
    results: dict[str, Any] = {}
    theory = [
        t for s in usable if (t := theoretical_trade(s, tapes[s.token], as_of_ms)) is not None
    ]
    results["A"] = _dump(summarize(theory, start, end, capital))
    primary: dict[str, list[Trade]] = {}
    for latency, trades in by_latency.items():
        filtered = [t for t in trades if t.allowed]
        sets = {"B": trades, "C": filtered, "D": apply_governor(filtered, capital)}
        for name, items in sets.items():
            results[f"{name}@{latency}s"] = _dump(summarize(items, start, end, capital))
        if latency == PRIMARY_LATENCY_S:
            primary = sets
    results[f"control_B@{PRIMARY_LATENCY_S}s"] = _dump(
        summarize(blind(usable_control, PRIMARY_LATENCY_S), start, end, capital)
    )
    per_fold = []
    for fold in folds:
        row: dict[str, Any] = {"fold": fold.index, "split_ms": fold.split_ms}
        for name, items in primary.items():
            mine = [t for t in items if t.fold == fold.index]
            row[name] = {
                "trades": len(mine),
                "expectancy": float(np.mean([t.net_return for t in mine])) if mine else None,
                "pnl_usd": float(sum(t.pnl_usd for t in mine)),
            }
        per_fold.append(row)
    return {
        "capital_usd": capital,
        "stake_usd": STAKE_USD,
        "primary_latency_s": PRIMARY_LATENCY_S,
        "signals": len(signals),
        "signals_with_tape": len(usable),
        "control_signals": len(control),
        "control_signals_with_tape": len(usable_control),
        "strategies": results,
        "context_filter": asdict(filter_outcome(by_latency[PRIMARY_LATENCY_S])),
        "blocking_reasons": dict(reasons),
        "per_fold": per_fold,
    }


def _dump(summary: Summary | None) -> dict[str, Any] | None:
    return asdict(summary) if summary is not None else None


if __name__ == "__main__":
    from src.anemona.walk_forward_run import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--markets", type=int, default=150, help="mercados por ventana")
    parser.add_argument("--accounts", type=int, default=500, help="cuentas muestreadas por ventana")
    parser.add_argument("--out", default="audit/phase6")
    parser.add_argument("--save", action="store_true", help="guardar también en la base de datos")
    asyncio.run(run(parser.parse_args()))
