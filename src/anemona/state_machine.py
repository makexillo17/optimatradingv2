"""Matriz de transiciones del ciclo de vida de una entidad. Funciones puras."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from src.anemona.episode_builder import Episode
from src.anemona.scoring_engine import MAX_TOP_TRADE_SHARE, ScoreCard, profit_factor
from src.core.clock import DAY_MS

Status = Literal["candidate", "probation", "active", "decayed", "ignored"]

MIN_EPISODES = 5
PROMOTE_COMPOSITE = 0.68
PROMOTE_WILSON = 0.52
PROMOTE_PROFIT_FACTOR = 1.8
ACTIVE_COMPOSITE = 0.65
ACTIVE_PROFIT_FACTOR = 1.5
QUARANTINE_EPISODES = 5
QUARANTINE_DAYS = 30
QUARANTINE_MIN_RESOLVED = 3
MAX_DRAWDOWN = 0.40
MAX_FAILURES = 3
HFT_MULTIPLE = 5.0
INACTIVITY_DAYS = 180


@dataclass(frozen=True, slots=True)
class OosStats:
    """Desempeño posterior a la promoción."""

    episodes_n: int
    profit_factor: float
    mean_markout_24h: float | None
    failure_streak: int
    drawdown: float


def oos_episodes(episodes: Sequence[Episode], promoted_at_ms: int | None) -> list[Episode]:
    """Una posición abierta antes de la promoción nunca cuenta como fuera de muestra."""
    if promoted_at_ms is None:
        return []
    return [e for e in episodes if e.opened_at_ms > promoted_at_ms]


def oos_stats(episodes: Sequence[Episode], promoted_at_ms: int | None) -> OosStats:
    closed = sorted(
        (e for e in oos_episodes(episodes, promoted_at_ms) if e.is_closed and not e.incomplete),
        key=lambda e: e.closed_at_ms or 0,
    )
    markouts = [m for e in closed if (m := e.markouts.get("24h")) is not None]
    streak = 0
    for episode in reversed(closed):
        markout = episode.markouts.get("24h")
        if episode.realized_pnl < 0 and markout is not None and markout < 0:
            streak += 1
        else:
            break
    return OosStats(
        episodes_n=len(closed),
        profit_factor=profit_factor([e.realized_pnl for e in closed]),
        mean_markout_24h=sum(markouts) / len(markouts) if markouts else None,
        failure_streak=streak,
        drawdown=paper_drawdown(closed),
    )


def paper_drawdown(closed: Sequence[Episode]) -> float:
    """Caída desde el pico de una cuenta que copia cada episodio con el 10 % del capital inicial.

    El tamaño fijo evita que el capital desconocido de la cuenta distorsione la medida.
    """
    equity = peak = 1.0
    worst = 0.0
    for episode in closed:
        equity += 0.10 * episode.realized_pnl / episode.cost
        peak = max(peak, equity)
        worst = max(worst, 1 - equity / peak)
    return worst


@dataclass(frozen=True, slots=True)
class Snapshot:
    status: Status
    score: ScoreCard
    oos: OosStats
    is_bot: bool
    is_infrastructure: bool
    promoted_at_ms: int | None
    last_activity_ms: int
    trades_per_day: float
    baseline_trades_per_day: float | None


@dataclass(frozen=True, slots=True)
class Transition:
    target: Status
    reason: str


def next_transition(item: Snapshot, now_ms: int) -> Transition | None:
    """Devuelve como máximo un paso: ninguna entidad salta la cuarentena."""
    if item.status == "ignored":
        return None
    if item.is_infrastructure:
        return Transition("ignored", "infrastructure_or_arbitrage")
    if item.status in ("probation", "active"):
        decay = _decay_reason(item, now_ms)
        if decay is not None:
            return Transition("decayed", decay)
    if item.status == "candidate":
        score = item.score
        if (
            not item.is_bot
            and score.episodes_n >= MIN_EPISODES
            and score.composite_score >= PROMOTE_COMPOSITE
            and score.wilson_lb >= PROMOTE_WILSON
            and score.profit_factor >= PROMOTE_PROFIT_FACTOR
            and score.top_trade_share < MAX_TOP_TRADE_SHARE
        ):
            return Transition("probation", "score_thresholds_met")
    if item.status == "probation" and _quarantine_passed(item, now_ms):
        return Transition("active", "oos_quarantine_passed")
    return None


def _decay_reason(item: Snapshot, now_ms: int) -> str | None:
    if item.oos.failure_streak >= MAX_FAILURES:
        return "oos_failure_streak"
    if item.oos.drawdown > MAX_DRAWDOWN:
        return "drawdown"
    base = item.baseline_trades_per_day
    # Con menos de una operación diaria de base, una semana algo activa no es alta frecuencia.
    if base is not None and item.trades_per_day > HFT_MULTIPLE * max(base, 1.0):
        return "frequency_shift"
    if now_ms - item.last_activity_ms > INACTIVITY_DAYS * DAY_MS:
        return "inactivity"
    return None


def _quarantine_passed(item: Snapshot, now_ms: int) -> bool:
    if item.promoted_at_ms is None or item.is_bot:
        return False
    oos = item.oos
    elapsed_days = (now_ms - item.promoted_at_ms) / DAY_MS
    enough = oos.episodes_n >= QUARANTINE_EPISODES or (
        elapsed_days >= QUARANTINE_DAYS and oos.episodes_n >= QUARANTINE_MIN_RESOLVED
    )
    return (
        enough
        and oos.profit_factor >= ACTIVE_PROFIT_FACTOR
        and oos.mean_markout_24h is not None
        and oos.mean_markout_24h > 0
        and item.score.composite_score >= ACTIVE_COMPOSITE
    )
