"""Métricas forenses y score compuesto."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite, log, sqrt

import numpy as np

from src.anemona.episode_builder import Episode
from src.connectors.base import PriceSeries
from src.core.clock import DAY_MS, HOUR_MS
from src.optima_quant.market_data import Floats

Z95 = 1.96
PROFIT_FACTOR_CAP = 4.0
MAX_TOP_TRADE_SHARE = 0.50
MONTH_MS = 30 * DAY_MS
TIMING_HORIZONS_MS = (24 * HOUR_MS, 6 * HOUR_MS)
MIN_REFERENCE_RETURNS = 24
MAX_REFERENCE_AGE_MS = 3 * HOUR_MS
# Suelo de medio tick: en un mercado inmóvil, cualquier movimiento daría un z infinito.
MIN_REFERENCE_SD = 0.005
MAX_EPISODE_Z = 5.0


def wilson_lower_bound(wins: int, n: int, z: float = Z95) -> float:
    if n == 0:
        return 0.0
    if not 0 <= wins <= n:
        raise ValueError("wins debe estar entre 0 y n")
    p = wins / n
    root = sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return max(0.0, (p + z**2 / (2 * n) - z * root) / (1 + z**2 / n))


def profit_factor(pnls: Sequence[float]) -> float:
    gains = sum(p for p in pnls if p > 0)
    losses = -sum(p for p in pnls if p < 0)
    if gains <= 0:
        return 0.0
    if losses == 0:
        return PROFIT_FACTOR_CAP
    return gains / losses


def top_trade_share(pnls: Sequence[float]) -> float:
    gains = [p for p in pnls if p > 0]
    return max(gains) / sum(gains) if gains else 1.0


def _past_returns(series: PriceSeries, before_ms: int, horizon_ms: int) -> Floats:
    """Retornos a `horizon_ms` ya completados en `before_ms`. No supone espaciado regular."""
    known = int(np.searchsorted(series.times_ms, before_ms, side="right"))
    times, prices = series.times_ms[:known], series.prices[:known]
    if known < 2:
        return np.array([], dtype=np.float64)
    starts = times[times + horizon_ms <= times[-1]]
    ends = np.searchsorted(times, starts + horizon_ms, side="right") - 1
    fresh = starts + horizon_ms - times[ends] < MAX_REFERENCE_AGE_MS
    result: Floats = prices[ends[fresh]] - prices[: len(starts)][fresh]
    return result


def episode_timing_z(episode: Episode, series: PriceSeries) -> float | None:
    """Movimiento posterior a la entrada frente a los que tuvo el mercado antes de ella.

    Se mide en puntos de probabilidad. La referencia solo usa retornos
    completados antes de la apertura.
    """
    for horizon in TIMING_HORIZONS_MS:
        markout = episode.markouts.get("24h" if horizon == TIMING_HORIZONS_MS[0] else "6h")
        if markout is None:
            continue
        returns = _past_returns(series, episode.opened_at_ms, horizon)
        if len(returns) < MIN_REFERENCE_RETURNS:
            continue
        spread = max(float(returns.std(ddof=1)), MIN_REFERENCE_SD)
        move = markout * episode.first_price
        z = (move - float(returns.mean())) / spread
        return max(-MAX_EPISODE_Z, min(MAX_EPISODE_Z, z))
    return None


def timing_zscore(values: Sequence[float]) -> float:
    """Combinación de Stouffer: con timing al azar sigue aproximadamente una N(0, 1)."""
    return float(sum(values) / sqrt(len(values))) if values else 0.0


def human_cadence_score(episodes: Sequence[Episode], event_of: Mapping[str, str]) -> float:
    """40 % frecuencia mensual, 40 % irregularidad horaria, 20 % concentración temática."""
    if not episodes:
        return 0.0
    opened = sorted(e.opened_at_ms for e in episodes)
    months = max((opened[-1] - opened[0]) / MONTH_MS, 1.0)
    rate = len(opened) / months
    if rate < 1:
        frequency = rate
    elif rate <= 15:
        frequency = 1.0
    else:
        frequency = max(0.0, 1 - (rate - 15) / 45)

    intervals = [round((b - a) / 60_000) for a, b in pairwise(opened)]
    if len(intervals) < 2:
        irregularity = 0.5  # sin evidencia en ningún sentido
    else:
        shares = [count / len(intervals) for count in Counter(intervals).values()]
        irregularity = -sum(s * log(s) for s in shares) / log(len(intervals))

    events = Counter(event_of.get(e.condition_id, e.condition_id) for e in episodes)
    concentration = sum((count / len(episodes)) ** 2 for count in events.values())
    score = 0.4 * frequency + 0.4 * irregularity + 0.2 * concentration
    return max(0.0, min(1.0, score))


def composite_score(
    wilson_lb: float,
    profit_factor_value: float,
    timing_z: float,
    top_share: float,
    cadence: float,
) -> float:
    return (
        0.30 * wilson_lb
        + 0.20 * min(profit_factor_value / 4.0, 1.0)
        + 0.25 * min(max(timing_z, 0.0) / 3.0, 1.0)
        + 0.15 * (1.0 - top_share)
        + 0.10 * cadence
    )


@dataclass(frozen=True, slots=True)
class ScoreCard:
    episodes_n: int
    win_rate_raw: float
    wilson_lb: float
    profit_factor: float
    timing_zscore: float
    top_trade_share: float
    human_cadence_score: float
    composite_score: float


def score_episodes(
    episodes: Sequence[Episode],
    series: Mapping[str, PriceSeries],
    event_of: Mapping[str, str],
) -> ScoreCard:
    """Solo cuentan los episodios cerrados y con historial completo."""
    usable = [e for e in episodes if e.is_closed and not e.incomplete]
    pnls = [e.realized_pnl for e in usable]
    n = len(usable)
    wins = sum(p > 0 for p in pnls)
    zs = [
        z
        for e in usable
        if e.market_symbol in series
        and (z := episode_timing_z(e, series[e.market_symbol])) is not None
        and isfinite(z)
    ]
    wilson = wilson_lower_bound(wins, n)
    factor = profit_factor(pnls)
    share = top_trade_share(pnls)
    timing = timing_zscore(zs)
    cadence = human_cadence_score(usable, event_of)
    return ScoreCard(
        episodes_n=n,
        win_rate_raw=wins / n if n else 0.0,
        wilson_lb=wilson,
        profit_factor=factor,
        timing_zscore=timing,
        top_trade_share=share,
        human_cadence_score=cadence,
        composite_score=composite_score(wilson, factor, timing, share, cadence),
    )
