"""Hipótesis direccionales usadas solo para el estudio de ablación.

En producción estos módulos alimentan `context_service`; nunca abren posiciones.
Cada función devuelve, para cada vela cerrada, una señal que solo usa el pasado.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src.optima_quant import indicators as ind
from src.optima_quant.backtest_engine import Signals
from src.optima_quant.market_data import Bars, Floats


def _empty(bars: Bars) -> tuple[np.ndarray[tuple[int], np.dtype[np.int8]], Floats]:
    return np.zeros(len(bars), dtype=np.int8), np.full(len(bars), np.nan)


def relative_volume(bars: Bars, window: int = 20) -> Floats:
    """Volumen de la vela frente a la media de las `window` anteriores."""
    out = np.full(len(bars), np.nan)
    totals = np.concatenate([[0.0], np.cumsum(bars.volume)])
    index = np.arange(window, len(bars))
    means = (totals[index] - totals[index - window]) / window
    out[window:] = np.divide(bars.volume[window:], means, out=np.zeros(len(index)), where=means > 0)
    return out


def kalman_reversion(bars: Bars, entry_z: float = 2.0) -> Signals:
    side, _ = _empty(bars)
    zscore = ind.KalmanFilter().run(bars.close).zscore
    side[zscore > entry_z] = -1
    side[zscore < -entry_z] = 1
    return Signals(side)


def hurst_momentum(bars: Bars, lookback: int = 24) -> Signals:
    """Sigue el movimiento previo si H indica persistencia y lo revierte si indica reversión."""
    side, _ = _empty(bars)
    hurst = ind.rolling_hurst(bars.close)
    move = np.zeros(len(bars))
    move[lookback:] = np.sign(bars.close[lookback:] - bars.close[:-lookback])
    side[hurst > ind.HURST_TRENDING] = move[hurst > ind.HURST_TRENDING]
    side[hurst < ind.HURST_REVERTING] = -move[hurst < ind.HURST_REVERTING]
    return Signals(side)


def fvg_continuation(bars: Bars, min_rvol: float = 1.5) -> Signals:
    side, stop = _empty(bars)
    ranges = ind.atr(bars.high, bars.low, bars.close)
    rvol = relative_volume(bars)
    for gap in ind.detect_fvgs(bars.high, bars.low, 0.5 * ranges):
        if rvol[gap.confirmed_at] >= min_rvol:
            side[gap.confirmed_at] = gap.direction
            stop[gap.confirmed_at] = gap.bottom if gap.direction == 1 else gap.top
    return Signals(side, stop=stop)


def smc_sweep(bars: Bars, lookback: int = 24, min_rvol: float = 1.5) -> Signals:
    """Barrido del extremo previo con rechazo. La ventana excluye la vela actual."""
    side, stop = _empty(bars)
    rvol = relative_volume(bars)
    for i in range(lookback, len(bars)):
        if not rvol[i] >= min_rvol:
            continue
        floor = np.min(bars.low[i - lookback : i])
        ceiling = np.max(bars.high[i - lookback : i])
        if bars.low[i] < floor < bars.close[i]:
            side[i], stop[i] = 1, bars.low[i]
        elif bars.high[i] > ceiling > bars.close[i]:
            side[i], stop[i] = -1, bars.high[i]
    return Signals(side, stop=stop)


def cvd_divergence(bars: Bars, window: int = 12) -> Signals:
    side, _ = _empty(bars)
    if bars.taker_buy_volume is None:
        raise ValueError("CVD requiere taker_buy_volume real")
    span = 200 + 2 * window
    for i in range(window * 4, len(bars)):
        view = slice(max(0, i - span + 1), i + 1)
        trend = ind.cvd_trend(
            bars.close[view], bars.taker_buy_volume[view], bars.volume[view], window
        )
        side[i] = {"BULLISH_DIVERGENCE": 1, "BEARISH_DIVERGENCE": -1}.get(trend, 0)
    return Signals(side)


def atr_breakout(bars: Bars, multiple: float = 1.5) -> Signals:
    side, _ = _empty(bars)
    ranges = ind.atr(bars.high, bars.low, bars.close)
    move = np.diff(bars.close, prepend=bars.close[0])
    previous = np.concatenate([[np.nan], ranges[:-1]])
    side[move > multiple * previous] = 1
    side[move < -multiple * previous] = -1
    return Signals(side)


MODULES: dict[str, Callable[[Bars], Signals]] = {
    "kalman": kalman_reversion,
    "hurst": hurst_momentum,
    "fvg": fvg_continuation,
    "smc_sweep": smc_sweep,
    "cvd": cvd_divergence,
    "atr_breakout": atr_breakout,
}


def combine(parts: list[Signals], min_votes: int = 2) -> Signals:
    """Voto neto entre módulos."""
    votes = np.sum([part.side.astype(np.int64) for part in parts], axis=0)
    return Signals((np.sign(votes) * (np.abs(votes) >= min_votes)).astype(np.int8))


def filter_by_regime(signals: Signals, hurst: Floats) -> Signals:
    """Anula las señales cuando el régimen es un paseo aleatorio o aún se desconoce."""
    random_walk = ~((hurst > ind.HURST_TRENDING) | (hurst < ind.HURST_REVERTING))
    return Signals(
        np.where(random_walk, 0, signals.side).astype(np.int8), signals.stop, signals.target
    )
