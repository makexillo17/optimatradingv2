"""Métricas de rendimiento con casos borde definidos."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from src.optima_quant.market_data import Floats

PROFIT_FACTOR_CAP = 4.0


def profit_factor(pnls: Floats, cap: float = PROFIT_FACTOR_CAP) -> float:
    """Ganancia bruta / pérdida bruta. `cap` solo se aplica si no hay pérdidas."""
    gains = float(pnls[pnls > 0].sum())
    losses = float(-pnls[pnls < 0].sum())
    if losses == 0:
        return cap if gains > 0 else 0.0
    return gains / losses


def max_drawdown(equity: Floats) -> float:
    """Caída máxima desde el pico, como fracción positiva."""
    if len(equity) == 0:
        return 0.0
    peaks = np.maximum.accumulate(equity)
    return float(np.max((peaks - equity) / np.where(peaks > 0, peaks, 1.0)))


def sharpe(returns: Floats, periods_per_year: float) -> float:
    if len(returns) < 2:
        return 0.0
    deviation = float(returns.std(ddof=1))
    if deviation <= 1e-15:
        return 0.0
    return float(returns.mean()) / deviation * float(np.sqrt(periods_per_year))


def sortino(returns: Floats, periods_per_year: float) -> float:
    if len(returns) < 2:
        return 0.0
    downside = float(np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2)))
    if downside <= 1e-15:
        return 0.0
    return float(returns.mean()) / downside * float(np.sqrt(periods_per_year))


@dataclass(frozen=True, slots=True)
class Performance:
    trades: int
    total_return: float
    sharpe: float
    sortino: float
    max_drawdown: float
    profit_factor: float
    win_rate: float
    expectancy: float  # retorno neto medio por operación, sobre el nocional
    fees: float
    slippage: float
    funding: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)
