"""Dimensionamiento simulado: Half-Kelly sobre operaciones ya cerradas y tope por stop."""

from __future__ import annotations

from collections.abc import Sequence


def kelly_fraction(win_rate: float, payoff_ratio: float) -> float:
    """f* = p - (1 - p) / b, recortado a [0, 1]."""
    if payoff_ratio <= 0:
        return 0.0
    return min(1.0, max(0.0, win_rate - (1.0 - win_rate) / payoff_ratio))


def half_kelly_from_history(returns: Sequence[float], min_trades: int = 20) -> float | None:
    """Half-Kelly con los retornos pasados; None si la muestra es insuficiente."""
    if len(returns) < min_trades:
        return None
    wins = [value for value in returns if value > 0]
    losses = [-value for value in returns if value < 0]
    if not wins:
        return 0.0
    if not losses:
        return 0.5
    payoff = (sum(wins) / len(wins)) / (sum(losses) / len(losses))
    return 0.5 * kelly_fraction(len(wins) / len(returns), payoff)


def risk_capped_notional(
    equity: float, entry: float, stop: float, max_risk: float, max_leverage: float = 1.0
) -> float:
    """Nocional cuya pérdida en el stop es `max_risk` del capital, sin pasar del apalancamiento."""
    distance = abs(entry - stop) / entry if entry > 0 else 0.0
    if equity <= 0 or distance <= 0:
        return 0.0
    return min(equity * max_risk / distance, equity * max_leverage)
