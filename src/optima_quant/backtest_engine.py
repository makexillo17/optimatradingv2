"""Motor de backtest causal.

Reglas que evitan la fuga temporal:
- una señal calculada al cierre de la vela `i` se ejecuta, como pronto, en la apertura `i + 1`;
- si una vela toca stop y objetivo, se asume el stop;
- un hueco que salta el stop se ejecuta a la apertura, no al precio del stop;
- el slippage usa ATR y volumen de velas ya cerradas.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from src.optima_quant import metrics
from src.optima_quant.indicators import atr
from src.optima_quant.market_data import Bars, Floats
from src.optima_quant.risk_sizing import half_kelly_from_history, risk_capped_notional

YEAR_MS = 365 * 86_400_000
_Fill = Callable[[float, int, int, float], tuple[float, float]]


@dataclass(frozen=True, slots=True)
class Frictions:
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0
    base_slippage_bps: float = 1.0
    atr_slippage: float = 0.05  # fracción del ATR relativo
    impact_bps: float = 10.0  # por raíz de la participación en el volumen
    max_slippage_bps: float = 100.0

    def slippage_bps(self, atr_fraction: float, participation: float) -> float:
        raw = (
            self.base_slippage_bps
            + self.atr_slippage * atr_fraction * 10_000
            + self.impact_bps * float(np.sqrt(max(participation, 0.0)))
        )
        return min(raw, self.max_slippage_bps)


NO_FRICTIONS = Frictions(0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class FundingSchedule:
    """Tasas de funding con su instante de cobro. Tasa positiva: el largo paga al corto."""

    times_ms: NDArray[np.int64]
    rates: Floats

    def between(self, start_ms: int, end_ms: int) -> float:
        """Suma de tasas cobradas en (start, end]."""
        lo, hi = np.searchsorted(self.times_ms, [start_ms, end_ms], side="right")
        return float(self.rates[lo:hi].sum())


@dataclass(frozen=True, slots=True)
class Signals:
    """Decisión al cierre de cada vela: 1 largo, -1 corto, 0 sin señal."""

    side: NDArray[np.int8]
    stop: Floats | None = None  # NaN usa el stop por ATR
    target: Floats | None = None  # NaN usa el objetivo por R:R


@dataclass(frozen=True, slots=True)
class EngineConfig:
    initial_capital: float = 10_000.0
    risk_per_trade: float = 0.01
    max_leverage: float = 1.0
    half_kelly: bool = False
    atr_period: int = 14
    stop_atr: float = 2.0
    reward_risk: float = 1.5
    max_holding_bars: int = 72
    cooldown_bars: int = 0
    extra_delay_bars: int = 0
    frictions: Frictions = field(default_factory=Frictions)


@dataclass(frozen=True, slots=True)
class Trade:
    side: int
    signal_ms: int
    entry_ms: int
    exit_ms: int
    entry: float
    exit: float
    notional: float
    pnl: float
    fees: float
    slippage: float
    funding: float
    reason: str

    @property
    def return_on_notional(self) -> float:
        return self.pnl / self.notional if self.notional else 0.0


@dataclass(frozen=True, slots=True)
class BacktestResult:
    trades: list[Trade]
    equity: Floats
    interval_ms: int
    initial_capital: float

    def performance(self) -> metrics.Performance:
        curve = np.concatenate([[self.initial_capital], self.equity])
        returns = np.diff(curve) / curve[:-1]
        year = YEAR_MS / self.interval_ms
        pnls = np.array([trade.pnl for trade in self.trades], dtype=np.float64)
        by_notional = [trade.return_on_notional for trade in self.trades]
        return metrics.Performance(
            trades=len(self.trades),
            total_return=float(curve[-1] / self.initial_capital - 1),
            sharpe=metrics.sharpe(returns, year),
            sortino=metrics.sortino(returns, year),
            max_drawdown=metrics.max_drawdown(curve),
            profit_factor=metrics.profit_factor(pnls),
            win_rate=float((pnls > 0).mean()) if len(pnls) else 0.0,
            expectancy=float(np.mean(by_notional)) if by_notional else 0.0,
            fees=sum(trade.fees for trade in self.trades),
            slippage=sum(trade.slippage for trade in self.trades),
            funding=sum(trade.funding for trade in self.trades),
        )


@dataclass(slots=True)
class _Position:
    side: int
    units: float
    entry: float
    entry_index: int
    signal_index: int
    stop: float
    target: float
    fees: float
    slippage: float


def run_backtest(
    bars: Bars,
    signals: Signals,
    config: EngineConfig | None = None,
    funding: FundingSchedule | None = None,
) -> BacktestResult:
    config = config or EngineConfig()
    n = len(bars)
    if len(signals.side) != n:
        raise ValueError("señales y velas de distinta longitud")
    costs = config.frictions
    ranges = atr(bars.high, bars.low, bars.close, config.atr_period)
    cash = config.initial_capital
    equity = np.empty(n)
    trades: list[Trade] = []
    position: _Position | None = None
    pending: int | None = None  # vela en la que se generó la señal en espera
    blocked_until = 0

    def fill(price: float, direction: int, index: int, notional: float) -> tuple[float, float]:
        """Precio con slippage adverso; solo mira la vela anterior a la ejecución."""
        known = index - 1
        traded = float(bars.volume[known] * bars.close[known])
        share = notional / traded if traded > 0 else 1.0
        bps = costs.slippage_bps(float(ranges[known] / bars.close[known]), share)
        return price * (1 + direction * bps / 10_000), bps

    def close(index: int, price: float, reason: str, maker: bool = False) -> None:
        nonlocal cash, position, blocked_until
        assert position is not None  # noqa: S101
        side, units = position.side, position.units
        executed, slip = price, 0.0
        if not maker:
            executed, _ = fill(price, -side, index, units * price)
            slip = abs(executed - price) * units
        fee_bps = costs.maker_fee_bps if maker else costs.taker_fee_bps
        exit_fee = units * executed * fee_bps / 10_000
        start_ms = int(bars.open_ms[position.entry_index])
        at_open = reason in ("reversal", "time") or price == bars.open[index]
        end_ms = int(bars.open_ms[index]) if at_open else int(bars.close_ms[index])
        rate = funding.between(start_ms, end_ms) if funding else 0.0
        paid = side * rate * units * position.entry
        fees = position.fees + exit_fee
        pnl = side * units * (executed - position.entry) - fees - paid
        cash += pnl
        trades.append(
            Trade(
                side=side,
                signal_ms=int(bars.close_ms[position.signal_index]),
                entry_ms=start_ms,
                exit_ms=end_ms,
                entry=position.entry,
                exit=executed,
                notional=units * position.entry,
                pnl=pnl,
                fees=fees,
                slippage=position.slippage + slip,
                funding=paid,
                reason=reason,
            )
        )
        position = None
        blocked_until = index + config.cooldown_bars

    for i in range(n):
        # 1. Apertura: salidas por tiempo o señal contraria y entrada pendiente.
        if position is not None:
            reversed_ = pending is not None and signals.side[pending] == -position.side
            if i - position.entry_index >= config.max_holding_bars:
                close(i, float(bars.open[i]), "time")
            elif reversed_ and pending is not None and i > pending + config.extra_delay_bars:
                close(i, float(bars.open[i]), "reversal")
        if pending is not None and i > pending + config.extra_delay_bars:
            if position is None and i >= blocked_until and cash > 0:
                position = _open(bars, signals, ranges, config, trades, pending, i, cash, fill)
            pending = None
        # 2. Dentro de la vela: stop primero, luego objetivo.
        if position is not None:
            side = position.side
            open_, high, low = float(bars.open[i]), float(bars.high[i]), float(bars.low[i])
            adverse, favorable = (low, high) if side == 1 else (high, low)
            if side * (adverse - position.stop) <= 0:
                gapped = side * (open_ - position.stop) <= 0
                close(i, open_ if gapped else position.stop, "stop")
            elif side * (favorable - position.target) > 0:
                close(i, position.target, "target", maker=True)
        # 3. Cierre: valoración y nueva señal.
        floating = 0.0
        if position is not None:
            move = float(bars.close[i]) - position.entry
            floating = position.side * position.units * move - position.fees
        equity[i] = cash + floating
        if signals.side[i] != 0 and np.isfinite(ranges[i]):
            pending = i
    if position is not None:
        close(n - 1, float(bars.close[-1]), "end_of_data")
        equity[-1] = cash
    return BacktestResult(trades, equity, bars.interval_ms, config.initial_capital)


def _open(
    bars: Bars,
    signals: Signals,
    ranges: Floats,
    config: EngineConfig,
    trades: Sequence[Trade],
    signal: int,
    index: int,
    cash: float,
    fill: _Fill,
) -> _Position | None:
    side = int(signals.side[signal])
    price = float(bars.open[index])
    width = config.stop_atr * float(ranges[signal])
    stop = price - side * width
    if signals.stop is not None and np.isfinite(signals.stop[signal]):
        stop = float(signals.stop[signal])
    if side * (price - stop) <= 0:
        return None  # la apertura ya superó el stop: la señal quedó invalidada
    target = price + side * config.reward_risk * abs(price - stop)
    if signals.target is not None and np.isfinite(signals.target[signal]):
        target = float(signals.target[signal])
    if side * (target - price) <= 0:
        return None  # el objetivo ya se alcanzó antes de poder entrar
    notional = risk_capped_notional(cash, price, stop, config.risk_per_trade, config.max_leverage)
    if config.half_kelly:
        fraction = half_kelly_from_history([t.return_on_notional for t in trades])
        if fraction is not None:
            notional = min(cash * fraction, cash * config.max_leverage)
    if notional <= 0:
        return None
    executed, _ = fill(price, side, index, notional)
    units = notional / executed
    return _Position(
        side=side,
        units=units,
        entry=executed,
        entry_index=index,
        signal_index=signal,
        stop=stop,
        target=target,
        fees=notional * config.frictions.taker_fee_bps / 10_000,
        slippage=abs(executed - price) * units,
    )
