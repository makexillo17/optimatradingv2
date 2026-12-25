from __future__ import annotations

import numpy as np
import pytest

from src.optima_quant import metrics
from src.optima_quant.backtest_engine import (
    NO_FRICTIONS,
    EngineConfig,
    Frictions,
    FundingSchedule,
    Signals,
    run_backtest,
)
from src.optima_quant.market_data import DataValidationError, make_bars
from src.optima_quant.risk_sizing import (
    half_kelly_from_history,
    kelly_fraction,
    risk_capped_notional,
)
from src.optima_quant.strategies import MODULES
from tests.fixtures.series import HOUR, bars_from, flat_bars, random_bars


def one_signal(size: int, at: int, side: int, stop: float, target: float) -> Signals:
    sides = np.zeros(size, dtype=np.int8)
    sides[at] = side
    stops, targets = np.full(size, np.nan), np.full(size, np.nan)
    stops[at], targets[at] = stop, target
    return Signals(sides, stops, targets)


FREE = EngineConfig(frictions=NO_FRICTIONS, risk_per_trade=0.05)


def test_entry_is_next_open_not_signal_close() -> None:
    cols = flat_bars(30)
    cols["close"][20] = 100.9
    cols["open"][21], cols["high"][21] = 101.5, 102.0
    result = run_backtest(bars_from(cols), one_signal(30, 20, 1, 95, 110), FREE)
    trade = result.trades[0]
    assert trade.entry == 101.5
    assert trade.entry_ms == 21 * HOUR and trade.signal_ms == 21 * HOUR


def test_delay_postpones_the_entry() -> None:
    config = EngineConfig(frictions=NO_FRICTIONS, extra_delay_bars=2)
    result = run_backtest(bars_from(flat_bars(30)), one_signal(30, 20, 1, 95, 110), config)
    assert result.trades[0].entry_ms == 23 * HOUR


def test_stop_wins_when_bar_touches_both_levels() -> None:
    cols = flat_bars(30)
    cols["high"][22], cols["low"][22] = 106.0, 94.0
    trade = run_backtest(bars_from(cols), one_signal(30, 20, 1, 95, 105), FREE).trades[0]
    assert (trade.reason, trade.exit) == ("stop", 95.0)


@pytest.mark.parametrize(("side", "stop", "target", "gap"), [(1, 95, 120, 90), (-1, 105, 80, 110)])
def test_gap_through_stop_fills_at_open(side: int, stop: float, target: float, gap: float) -> None:
    cols = flat_bars(30)
    for name in ("open", "close"):
        cols[name][22:] = gap
    cols["high"][22:], cols["low"][22:] = gap + 1, gap - 1
    trade = run_backtest(bars_from(cols), one_signal(30, 20, side, stop, target), FREE).trades[0]
    assert (trade.reason, trade.exit) == ("stop", float(gap))


def test_target_requires_trading_through_the_level() -> None:
    cols = flat_bars(30)
    cols["high"][22] = 105.0
    touched = run_backtest(bars_from(cols), one_signal(30, 20, 1, 95, 105), FREE).trades[0]
    assert touched.reason == "end_of_data"
    cols["high"][22] = 105.1
    crossed = run_backtest(bars_from(cols), one_signal(30, 20, 1, 95, 105), FREE).trades[0]
    assert (crossed.reason, crossed.exit) == ("target", 105.0)


def test_signal_invalidated_when_open_is_beyond_stop() -> None:
    cols = flat_bars(30)
    for name in ("open", "close"):
        cols[name][21:] = 90.0
    cols["high"][21:], cols["low"][21:] = 91.0, 89.0
    assert not run_backtest(bars_from(cols), one_signal(30, 20, 1, 95, 110), FREE).trades


def test_frictions_match_hand_calculation() -> None:
    frictions = Frictions(2.0, 5.0, 3.0, 0.0, 0.0)
    config = EngineConfig(frictions=frictions, risk_per_trade=0.05, max_holding_bars=3)
    trade = run_backtest(bars_from(flat_bars(30)), one_signal(30, 20, 1, 95, 110), config).trades[0]
    units = 10_000 / (100 * 1.0003)
    fees = 10_000 * 5e-4 + units * 100 * 0.9997 * 5e-4
    assert trade.notional == pytest.approx(10_000)
    assert trade.fees == pytest.approx(fees)
    assert trade.pnl == pytest.approx(units * (99.97 - 100.03) - fees)
    assert trade.slippage == pytest.approx(units * 0.06)


def test_funding_is_paid_by_longs_and_received_by_shorts() -> None:
    funding = FundingSchedule(np.array([0, 22, 24, 40]) * HOUR, np.array([9.0, 0.001, 0.002, 9.0]))
    config = EngineConfig(frictions=NO_FRICTIONS, risk_per_trade=0.05, max_holding_bars=4)
    bars = bars_from(flat_bars(50))
    long = run_backtest(bars, one_signal(50, 20, 1, 95, 110), config, funding).trades[0]
    short = run_backtest(bars, one_signal(50, 20, -1, 105, 90), config, funding).trades[0]
    assert long.pnl == pytest.approx(-30.0)
    assert short.pnl == pytest.approx(30.0)


def test_slippage_grows_with_atr_and_participation_and_is_capped() -> None:
    costs = Frictions()
    assert costs.slippage_bps(0.02, 0.0) > costs.slippage_bps(0.01, 0.0)
    assert costs.slippage_bps(0.01, 0.5) > costs.slippage_bps(0.01, 0.1)
    assert costs.slippage_bps(10, 1) == costs.max_slippage_bps


@pytest.mark.parametrize("name", list(MODULES))
def test_future_bars_do_not_change_past_trades(name: str) -> None:
    bars = random_bars(600, seed=11)
    cut = 450
    whole = run_backtest(bars, MODULES[name](bars))
    part_bars = bars.slice(0, cut)
    part = run_backtest(part_bars, MODULES[name](part_bars))
    limit = int(part_bars.close_ms[-1])
    closed = [t for t in part.trades if t.reason != "end_of_data"]
    assert closed == [t for t in whole.trades if t.exit_ms <= limit][: len(closed)]
    np.testing.assert_allclose(whole.equity[: cut - 1], part.equity[: cut - 1])


def test_equity_reconciles_with_trades() -> None:
    bars = random_bars(900, seed=4)
    result = run_backtest(bars, MODULES["kalman"](bars))
    assert len(result.trades) > 10
    assert result.equity[-1] == pytest.approx(10_000 + sum(t.pnl for t in result.trades))


def test_no_signals_leaves_capital_untouched() -> None:
    performance = run_backtest(random_bars(50), Signals(np.zeros(50, dtype=np.int8))).performance()
    assert performance.trades == 0
    assert (performance.total_return, performance.sharpe, performance.profit_factor) == (0, 0, 0)


def test_kelly_and_risk_cap() -> None:
    assert kelly_fraction(0.6, 1.0) == pytest.approx(0.2)
    assert kelly_fraction(0.4, 1.0) == 0.0
    assert kelly_fraction(0.9, 0.0) == 0.0
    assert half_kelly_from_history([0.01] * 5) is None
    assert half_kelly_from_history([0.01] * 20) == 0.5
    assert half_kelly_from_history([-0.01] * 20) == 0.0
    assert half_kelly_from_history([0.01] * 12 + [-0.01] * 8) == pytest.approx(0.1)
    assert risk_capped_notional(1000, 100, 98, 0.01) == pytest.approx(500)
    assert risk_capped_notional(1000, 100, 99.99, 0.01) == 1000
    assert risk_capped_notional(1000, 100, 100, 0.01) == 0


def test_metrics_edge_cases() -> None:
    empty = np.array([])
    assert metrics.profit_factor(empty) == 0
    assert metrics.profit_factor(np.array([5.0])) == 4.0
    assert metrics.profit_factor(np.array([6.0, -2.0])) == 3.0
    assert metrics.max_drawdown(empty) == 0
    assert metrics.max_drawdown(np.array([100.0, 120.0, 90.0, 130.0])) == pytest.approx(0.25)
    assert metrics.sharpe(np.full(10, 0.01), 365) == 0
    assert metrics.sortino(np.full(10, 0.01), 365) == 0
    assert metrics.sharpe(np.array([0.01, 0.03]), 1) == pytest.approx(2**0.5)


@pytest.mark.parametrize(
    ("column", "value"),
    [("close", np.nan), ("open", np.inf), ("low", 0.0), ("low", -1.0), ("volume", -1.0)],
)
def test_invalid_values_are_rejected(column: str, value: float) -> None:
    cols = flat_bars(10)
    cols[column][4] = value
    with pytest.raises(DataValidationError):
        bars_from(cols)


def test_time_order_and_gaps() -> None:
    cols = flat_bars(4)

    def build(hours: list[float]) -> object:
        times = (np.array(hours) * HOUR).astype(np.int64)
        return make_bars(times, *cols.values(), HOUR)

    for broken in ([0, 1, 1, 2], [0, 2, 1, 3], [0, 1, 2.5, 3.5]):
        with pytest.raises(DataValidationError):
            build(broken)
    gaps = build([0, 1, 5, 6]).gaps  # type: ignore[attr-defined]
    assert [(g.after_ms, g.missing_bars) for g in gaps] == [(HOUR, 3)]


def test_closed_as_of_hides_the_forming_bar() -> None:
    bars = bars_from(flat_bars(10))
    assert len(bars.closed_as_of(5 * HOUR - 1)) == 4
    assert len(bars.closed_as_of(5 * HOUR)) == 5
