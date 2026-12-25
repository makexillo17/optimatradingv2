from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from typing import Any

import numpy as np
import pytest

from src.anemona import walk_forward as wf
from src.anemona.walk_forward_report import render_markdown, verdict
from src.connectors.base import Fill
from tests.fixtures.radar import DAY, HOUR, T0, episode, fill, market, resolved

MIN = 60_000


def tape(*trades: Fill, covered: int = -10 * DAY) -> wf.Tape:
    return wf.Tape.build(trades, "yes1", T0 + covered)


def busy(price: float = 0.5, until: int = 3 * DAY, size: float = 4_000) -> list[Fill]:
    """Compra y venta taker cada 5 minutos, con un centavo de diferencial."""
    rows = []
    for at in range(-DAY, until, 5 * MIN):
        rows.append(fill("BUY", size, price + 0.005, at))
        rows.append(fill("SELL", size, price - 0.005, at + MIN))
    return rows


def signal(fold: int = 0, actor: str = "a", **extra: Any) -> wf.Signal:
    values = {"market_symbol": "yes1", "condition_id": "c1", **extra}
    info = values.pop("market", market("1"))
    return wf.Signal(fold, actor, episode(0, **values), info)


def test_folds_have_no_overlap_between_out_of_sample_windows() -> None:
    folds = wf.make_folds(T0, 4)
    assert folds[-1].oos_end_ms == T0
    for a, b in pairwise(folds):
        assert a.oos_end_ms == b.split_ms
    for f in folds:
        assert f.split_ms - f.discovery_start_ms == 90 * DAY
        assert f.oos_end_ms - f.split_ms == 30 * DAY


def test_complementary_token_trades_are_expressed_in_this_token() -> None:
    t = tape(
        fill("BUY", 100, 0.6, 0),
        fill("SELL", 100, 0.45, 1_000, market_symbol="no1"),
        fill("BUY", 100, 0.41, 2_000, market_symbol="no1"),
    )
    assert t.prices == pytest.approx([0.6, 0.55, 0.59])
    assert t.lifts_ask.tolist() == [True, True, False]


def test_execution_uses_first_later_trade_on_the_same_side() -> None:
    t = tape(
        fill("BUY", 1e6, 0.50, 0),
        fill("SELL", 1e6, 0.52, 3 * MIN),
        fill("BUY", 1e6, 0.55, 4 * MIN),
    )
    done = wf.execute(t, T0 + 3 * MIN, True, 100, 0.01)
    assert done is not None and done.observed and done.timestamp_ms == T0 + 4 * MIN
    assert 0.55 <= done.price < 0.551
    # Sin comprador posterior en una hora: último precio conocido más medio diferencial.
    late = wf.execute(t, T0 + 5 * MIN, True, 100, 0.01)
    assert late is not None and not late.observed and late.price > 0.55
    assert wf.execute(t, T0 - 1, False, 100, 0.01) is not None
    assert wf.execute(tape(), T0, True, 100, 0.01) is None


def test_impact_grows_with_size_and_is_capped_without_volume() -> None:
    t = tape(*busy())
    small, large = (wf.impact(t, T0, usd) for usd in (100, 10_000))
    assert 0 < small < large <= wf.MAX_IMPACT
    assert large == pytest.approx(10 * small)
    assert wf.impact(tape(), T0, 100) == wf.MAX_IMPACT


def test_costs_only_reduce_the_result() -> None:
    t = tape(*busy())
    s = signal(close_reason="sold", sold=200.0, proceeds=100.0)
    theory = wf.theoretical_trade(s, t, T0 + 3 * DAY)
    real = wf.realistic_trade(s, t, 180_000, T0 + 3 * DAY)
    assert theory is not None and real is not None
    assert theory.net_return == pytest.approx(0)
    assert real.exit_kind == "sold" and real.entry > real.exit
    # 0,05 · p · (1 - p) por acción a cada lado: en torno al 2,5 % del nocional por operación.
    assert real.fee_return == pytest.approx(0.05, rel=0.1)
    assert real.net_return < real.gross_return < 0


def test_resolution_pays_out_without_exit_fee() -> None:
    won = resolved("1", 1.0, 2 * DAY)
    s = signal(market=won, held=2 * DAY, close_reason="resolved")
    real = wf.realistic_trade(s, tape(*busy()), 60_000, T0 + 3 * DAY)
    assert real is not None and real.exit_kind == "resolved" and real.exit == 1.0
    assert real.fee_return == pytest.approx(0.05 * (1 - real.entry))
    early = signal(market=resolved("1", 1.0, MIN), held=MIN, close_reason="resolved")
    assert wf.realistic_trade(early, tape(*busy()), 60_000, T0 + DAY) is None


def test_open_position_is_marked_at_last_known_price() -> None:
    real = wf.realistic_trade(signal(held=None), tape(*busy()), 60_000, T0 + 2 * DAY)
    assert real is not None and real.exit_kind == "marked" and real.closed_ms == T0 + 2 * DAY
    assert real.exit <= 0.5


def test_context_ignores_everything_after_the_decision() -> None:
    rows = busy()
    at = T0 + 180_000
    changed = [replace(f, price=0.95) if f.timestamp_ms > at else f for f in rows]
    s = signal()
    assert wf.context_allows(s, tape(*rows), 180_000) == (True, [])
    assert wf.context_allows(s, tape(*changed), 180_000) == (True, [])
    a, b = (wf.context_view(tape(*x), at, 0.01) for x in (rows, changed))
    assert (a.prices == b.prices).all() and a.book == b.book
    assert a.times_ms[-1] == at


def test_context_blocks_late_chase_and_dead_markets() -> None:
    jump = [replace(f, price=0.8) if f.timestamp_ms >= T0 - 10 * MIN else f for f in busy()]
    assert "OVEREXTENDED_KALMAN" in wf.context_allows(signal(), tape(*jump), 60_000)[1]
    quiet = tape(fill("BUY", 100, 0.5, -5 * HOUR))
    assert "LOW_LIQUIDITY" in wf.context_allows(signal(), quiet, 60_000)[1]


def trade(opened: int, pnl: float, **extra: Any) -> wf.Trade:
    values: dict[str, Any] = {
        "fold": 0,
        "actor": "a",
        "event": f"e{opened}",
        "token": f"t{opened}",
        "opened_ms": T0 + opened,
        "closed_ms": T0 + opened + HOUR,
        "entry": 0.5,
        "exit": 0.5,
        "gross_return": pnl,
        "fee_return": 0.0,
        "stake_usd": 1_000.0,
        "exit_kind": "sold",
        "observed": True,
    }
    return wf.Trade(**{**values, **extra})


def test_governor_halves_then_pauses_and_resets_per_fold() -> None:
    items = [trade(i * DAY, -0.6) for i in range(4)] + [trade(9 * DAY, 0.1, fold=1)]
    sizes = [(t.fold, t.stake_usd) for t in wf.apply_governor(items, 10_000)]
    # -6 % reduce a la mitad; 10 % de 9.400 a la mitad son 470; -8,8 %; después, -11,5 % y pausa.
    assert sizes[0] == (0, 1_000) and sizes[1] == (0, pytest.approx(470))
    assert [f for f, _ in sizes] == [0, 0, 0, 1]
    assert sizes[-1] == (1, 1_000)


def test_governor_does_not_use_results_before_they_are_known() -> None:
    items = [trade(0, -5.0, closed_ms=T0 + 10 * DAY), trade(DAY, 0.1)]
    assert [t.stake_usd for t in wf.apply_governor(items, 10_000)] == [1_000, 1_000]


def test_governor_caps_one_event_and_ignores_repeated_thesis() -> None:
    same = {"event": "e", "closed_ms": T0 + DAY, "stake_usd": 600.0}
    items = [
        trade(0, 0.1, token="x", **same),
        trade(MIN, 0.1, token="x", actor="b", **same),
        trade(2 * MIN, 0.1, token="y", **same),
    ]
    assert [t.stake_usd for t in wf.apply_governor(items, 10_000)] == [600, 400]


def test_filter_outcome_counts_only_blocked_losers_as_success() -> None:
    items = [trade(0, -0.5, allowed=False), trade(1, 0.2, allowed=False), trade(2, 0.1)]
    result = wf.filter_outcome(items)
    assert (result.blocked, result.avoided_losers_share) == (2, 0.5)
    assert result.blocked_expectancy == pytest.approx(-0.15)
    assert wf.filter_outcome([]).avoided_losers_share is None


def test_summary_matches_hand_calculation() -> None:
    items = [trade(0, 0.2), trade(DAY, -0.1)]
    s = wf.summarize(items, T0, T0 + 4 * DAY, 10_000)
    assert s is not None
    returns = np.array([0.02, -0.01, 0, 0])
    assert s.sharpe == pytest.approx(returns.mean() / returns.std(ddof=1) * 365**0.5)
    assert s.max_drawdown == pytest.approx(0.01 / 1.02)
    assert (s.profit_factor, s.expectancy) == (pytest.approx(2), pytest.approx(0.05))
    assert s.expectancy_ci95 is None and wf.summarize([], T0, T0 + DAY, 1) is None


def test_interval_treats_one_event_as_one_observation() -> None:
    rng = np.random.default_rng(1)
    values = rng.normal(0.02, 0.3, 40)
    spread = [trade(i, float(v)) for i, v in enumerate(values)]
    copied = [
        trade(i * 100 + j, float(v), event=f"e{i}") for i, v in enumerate(values) for j in range(9)
    ]
    a, b = wf.clustered_interval(spread), wf.clustered_interval(copied)
    assert a is not None and b is not None
    assert b[1] - b[0] == pytest.approx(a[1] - a[0], rel=0.01)


def full_report() -> dict[str, Any]:
    folds = wf.make_folds(T0 + 30 * DAY, 1)
    t = tape(*busy())
    items = [
        signal(opened=i * HOUR, close_reason="sold", held=HOUR, sold=200.0, proceeds=100.0)
        for i in range(1, 6)
    ]
    late = replace(t, covered_from_ms=T0 + 3 * HOUR)
    report = wf.evaluate(items, items[:2], {"yes1": late}, folds, T0 + 3 * DAY)
    return {
        **report,
        "as_of": "2026-12-25",
        "generated_at": "2026-12-25",
        "folds": [{"split": "2026-11-01", "oos_end": "2026-12-01"}],
        "parameters": {"latencies_s": wf.LATENCIES_S},
        "selection": [{"sampled": 9, "eligible": 5, "selected": 1, "signals": 5}],
    }


def test_all_strategies_share_the_signals_with_complete_tape() -> None:
    report = full_report()
    assert (report["signals"], report["signals_with_tape"]) == (5, 3)
    assert report["strategies"]["A"]["trades"] == report["strategies"]["B@180s"]["trades"] == 3
    assert report["strategies"]["control_B@180s"] is None
    text = render_markdown(report)
    assert "NO CUMPLE" in text and "3 de 5" in text


@pytest.mark.parametrize(
    ("sharpe", "interval", "expected"),
    [
        (1.0, [0.1, 0.2], "NO CUMPLE"),
        (2.0, [-0.1, 0.2], "NO CONCLUYENTE"),
        (2.0, None, "NO CONCLUYENTE"),
        (2.0, [0.1, 0.2], "CUMPLE"),
    ],
)
def test_verdict_needs_both_sharpe_and_significance(
    sharpe: float, interval: list[float] | None, expected: str
) -> None:
    final = {"sharpe": sharpe, "expectancy_ci95": interval}
    report = {"primary_latency_s": 180, "strategies": {"D@180s": final}}
    assert verdict(report).startswith(expected)
