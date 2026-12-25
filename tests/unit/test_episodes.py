from __future__ import annotations

from dataclasses import replace

import pytest

from src.anemona.bot_filters import classify, trades_per_day, two_sided_share
from src.anemona.episode_builder import PositionTracker, build_episodes, compute_markouts
from src.connectors.base import PriceSeries
from tests.fixtures.radar import DAY, HOUR, T0, episode, fill, market, resolved, series

FAR = T0 + 100 * DAY


def test_fifo_round_turn_with_add_and_trim() -> None:
    tracker = PositionTracker("yes")
    fills = [
        fill("BUY", 100, 0.40, 0),
        fill("BUY", 100, 0.60, 1),
        fill("SELL", 150, 0.70, 2),
        fill("SELL", 50, 0.50, 3),
        fill("BUY", 100, 0.30, 4),
    ]
    assert [tracker.apply(f) for f in fills] == ["open", "add", "trim", "close", "open"]
    first, second = tracker.episodes
    assert first.avg_entry == pytest.approx(0.50)
    # FIFO: 100 x (0,70 - 0,40) + 50 x (0,70 - 0,60) + 50 x (0,50 - 0,60)
    assert first.realized_pnl == pytest.approx(30 + 5 - 5)
    assert first.avg_exit == pytest.approx((150 * 0.7 + 50 * 0.5) / 200)
    assert first.fills_count == 4 and first.close_reason == "sold"
    assert not second.is_closed


def test_position_held_to_resolution_uses_the_official_payout() -> None:
    fills = [fill("BUY", 200, 0.40, 0)]
    for payout, pnl in ((1.0, 120), (0.0, -80), (0.5, 20)):
        [item] = build_episodes(fills, {"c1": resolved("1", payout, DAY)}, FAR)
        assert item.realized_pnl == pytest.approx(pnl)
        assert item.close_reason == "resolved" and item.holding_seconds == 86_400


@pytest.mark.parametrize("status", ["unresolved", "proposed", "challenged", "cancelled"])
def test_end_time_alone_never_settles(status: str) -> None:
    pending = market("1", resolution_status=status, end_time_ms=T0 + 1)
    [item] = build_episodes([fill("BUY", 200, 0.4, 0)], {"c1": pending}, FAR)
    assert not item.is_closed and item.realized_pnl == 0


def test_resolution_is_invisible_before_it_happens() -> None:
    markets = {"c1": resolved("1", 1.0, 2 * DAY)}
    [item] = build_episodes([fill("BUY", 200, 0.4, 0)], markets, T0 + DAY)
    assert not item.is_closed
    late = [fill("BUY", 200, 0.4, 0), fill("SELL", 200, 0.9, 3 * DAY)]
    [item] = build_episodes(late, markets, T0 + DAY)
    assert not item.is_closed


def test_sale_without_known_purchase_is_not_a_profit() -> None:
    assert build_episodes([fill("SELL", 500, 0.9, 0)], {}, FAR) == []
    [item] = build_episodes([fill("BUY", 200, 0.5, 0), fill("SELL", 500, 0.9, 1)], {}, FAR)
    assert item.incomplete and item.realized_pnl == pytest.approx(80)


def test_dust_applies_to_the_episode_not_to_each_fill() -> None:
    small = [fill("BUY", 60, 0.5, i) for i in range(3)]
    [item] = build_episodes(small, {}, FAR)
    assert item.cost == pytest.approx(90)
    assert build_episodes(small[:1], {}, FAR) == []


def test_split_and_merge_open_and_close_both_outcomes() -> None:
    legs = [
        fill(side, 200, 0.5, at, tx_hash=kind, market_symbol=token, kind=kind)
        for side, at, kind in (("BUY", 0, "split"), ("SELL", 9, "merge"))
        for token in ("yes1", "no1")
    ]
    items = build_episodes(legs, {"c1": market()}, FAR)
    assert {i.direction for i in items} == {"yes", "no"}
    assert all(i.is_closed and i.realized_pnl == 0 for i in items)


def test_same_timestamp_processes_purchases_first() -> None:
    pair = [fill("SELL", 200, 0.6, 5), fill("BUY", 200, 0.5, 5)]
    [item] = build_episodes(pair, {}, FAR)
    assert item.is_closed and item.realized_pnl == pytest.approx(20)


def test_markouts_are_causal_and_use_payout_after_resolution() -> None:
    [item] = build_episodes([fill("BUY", 200, 0.40, 0)], {}, FAR)
    prices = series([0.40 + 0.01 * i for i in range(30)])
    marks = compute_markouts(item, prices, None, T0 + 6 * HOUR)
    assert marks["1h"] == pytest.approx(0.41 / 0.40 - 1)
    assert marks["6h"] == pytest.approx(0.46 / 0.40 - 1)
    assert marks["24h"] is None and marks["7d"] is None  # todavía no han ocurrido
    settled = compute_markouts(item, prices, resolved("1", 1.0, 20 * HOUR), FAR)
    assert settled["24h"] == pytest.approx(1.5)


def test_stale_or_missing_prices_give_no_markout() -> None:
    [item] = build_episodes([fill("BUY", 200, 0.40, 0)], {}, FAR)
    assert compute_markouts(item, series([0.4, 0.4]), None, FAR)["24h"] is None
    assert set(compute_markouts(item, PriceSeries.empty(), None, FAR).values()) == {None}


def test_high_frequency_and_short_holding_are_bots() -> None:
    busy = [fill("BUY", 200, 0.5, i * HOUR // 2) for i in range(100)]
    assert trades_per_day(busy) > 25
    assert "high_frequency" in classify("0xa", busy, []).reasons
    calm = [fill("BUY", 200, 0.5, i * DAY) for i in range(5)]
    assert not classify("0xa", calm, [episode(1, held=300_000)]).is_bot
    assert classify("0xa", calm, [episode(1, held=299_000)]).reasons == ("short_holding",)
    assert trades_per_day([]) == 0


def test_two_sided_arbitrage_and_infrastructure() -> None:
    both = [
        replace(episode(1, i * DAY), condition_id=f"c{i}", market_symbol=f"{side}{i}")
        for i in range(4)
        for side in ("yes", "no")
    ]
    assert two_sided_share(both) == 1
    assert "two_sided_arbitrage" in classify("0xa", [], both).reasons
    apart = [
        replace(both[0], closed_at_ms=T0 + 1),
        replace(both[1], opened_at_ms=T0 + 2),
    ]
    assert two_sided_share(apart) == 0
    assert classify("0xA", [], [], ["0xa"]).reasons == ("infrastructure_address",)
