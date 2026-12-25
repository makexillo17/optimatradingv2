from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
import pytest

from src.connectors.polymarket import PolymarketAdapter, merge_fills, parse_book, parse_market
from src.core.clock import now_ms
from tests.fixtures.radar import DAY, T0, fill

RAW = {
    "id": "7",
    "conditionId": "c1",
    "question": "¿Sí?",
    "slug": "s",
    "description": "reglas completas",
    "clobTokenIds": '["yes1", "no1"]',
    "outcomes": '["Yes", "No"]',
    "outcomePrices": '["1", "0"]',
    "endDate": "2020-01-01T00:00:00Z",
    "closed": True,
    "orderPriceMinTickSize": 0.001,
    "negRisk": True,
    "negRiskMarketID": "grupo",
    "feesEnabled": True,
    "feeSchedule": {"rate": 0.05},
    "events": [{"id": "9", "slug": "ev"}],
}
SETTLED = {
    "condition_id": "c1",
    "status": "resolved",
    "payouts": [0, 1_000_000],
    "resolved_at": "2026-06-01T00:00:00Z",
}


def adapter(route: Callable[[httpx.Request], Any]) -> PolymarketAdapter:
    def handle(request: httpx.Request) -> httpx.Response:
        reply = route(request)
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    return PolymarketAdapter(transport=httpx.MockTransport(handle), poll_seconds=0)


def test_closed_market_is_not_resolved_without_a_resolution_record() -> None:
    item = parse_market(RAW, None)
    assert item.resolution_status == "unresolved" and item.payout("yes1") is None
    assert item.rules == "reglas completas" and item.negative_risk_group_id == "grupo"
    assert (item.tick_size, item.taker_fee_rate, item.event_id) == (0.001, 0.05, "9")


def test_official_payout_wins_over_displayed_prices() -> None:
    item = parse_market(RAW, SETTLED)
    assert item.resolution_status == "resolved"
    assert (item.payout("yes1"), item.payout("no1")) == (0.0, 1.0)


@pytest.mark.parametrize(
    ("record", "status", "payouts"),
    [
        ({"status": "proposed"}, "proposed", None),
        ({"status": "disputed"}, "challenged", None),
        ({"status": "resolved"}, "proposed", None),  # sin pago verificable
        ({"status": "resolved", "price": "69", "resolved_at": "1792980672"}, "proposed", None),
        (
            {"status": "resolved", "price": "0.5", "last_update_timestamp": "1792980672"},
            "resolved",
            (0.5, 0.5),
        ),
    ],
)
def test_resolution_states(record: dict[str, Any], status: str, payouts: object) -> None:
    item = parse_market(RAW, record)
    assert (item.resolution_status, item.payouts) == (status, payouts)


def test_partial_fills_of_one_transaction_are_merged() -> None:
    parts = [fill("BUY", 100, 0.4, 0, tx_hash="t"), fill("BUY", 300, 0.6, 0, tx_hash="t")]
    [one] = merge_fills(parts)
    assert (one.size, one.price) == (400, pytest.approx(0.55))
    assert len(merge_fills([*parts, fill("SELL", 1, 0.5, 0, tx_hash="t")])) == 2


def test_book_is_sorted_best_first() -> None:
    book = parse_book(
        {
            "timestamp": "5",
            "tick_size": "0.01",
            "bids": [{"price": "0.1", "size": "1"}, {"price": "0.4", "size": "2"}],
            "asks": [{"price": "0.9", "size": "1"}, {"price": "0.5", "size": "2"}],
        }
    )
    assert book.bids[0] == (0.4, 2) and book.asks[0] == (0.5, 2)
    assert book.mid == pytest.approx(0.45)


def trade(at: int, **extra: Any) -> dict[str, Any]:
    return {
        "proxy_wallet": "0xA",
        "transaction_hash": f"t{at}",
        "token_id": "yes1",
        "condition_id": "c1",
        "side": "BUY",
        "price": 0.5,
        "size": 200,
        "timestamp": (T0 + at) // 1000,
        **extra,
    }


async def test_history_includes_maker_fills_pages_and_splits() -> None:
    queries = []

    def route(request: httpx.Request) -> Any:
        path, params = request.url.path, request.url.params
        if path == "/v2/trades":
            queries.append(params)
            if "cursor" in params:
                return {"data": [trade(2_000)], "pagination": {"has_more": False}}
            rows = [trade(1_000), trade(1_000, proxy_wallet="0xotra", transaction_hash="z")]
            return {"data": rows, "pagination": {"has_more": True, "next_cursor": "n"}}
        if path == "/v2/activity":
            split = params["type"] == "SPLIT"
            row = trade(500, type="SPLIT", token_id="", side="", transaction_hash="sp")
            return {"data": [row] if split else [], "pagination": {"has_more": False}}
        if path == "/markets":
            return [RAW] if params["closed"] == "true" else []
        return {"data": [SETTLED]}

    api = adapter(route)
    fills = await api.fetch_historical_fills("0xa", T0, T0 + DAY)
    await api.aclose()
    assert all(q["taker_only"] == "false" for q in queries) and len(queries) == 2
    assert [f.kind for f in fills] == ["split", "split", "trade", "trade"]
    assert {f.address for f in fills} == {"0xa"}
    assert {f.price for f in fills if f.kind == "split"} == {0.5}


async def test_one_invalid_id_does_not_lose_the_whole_batch() -> None:
    def route(request: httpx.Request) -> Any:
        if request.url.path == "/markets":
            if request.url.params["closed"] == "false":
                return []
            return [{**RAW, "conditionId": c} for c in ("c1", "mala", "c3")]
        ids = request.url.params["condition"].split(",")
        if "mala" in ids:
            return httpx.Response(400, json={"error": "invalid"})
        return {"data": [{**SETTLED, "condition_id": c} for c in ids]}

    api = adapter(route)
    found = await api.fetch_market_metadata(["c1", "mala", "c3"])
    await api.aclose()
    states = {k: v.resolution_status for k, v in found.items()}
    assert states == {"c1": "resolved", "mala": "unresolved", "c3": "resolved"}


async def test_price_series_is_requested_in_15_day_windows() -> None:
    spans = []

    def route(request: httpx.Request) -> Any:
        start, end = int(request.url.params["start"]), int(request.url.params["end"])
        spans.append(end - start)
        rows = [{"timestamp": start, "price": 0.4}, {"timestamp": end, "price": 0.5}]
        return {"data": rows, "pagination": {"has_more": False}}

    api = adapter(route)
    series = await api.fetch_market_price_series("yes1", T0, T0 + 40 * DAY)
    await api.aclose()
    assert len(spans) == 3 and max(spans) <= 15 * 86_400
    assert (series.times_ms[1:] > series.times_ms[:-1]).all()
    assert series.at(T0 - 1, DAY) is None


async def test_old_history_falls_back_to_the_resolution_the_venue_keeps() -> None:
    def route(request: httpx.Request) -> Any:
        coarse = request.url.params["bucket_seconds"] == "10800"
        rows = [{"timestamp": int(request.url.params["start"]), "price": 0.3}] if coarse else []
        return {"data": rows, "pagination": {"has_more": False}}

    api = adapter(route)
    old = now_ms() - 100 * DAY
    assert len((await api.fetch_market_price_series("yes1", old, old + DAY)).prices) == 1
    recent = now_ms() - 5 * DAY
    assert len((await api.fetch_market_price_series("yes1", recent, recent + DAY)).prices) == 0
    await api.aclose()


async def test_stream_survives_failures_and_reloads_addresses() -> None:
    watched = {"0xa", "0xrota"}

    def route(request: httpx.Request) -> Any:
        if request.url.params["user"] == "0xrota":
            return httpx.Response(400, json={})
        return {"data": [trade(0)], "pagination": {"has_more": False}}

    api = adapter(route)
    received = []
    async for event in api.stream_entity_events(lambda: watched):
        received.append(event)
        if len(received) == 2:
            break
    await api.aclose()
    assert received[0] == received[1]  # el solapamiento reentrega; el consumidor deduplica


async def test_tape_reports_from_when_it_is_complete() -> None:
    def route(request: httpx.Request) -> Any:
        page = int(request.url.params.get("cursor", "0"))
        rows = [trade((20 - 10 * page - i) * 60_000) for i in range(3)]
        return {"data": rows, "pagination": {"has_more": page < 5, "next_cursor": str(page + 1)}}

    api = adapter(route)
    fills, covered = await api.fetch_tape("c1", T0 + 9 * 60_000, 50, 10)
    assert covered == T0 + 9 * 60_000 and len(fills) == 6
    fills, covered = await api.fetch_tape("c1", T0 - DAY, 50, 2)
    # Se agotaron las páginas: solo está completa desde la última descargada.
    assert covered == T0 + 8 * 60_000 + 1_000 - T0 % 1_000
    await api.aclose()


async def test_hourly_volume_drops_the_truncated_hour() -> None:
    truncated = False

    def route(_: httpx.Request) -> Any:
        rows = [trade(-i * 3_600_000) for i in (0, 0, 1, 2)]
        return {"data": rows, "pagination": {"has_more": truncated}}

    api = adapter(route)
    volume = await api.fetch_hourly_volume("c1", T0 + 1_000)
    assert volume is not None and volume.tolist() == [100, 100, 200]
    truncated = True
    volume = await api.fetch_hourly_volume("c1", T0 + 1_000)
    assert volume is not None and volume.tolist() == [100, 200]
    await api.aclose()
