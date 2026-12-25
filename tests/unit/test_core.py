from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from pydantic import ValidationError
from websockets.asyncio.server import ServerConnection, serve

from src.core.cache import DailyBudgetBreaker, TTLCache
from src.core.clock import from_ms, to_ms
from src.core.http import HttpError, ResilientHttpClient, backoff_delay, parse_retry_after
from src.core.logging import JsonFormatter, correlation_id
from src.core.rate_limit import TokenBucketLimiter
from src.core.settings import Settings
from src.core.ws import ReconnectingWebSocket


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def client(handler: httpx.MockTransport, time: FakeTime) -> ResilientHttpClient:
    return ResilientHttpClient("https://example.test", transport=handler, sleep=time.sleep)


async def test_http_retries_then_succeeds() -> None:
    codes = iter([500, 503, 200])
    time = FakeTime()
    transport = httpx.MockTransport(lambda _: httpx.Response(next(codes), json={"ok": 1}))
    assert await client(transport, time).get_json("/x") == {"ok": 1}
    assert len(time.sleeps) == 2


async def test_http_gives_up_after_five_attempts() -> None:
    calls = 0

    def fail(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectTimeout("lento")

    with pytest.raises(HttpError, match="5 intentos"):
        await client(httpx.MockTransport(fail), FakeTime()).get_json("/x")
    assert calls == 5


async def test_http_honours_retry_after() -> None:
    replies = iter(
        [httpx.Response(429, headers={"retry-after": "17"}), httpx.Response(200, json=1)]
    )
    time = FakeTime()
    assert await client(httpx.MockTransport(lambda _: next(replies)), time).get_json("/x") == 1
    assert time.sleeps == [17.0]


async def test_http_does_not_retry_client_errors_or_bad_json() -> None:
    time = FakeTime()
    with pytest.raises(HttpError) as error:
        await client(httpx.MockTransport(lambda _: httpx.Response(404)), time).get_json("/x")
    assert error.value.status == 404
    with pytest.raises(HttpError, match="no JSON"):
        await client(
            httpx.MockTransport(lambda _: httpx.Response(200, text="<html>")), time
        ).get_json("/x")
    assert not time.sleeps


def test_retry_after_and_backoff_helpers() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    assert parse_retry_after("Thu, 01 Jan 2026 00:00:30 GMT", now) == 30
    assert parse_retry_after("Wed, 31 Dec 2025 00:00:00 GMT", now) == 0
    assert parse_retry_after("basura") is None
    assert parse_retry_after("nan") is None
    assert parse_retry_after(None) is None
    assert [backoff_delay(i, u=1.0) for i in range(4)] == [0.5, 1, 2, 4]
    assert backoff_delay(20, u=1.0) == 30
    assert backoff_delay(1, u=0.0) == 0.5


async def test_token_bucket_never_exceeds_rate() -> None:
    time = FakeTime()
    bucket = TokenBucketLimiter(10, capacity=5, clock=time.clock, sleep=time.sleep)
    for _ in range(105):
        await bucket.acquire()
    assert time.now == pytest.approx(10.0)
    with pytest.raises(ValueError):
        await bucket.acquire(6)
    with pytest.raises(ValueError):
        TokenBucketLimiter(0)


async def test_token_bucket_under_real_concurrency() -> None:
    bucket = TokenBucketLimiter(200, capacity=1)
    loop = asyncio.get_running_loop()
    start = loop.time()
    await asyncio.gather(*(bucket.acquire() for _ in range(41)))
    assert loop.time() - start >= 0.18


def test_ttl_cache_expires_and_is_bounded() -> None:
    time = FakeTime()
    cache: TTLCache[int] = TTLCache(10, max_items=2, clock=time.clock)
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1
    cache.set("c", 3)
    assert cache.get("b") is None  # el menos usado
    time.now = 10
    assert cache.get("a") is None


def test_budget_breaker_reserves_settles_and_resets() -> None:
    now = datetime(2026, 1, 1, 23, tzinfo=UTC)
    breaker = DailyBudgetBreaker(1.0, now=lambda: now)
    assert breaker.try_reserve(0.6)
    assert not breaker.try_reserve(0.6)
    breaker.settle(0.6, 0.1)
    assert breaker.try_reserve(0.6)
    assert breaker.spent_usd == pytest.approx(0.7)
    breaker.seed(5.0)
    assert not breaker.try_reserve(0.01)
    now += timedelta(hours=2)
    assert breaker.spent_usd == 0


def test_clock_round_trip_and_naive_rejection() -> None:
    assert from_ms(1_700_000_000_123).microsecond == 123_000
    assert to_ms(from_ms(1_700_000_000_123)) == 1_700_000_000_123
    with pytest.raises(ValueError):
        to_ms(datetime(2026, 1, 1))  # noqa: DTZ001


def test_json_log_contract() -> None:
    token = correlation_id.set("abc")
    record = logging.LogRecord("mod", logging.INFO, "f", 1, "hola %s", ("ñ",), None)
    record.event_type, record.latency_ms, record.fields = "e", 1.5, {"extra": 2}
    entry = json.loads(JsonFormatter().format(record))
    correlation_id.reset(token)
    assert entry["timestamp"].endswith("+00:00")
    assert {k: entry[k] for k in ("level", "module", "correlation_id", "event_type")} == {
        "level": "INFO",
        "module": "mod",
        "correlation_id": "abc",
        "event_type": "e",
    }
    assert (entry["latency_ms"], entry["message"], entry["extra"]) == (1.5, "hola ñ", 2)


def test_settings_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORS_ORIGINS", "https://a.test/, https://b.test")
    monkeypatch.setenv("DATABASE_URL", "postgres://u:secreto@h/db")
    settings = Settings(_env_file=None)
    assert settings.cors_origins == ["https://a.test", "https://b.test"]
    assert settings.async_database_url == "postgresql+asyncpg://u:secreto@h/db"
    assert "secreto" not in repr(settings)
    monkeypatch.setenv("CORS_ORIGINS", "*")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
    monkeypatch.setenv("CORS_ORIGINS", "")
    monkeypatch.setenv("TRADING_MODE", "live")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("code", [4002, 4003, 4008])
async def test_websocket_reconnects_and_answers_ping(code: int) -> None:
    seen: list[str] = []
    opened = 0

    async def server(ws: ServerConnection) -> None:
        nonlocal opened
        opened += 1
        seen.append(str(await ws.recv()))
        await ws.send("PING")
        seen.append(str(await ws.recv()))
        await ws.send(f"dato-{opened}")
        await ws.close(code)

    async def subscribe(ws: object) -> None:
        await ws.send("suscribir")  # type: ignore[attr-defined]

    async with serve(server, "127.0.0.1", 0) as running:
        port = running.sockets[0].getsockname()[1]
        stream = ReconnectingWebSocket(f"ws://127.0.0.1:{port}", subscribe, base_backoff=0.01)
        received = []
        async for message in stream.messages():
            received.append(message)
            if len(received) == 2:
                break
    assert received == ["dato-1", "dato-2"]
    assert seen == ["suscribir", "PONG"] * 2


async def test_websocket_sends_heartbeat_and_drops_idle_connection() -> None:
    beats: list[str] = []

    async def server(ws: ServerConnection) -> None:
        async for message in ws:
            beats.append(str(message))
            if len(beats) > 3:
                await ws.send("listo")

    async def subscribe(_: object) -> None: ...

    async with serve(server, "127.0.0.1", 0) as running:
        port = running.sockets[0].getsockname()[1]
        stream = ReconnectingWebSocket(
            f"ws://127.0.0.1:{port}",
            subscribe,
            heartbeat_seconds=0.02,
            idle_timeout=0.05,
            base_backoff=0.01,
        )
        async for message in stream.messages():
            assert message == "listo"
            break
    assert set(beats) == {"PING"}
    assert stream.connections >= 2  # se reabrió tras el silencio
