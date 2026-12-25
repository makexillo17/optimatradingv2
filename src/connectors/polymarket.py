"""Adaptador de solo lectura de Polymarket: Gamma, Data API v2 y CLOB. No usa clave."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator, Callable, Collection, Iterable, Sequence
from datetime import UTC, datetime
from typing import Any

import httpx
import numpy as np
from websockets.asyncio.client import ClientConnection

from src.connectors.base import (
    BaseVenueAdapter,
    Fill,
    MarketMetadata,
    PriceSeries,
    ResolutionStatus,
)
from src.core.clock import DAY_MS, HOUR_MS, now_ms, to_ms
from src.core.connector_status import connector_registry
from src.core.http import HttpError, ResilientHttpClient
from src.core.logging import log_event
from src.core.rate_limit import TokenBucketLimiter
from src.core.ws import ReconnectingWebSocket
from src.optima_quant.context_service import BookSnapshot
from src.optima_quant.market_data import Floats

logger = logging.getLogger(__name__)

VENUE = "polymarket"
MARKET_WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
PAGE = 1000
PRICE_SPAN_MS = 15 * DAY_MS  # máximo por petición que admite /v2/prices-history
HOURLY_HISTORY_MS = 60 * DAY_MS  # antes de esto puede quedar solo una resolución de 3 h
CONDITION_BATCH = 20
BOOK_BATCH = 100


def _series(points: dict[int, float]) -> PriceSeries:
    times = sorted(points)
    return PriceSeries(
        np.array(times, dtype=np.int64), np.array([points[t] for t in times], dtype=np.float64)
    )


def _json_list(value: Any) -> list[Any]:
    """Gamma devuelve listas codificadas como cadena JSON."""
    if isinstance(value, str):
        value = json.loads(value) if value else []
    return value if isinstance(value, list) else []


def _iso_ms(value: Any) -> int | None:
    if not value:
        return None
    text = str(value)
    if text.isdigit():
        return int(text) * 1000
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return to_ms(parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC))


def _resolution_status(value: Any) -> ResolutionStatus:
    text = str(value or "").lower()
    if text in ("resolved", "settled"):
        return "resolved"
    if "disput" in text or "challeng" in text:
        return "challenged"
    if "propos" in text:
        return "proposed"
    return "cancelled" if "cancel" in text else "unresolved"


def _may_be_resolving(raw: dict[str, Any]) -> bool:
    return bool(raw.get("closed") or raw.get("umaResolutionStatus"))


def parse_market(raw: dict[str, Any], resolution: dict[str, Any] | None) -> MarketMetadata:
    """La resolución sale del registro de resoluciones, nunca de la fecha de cierre."""
    events = raw.get("events") or []
    event = events[0] if events else {}
    tokens = tuple(str(t) for t in _json_list(raw.get("clobTokenIds")))
    status = _resolution_status(raw.get("umaResolutionStatus"))
    payouts: tuple[float, ...] | None = None
    resolved_at: int | None = None
    if resolution is not None:
        status = _resolution_status(resolution.get("status"))
        if status == "resolved":
            if resolution.get("payouts"):
                payouts = tuple(float(p) / 1e6 for p in resolution["payouts"])
            else:  # registros UMA antiguos: `price` es el pago del primer resultado
                try:
                    first = float(resolution["price"])
                except (KeyError, TypeError, ValueError):
                    first = -1.0
                if 0 <= first <= 1:
                    payouts = (first, 1 - first)
            resolved_at = _iso_ms(
                resolution.get("resolved_at") or resolution.get("last_update_timestamp")
            )
    if status == "resolved" and (
        payouts is None or resolved_at is None or len(payouts) != len(tokens)
    ):
        # Sin pago verificable no se liquida PnL: se trata como pendiente.
        status, payouts, resolved_at = "proposed", None, None
    fees = raw.get("feeSchedule") or {}
    negative_risk = raw.get("negRiskMarketID") if raw.get("negRisk") else None
    return MarketMetadata(
        venue=VENUE,
        condition_id=str(raw["conditionId"]),
        market_id=str(raw.get("id", "")),
        event_id=str(event.get("id", "")),
        question=str(raw.get("question") or ""),
        slug=str(raw.get("slug") or ""),
        event_slug=str(event.get("slug") or ""),
        rules=str(raw.get("description") or ""),
        token_ids=tokens,
        outcomes=tuple(str(o) for o in _json_list(raw.get("outcomes"))),
        tick_size=float(raw.get("orderPriceMinTickSize") or 0.01),
        taker_fee_rate=float(fees.get("rate") or 0.0) if raw.get("feesEnabled") else 0.0,
        negative_risk_group_id=str(negative_risk) if negative_risk else None,
        end_time_ms=_iso_ms(raw.get("endDate")),
        resolution_status=status,
        payouts=payouts,
        resolved_at_ms=resolved_at,
        volume_usd=float(raw.get("volumeNum") or 0.0),
    )


def parse_trade(row: dict[str, Any]) -> Fill:
    return Fill(
        venue=VENUE,
        address=str(row["proxy_wallet"]).lower(),
        tx_hash=str(row["transaction_hash"]),
        market_symbol=str(row["token_id"]),
        condition_id=str(row["condition_id"]),
        side="BUY" if str(row["side"]).upper() == "BUY" else "SELL",
        price=float(row["price"]),
        size=float(row["size"]),
        timestamp_ms=int(row["timestamp"]) * 1000,
    )


def parse_book(raw: dict[str, Any]) -> BookSnapshot:
    def levels(side: str, reverse: bool) -> tuple[tuple[float, float], ...]:
        pairs = ((float(x["price"]), float(x["size"])) for x in raw.get(side) or [])
        return tuple(sorted((p for p in pairs if p[1] > 0), reverse=reverse))

    return BookSnapshot(
        timestamp_ms=int(raw["timestamp"]),
        bids=levels("bids", True),
        asks=levels("asks", False),
        tick_size=float(raw.get("tick_size") or 0.01),
    )


def merge_fills(fills: Iterable[Fill]) -> list[Fill]:
    """Une las ejecuciones parciales de una misma transacción, instrumento y lado."""
    groups: dict[tuple[str, str, str, str, str], list[Fill]] = {}
    for fill in fills:
        key = (fill.address, fill.tx_hash, fill.market_symbol, fill.side, fill.kind)
        groups.setdefault(key, []).append(fill)
    merged = []
    for parts in groups.values():
        first = min(parts, key=lambda f: f.timestamp_ms)
        size = sum(p.size for p in parts)
        if size <= 0:
            continue
        merged.append(
            Fill(
                first.venue,
                first.address,
                first.tx_hash,
                first.market_symbol,
                first.condition_id,
                first.side,
                sum(p.notional_usd for p in parts) / size,
                size,
                first.timestamp_ms,
                first.kind,
            )
        )
    return sorted(merged, key=lambda f: (f.timestamp_ms, f.tx_hash, f.market_symbol, f.side))


class PolymarketAdapter(BaseVenueAdapter):
    venue = VENUE

    def __init__(
        self,
        *,
        connect_timeout: float = 5.0,
        read_timeout: float = 15.0,
        max_attempts: int = 5,
        poll_seconds: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        def client(url: str, limits: dict[str, float]) -> ResilientHttpClient:
            return ResilientHttpClient(
                url,
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
                max_attempts=max_attempts,
                transport=transport,
                limiters=[(p, TokenBucketLimiter(rate)) for p, rate in limits.items()],
            )

        # Topes locales: como máximo el 65 % del límite oficial de cada endpoint.
        self._gamma = client(
            "https://gamma-api.polymarket.com", {"/": 250, "/events": 30, "/markets": 18}
        )
        self._data = client(
            "https://data-api.polymarket.com",
            {
                "/": 50,
                "/v2/trades": 18,
                "/v2/positions": 12,
                "/v2/activity": 12,
                "/v2/prices-history": 12,
            },
        )
        self._clob = client("https://clob.polymarket.com", {"/books": 30})
        self._poll_seconds = poll_seconds
        self.last_poll_ms: int | None = None
        for name in ("gamma", "data", "clob"):
            connector_registry.register(f"polymarket_{name}")

    async def aclose(self) -> None:
        await asyncio.gather(self._gamma.aclose(), self._data.aclose(), self._clob.aclose())

    async def _call(self, api: str, path: str, *, params: Any = None, body: Any = None) -> Any:
        client = {"gamma": self._gamma, "data": self._data, "clob": self._clob}[api]
        try:
            if body is not None:
                result = await client.post_json(path, body)
            else:
                result = await client.get_json(path, params)
        except HttpError as exc:
            # Un 4xx es una petición rechazada, no un conector caído.
            if exc.status is None or exc.status >= 500 or exc.status == 429:
                connector_registry.report(f"polymarket_{api}", False)
            raise
        connector_registry.report(f"polymarket_{api}", True)
        return result

    async def _pages(
        self, path: str, params: dict[str, Any], max_rows: int | None = None
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            query = {**params, "limit": PAGE, **({"cursor": cursor} if cursor else {})}
            page = await self._call("data", path, params=query)
            rows.extend(page["data"])
            pagination = page.get("pagination") or {}
            cursor = pagination.get("next_cursor")
            if not pagination.get("has_more") or not cursor:
                return rows
            if max_rows is not None and len(rows) >= max_rows:
                return rows

    # --- Contrato del venue ----------------------------------------------------------------

    async def fetch_historical_fills(
        self, address: str, start_ms: int, end_ms: int, max_rows: int | None = None
    ) -> list[Fill]:
        """Operaciones taker y maker, más SPLIT/MERGE expresados como compras y ventas.

        Con `max_rows`, conserva las más recientes; el llamador ve el recorte porque la
        primera ejecución es posterior a `start_ms`.
        """
        window = {"user": address, "start": start_ms // 1000, "end": end_ms // 1000}
        trades, *flows = await asyncio.gather(
            self._pages("/v2/trades", {**window, "taker_only": "false"}, max_rows),
            self._pages("/v2/activity", {**window, "type": "SPLIT"}, max_rows),
            self._pages("/v2/activity", {**window, "type": "MERGE"}, max_rows),
        )
        fills = [parse_trade(row) for row in trades if row.get("token_id")]
        rows = [row for flow in flows for row in flow]
        if rows:
            markets = await self.fetch_market_metadata(
                sorted({str(row["condition_id"]) for row in rows})
            )
            for row in rows:
                market = markets.get(str(row["condition_id"]))
                if market is None or not market.token_ids:
                    continue
                split = row["type"] == "SPLIT"
                fills.extend(
                    Fill(
                        VENUE,
                        str(row["proxy_wallet"]).lower(),
                        str(row["transaction_hash"]),
                        token,
                        market.condition_id,
                        "BUY" if split else "SELL",
                        1 / len(market.token_ids),
                        float(row["size"]),
                        int(row["timestamp"]) * 1000,
                        "split" if split else "merge",
                    )
                    for token in market.token_ids
                )
        # Una cuenta puede agrupar varias wallets: el feed devuelve las de todas.
        own = address.lower()
        return merge_fills(f for f in fills if f.address == own and f.size > 0 and f.price > 0)

    async def fetch_market_price_series(
        self, market_symbol: str, start_ms: int, end_ms: int
    ) -> PriceSeries:
        """Serie horaria, o cada 3 h en el histórico antiguo.

        Cada punto es el precio vigente en su marca. El venue reduce la resolución con el
        tiempo y responde vacío, sin error, si se pide más detalle del que conserva.
        """
        points: dict[int, float] = {}

        async def part(span: tuple[int, int]) -> None:
            hourly = await self._price_points(market_symbol, *span, 3600)
            old = now_ms() - span[0] > HOURLY_HISTORY_MS
            if old and (not hourly or min(hourly) - span[0] > 3 * HOUR_MS):
                points.update(await self._price_points(market_symbol, *span, 10_800))
            points.update(hourly)

        spans = [
            (s, min(s + PRICE_SPAN_MS, end_ms)) for s in range(start_ms, end_ms, PRICE_SPAN_MS)
        ]
        await asyncio.gather(*map(part, spans))
        return _series(points)

    async def fetch_fine_prices(
        self, market_symbol: str, start_ms: int, end_ms: int
    ) -> PriceSeries:
        """Puntos cada 5 minutos. Vacía si el venue ya no conserva ese detalle."""
        return _series(await self._price_points(market_symbol, start_ms, end_ms, 300))

    async def _price_points(
        self, market_symbol: str, start_ms: int, end_ms: int, bucket_seconds: int
    ) -> dict[int, float]:
        try:
            rows = await self._pages(
                "/v2/prices-history",
                {
                    "token_id": market_symbol,
                    "start": start_ms // 1000,
                    "end": end_ms // 1000,
                    "bucket_seconds": bucket_seconds,
                },
            )
        except HttpError as exc:
            if exc.status == 404:
                return {}
            raise
        return {int(p["timestamp"]) * 1000: float(p["price"]) for p in rows}

    async def fetch_market_metadata(
        self, condition_ids: Sequence[str]
    ) -> dict[str, MarketMetadata]:
        ids = list(dict.fromkeys(condition_ids))
        batches = [ids[i : i + CONDITION_BATCH] for i in range(0, len(ids), CONDITION_BATCH)]

        async def load(batch: list[str]) -> list[MarketMetadata]:
            # Gamma omite los mercados cerrados salvo que se pidan de forma explícita.
            pages = await asyncio.gather(
                *(
                    self._call(
                        "gamma",
                        "/markets",
                        params={"condition_ids": batch, "closed": flag, "limit": 100},
                    )
                    for flag in ("false", "true")
                )
            )
            rows = [row for page in pages for row in page]
            pending = [str(r["conditionId"]) for r in rows if _may_be_resolving(r)]
            resolutions = await self._resolutions(pending)
            return [parse_market(row, resolutions.get(str(row["conditionId"]))) for row in rows]

        loaded = await asyncio.gather(*map(load, batches))
        return {market.condition_id: market for group in loaded for market in group}

    async def _resolutions(self, condition_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        if not condition_ids:
            return {}
        try:
            reply = await self._call(
                "data", "/v2/resolutions", params={"condition": ",".join(condition_ids)}
            )
        except HttpError as exc:
            if exc.status != 400:
                raise
            # Un solo ID no admitido invalida el lote entero: se divide hasta aislarlo.
            if len(condition_ids) == 1:
                return {}
            middle = len(condition_ids) // 2
            left, right = await asyncio.gather(
                self._resolutions(condition_ids[:middle]), self._resolutions(condition_ids[middle:])
            )
            return left | right
        return {str(row["condition_id"]): row for row in reply["data"] if row.get("condition_id")}

    async def stream_entity_events(
        self, addresses: Callable[[], Collection[str]]
    ) -> AsyncGenerator[Fill]:
        """Sondea /v2/trades por dirección: el WebSocket público no identifica a las cuentas.

        Cada vuelta relee los últimos minutos, así que entrega duplicados a propósito; la
        idempotencia la garantiza el consumidor. Un fallo en una cuenta no afecta al resto.
        """
        since: dict[str, int] = {}
        slots = asyncio.Semaphore(10)
        loop = asyncio.get_running_loop()

        async def poll(address: str, started: int) -> list[Fill]:
            start = since.get(address, started - HOUR_MS)
            async with slots:
                try:
                    rows = await self._pages(
                        "/v2/trades",
                        {
                            "user": address,
                            "taker_only": "false",
                            "start": start // 1000,
                            "end": started // 1000 + 60,
                        },
                    )
                except HttpError as exc:
                    log_event(
                        logger,
                        "entity_poll_failed",
                        level=logging.WARNING,
                        address=address,
                        status=exc.status,
                    )
                    return []
            # Solapamiento de 5 min: el indexador puede publicar con retraso.
            since[address] = started - 300_000
            fills = (parse_trade(row) for row in rows if row.get("token_id"))
            return merge_fills(f for f in fills if f.address == address.lower())

        while True:
            begin = loop.time()
            started = now_ms()
            current = list(addresses())
            for gone in since.keys() - set(current):
                del since[gone]
            for fills in await asyncio.gather(*(poll(a, started) for a in current)):
                for fill in fills:
                    yield fill
            self.last_poll_ms = now_ms()
            await asyncio.sleep(max(0.0, self._poll_seconds - (loop.time() - begin)))

    # --- Específico de Polymarket ----------------------------------------------------------

    async def fetch_books(self, token_ids: Sequence[str]) -> dict[str, BookSnapshot]:
        batches = [token_ids[i : i + BOOK_BATCH] for i in range(0, len(token_ids), BOOK_BATCH)]
        replies = await asyncio.gather(
            *(self._call("clob", "/books", body=[{"token_id": t} for t in b]) for b in batches)
        )
        return {str(raw["asset_id"]): parse_book(raw) for reply in replies for raw in reply}

    async def fetch_resolved_markets(
        self, start_ms: int, end_ms: int, min_volume_usd: float, limit: int
    ) -> list[MarketMetadata]:
        """Mercados de mayor volumen cuya fecha de fin cae en la ventana, ya resueltos."""
        rows: list[dict[str, Any]] = []
        while len(rows) < limit:
            page = await self._call(
                "gamma",
                "/markets",
                params={
                    "closed": "true",
                    "order": "volumeNum",
                    "ascending": "false",
                    "volume_num_min": min_volume_usd,
                    "end_date_min": datetime.fromtimestamp(start_ms / 1000, UTC).isoformat(),
                    "end_date_max": datetime.fromtimestamp(end_ms / 1000, UTC).isoformat(),
                    "limit": 100,
                    "offset": len(rows),
                },
            )
            rows.extend(page)
            if len(page) < 100:
                break
        ids = [str(r["conditionId"]) for r in rows[:limit]]
        batches = [ids[i : i + CONDITION_BATCH] for i in range(0, len(ids), CONDITION_BATCH)]
        found: dict[str, dict[str, Any]] = {}
        for part in await asyncio.gather(*map(self._resolutions, batches)):
            found.update(part)
        markets = [parse_market(r, found.get(str(r["conditionId"]))) for r in rows[:limit]]
        return [m for m in markets if m.resolution_status == "resolved"]

    async def fetch_market_trades(
        self, condition_id: str, min_usd: float, max_rows: int
    ) -> list[Fill]:
        rows = await self._pages(
            "/v2/trades",
            {
                "condition": condition_id,
                "taker_only": "false",
                "filter_type": "CASH",
                "filter_amount": min_usd,
            },
            max_rows,
        )
        return merge_fills(parse_trade(row) for row in rows if row.get("token_id"))

    async def fetch_tape(
        self, condition_id: str, since_ms: int, min_usd: float, max_pages: int
    ) -> tuple[list[Fill], int | None]:
        """Ejecuciones taker, de la más reciente hacia atrás, y desde cuándo están completas.

        El venue no filtra por fecha las operaciones de un mercado. Si se agota `max_pages`
        antes de `since_ms`, la segunda salida es posterior a `since_ms`. None: sin operaciones.
        """
        rows: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(max_pages):
            page = await self._call(
                "data",
                "/v2/trades",
                params={
                    "condition": condition_id,
                    "filter_type": "CASH",
                    "filter_amount": min_usd,
                    "limit": PAGE,
                    **({"cursor": cursor} if cursor else {}),
                },
            )
            rows.extend(page["data"])
            pagination = page.get("pagination") or {}
            cursor = pagination.get("next_cursor")
            if not pagination.get("has_more") or not cursor:
                return [parse_trade(r) for r in rows if r.get("token_id")], since_ms
            if int(rows[-1]["timestamp"]) * 1000 < since_ms:
                return [parse_trade(r) for r in rows if r.get("token_id")], since_ms
        if not rows:
            return [], None
        # El último segundo descargado puede estar cortado por la paginación.
        covered = (int(rows[-1]["timestamp"]) + 1) * 1000
        return [parse_trade(r) for r in rows if r.get("token_id")], covered

    async def fetch_hourly_volume(self, condition_id: str, now_ms_: int) -> Floats | None:
        """Volumen en USD por hora completa o en curso, de la más antigua a la actual.

        Solo cubre las horas que caben en una página; en mercados muy activos pueden ser pocas.
        """
        page = await self._call(
            "data", "/v2/trades", params={"condition": condition_id, "limit": PAGE}
        )
        rows = page["data"]
        if not rows:
            return None
        ages = [(now_ms_ // 1000 - int(r["timestamp"])) // 3600 for r in rows]
        oldest = min(max(ages), 72)
        if (page.get("pagination") or {}).get("has_more"):
            oldest -= 1  # la hora más antigua está cortada por la paginación
        if oldest < 1:
            return None
        totals = np.zeros(oldest + 1)
        for age, row in zip(ages, rows, strict=True):
            if 0 <= age <= oldest:
                totals[oldest - age] += float(row["price"]) * float(row["size"])
        return totals

    async def fetch_recent_large_trades(self, min_usd: float, max_rows: int) -> list[Fill]:
        rows = await self._pages(
            "/v2/trades",
            {"taker_only": "false", "filter_type": "CASH", "filter_amount": min_usd},
            max_rows,
        )
        return merge_fills(parse_trade(row) for row in rows if row.get("token_id"))

    async def stream_market_data(self, token_ids: Sequence[str]) -> AsyncGenerator[dict[str, Any]]:
        """Canal público de mercado: book, price_change, last_trade_price, tick_size_change."""

        async def subscribe(ws: ClientConnection) -> None:
            await ws.send(json.dumps({"assets_ids": list(token_ids), "type": "market"}))

        async for message in ReconnectingWebSocket(MARKET_WS, subscribe).messages():
            payload = json.loads(message)
            for item in payload if isinstance(payload, list) else [payload]:
                yield item

    async def log_region(self) -> None:
        """Registra en el arranque si la IP del servidor está restringida. No bloquea."""
        async with httpx.AsyncClient(timeout=5) as client:
            try:
                reply = (await client.get("https://polymarket.com/api/geoblock")).json()
                log_event(
                    logger, "geoblock", blocked=reply.get("blocked"), country=reply.get("country")
                )
            except (httpx.HTTPError, ValueError) as exc:
                log_event(logger, "geoblock_unknown", error=type(exc).__name__)
