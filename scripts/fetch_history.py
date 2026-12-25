"""Descarga velas de 1 h (con compras agresoras) y funding de BTCUSDT. API pública de Binance.

Uso: python -m scripts.fetch_history --days 730
"""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

import polars as pl

from src.core.clock import DAY_MS, HOUR_MS
from src.core.http import ResilientHttpClient

DATA = Path("data")


async def klines(symbol: str, start: int, end: int) -> pl.DataFrame:
    async with ResilientHttpClient("https://data-api.binance.vision") as client:
        starts = range(start, end, 1000 * HOUR_MS)
        gate = asyncio.Semaphore(4)

        async def page(at: int) -> list[list[object]]:
            async with gate:
                query = {"symbol": symbol, "interval": "1h", "limit": 1000}
                rows: list[list[object]] = await client.get_json(
                    "/api/v3/klines", {**query, "startTime": at, "endTime": end - 1}
                )
                return rows

        rows = [row for part in await asyncio.gather(*map(page, starts)) for row in part]
    names = {0: "open_ms", 1: "open", 2: "high", 3: "low", 4: "close", 5: "volume"}
    names[9] = "taker_buy_volume"
    frame = pl.DataFrame({name: [row[i] for row in rows] for i, name in names.items()})
    return (
        frame.with_columns(pl.exclude("open_ms").cast(pl.Float64))
        .unique("open_ms")
        .sort("open_ms")
        .filter(pl.col("open_ms") + HOUR_MS <= end)
    )


async def funding(symbol: str, start: int, end: int) -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    async with ResilientHttpClient("https://fapi.binance.com") as client:
        at = start
        while at < end:
            part = await client.get_json(
                "/fapi/v1/fundingRate",
                {"symbol": symbol, "startTime": at, "endTime": end, "limit": 1000},
            )
            if not part:
                break
            rows += part
            at = int(part[-1]["fundingTime"]) + 1
    return pl.DataFrame(
        {
            "time_ms": [row["fundingTime"] for row in rows],
            "rate": [float(str(row["fundingRate"])) for row in rows],
        }
    )


async def main(days: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    end = int(time.time() * 1000) // DAY_MS * DAY_MS
    start = end - days * DAY_MS
    return await asyncio.gather(klines("BTCUSDT", start, end), funding("BTCUSDT", start, end))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=730)
    bars, rates = asyncio.run(main(parser.parse_args().days))
    DATA.mkdir(exist_ok=True)
    bars.write_parquet(DATA / "btcusdt_1h.parquet")
    rates.write_parquet(DATA / "btcusdt_funding.parquet")
    print(f"{len(bars)} velas, {len(rates)} tasas de funding")
