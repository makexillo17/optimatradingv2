"""Selección causal del walk-forward con un venue simulado."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.anemona import walk_forward as wf
from src.anemona import walk_forward_run as run
from src.connectors.base import Fill, MarketMetadata, PriceSeries
from src.core.http import HttpError
from tests.fixtures.radar import DAY, HOUR, T0, fill, resolved

SPLIT = 90 * DAY
AS_OF = SPLIT + 45 * DAY
FOLD = wf.Fold(0, T0, T0 + SPLIT, T0 + SPLIT + 30 * DAY)


class FakeVenue:
    """Cada cuenta compra a 0,40 un mercado distinto cada cuatro días, que resuelve en dos."""

    def __init__(self) -> None:
        self.markets: dict[str, MarketMetadata] = {}
        self.fills: list[Fill] = []
        self.windows: list[tuple[str, int, int]] = []
        self.broken: set[str] = set()

    def add_account(self, address: str, wins_before: bool, wins_after: bool) -> None:
        for i, at in enumerate(range(3 * HOUR, AS_OF - 3 * DAY, 4 * DAY)):
            name = f"{address}{i}"
            won = wins_before if at < SPLIT else wins_after
            # Una de cada seis va al revés, para que el score no sea un caso extremo.
            payout = float(won != (i % 6 == 5))
            self.markets[f"c{name}"] = resolved(name, payout, at + 2 * DAY + i * HOUR)
            self.fills.append(
                fill(
                    "BUY",
                    1_000,
                    0.4,
                    at + i * 7 * 60_000,
                    address=address,
                    tx_hash=name,
                    market_symbol=f"yes{name}",
                    condition_id=f"c{name}",
                )
            )

    async def fetch_resolved_markets(self, start: int, end: int, *_: Any) -> list[MarketMetadata]:
        return list(self.markets.values())

    async def fetch_market_trades(self, condition: str, *_: Any) -> list[Fill]:
        return [f for f in self.fills if f.condition_id == condition]

    async def fetch_historical_fills(
        self, address: str, start: int, end: int, *_: Any
    ) -> list[Fill]:
        self.windows.append((address, start, end))
        if address in self.broken:
            raise HttpError("caído", 503)
        return [f for f in self.fills if f.address == address and start <= f.timestamp_ms <= end]

    async def fetch_market_metadata(self, ids: list[str]) -> dict[str, MarketMetadata]:
        return {i: self.markets[i] for i in ids}

    async def fetch_market_price_series(self, token: str, start: int, end: int) -> PriceSeries:
        """0,40 con ruido y subida gradual tras la compra."""
        times = np.arange(start, end, HOUR, dtype=np.int64)
        bought = next(f.timestamp_ms for f in self.fills if f.market_symbol == token)
        payout = self.markets["c" + token.removeprefix("yes")].payout(token)
        drift = 0.1 if payout else -0.1
        noise = 0.01 * np.sin(times / HOUR)
        return PriceSeries(times, 0.4 + noise + np.where(times > bought + HOUR, drift, 0))

    async def fetch_tape(self, condition: str, since: int, *_: Any) -> tuple[list[Fill], int]:
        return [f for f in self.fills if f.condition_id == condition], since


@pytest.fixture
def venue() -> FakeVenue:
    fake = FakeVenue()
    fake.add_account("buena", wins_before=True, wins_after=False)
    fake.add_account("mala", wins_before=False, wins_after=True)
    return fake


def loader(venue: FakeVenue, folder: Path) -> run.Loader:
    return run.Loader(venue, run.DiskCache(folder), T0 + AS_OF)  # type: ignore[arg-type]


async def test_selection_only_sees_the_discovery_window(venue: FakeVenue, tmp_path: Path) -> None:
    item = loader(venue, tmp_path)
    accounts = await item.universe(FOLD, 10, 10)
    assert sorted(accounts) == ["buena", "mala"]
    chosen, control, eligible = await item.select(FOLD, accounts)
    # Elige por el pasado aunque después cambie la suerte de cada cuenta.
    assert (chosen, control, eligible) == (["buena"], ["mala"], 2)
    assert {end for _, _, end in venue.windows} == {FOLD.split_ms}


async def test_changing_the_future_does_not_change_the_selection(tmp_path: Path) -> None:
    results = []
    for i, after in enumerate((True, False)):
        venue = FakeVenue()
        venue.add_account("buena", True, after)
        venue.add_account("mala", False, not after)
        results.append(await loader(venue, tmp_path / str(i)).select(FOLD, ["buena", "mala"]))
    assert results[0] == results[1]


async def test_signals_are_new_positions_inside_the_window(
    venue: FakeVenue, tmp_path: Path
) -> None:
    extra: dict[str, Any] = {"address": "buena"}
    old = next(f for f in venue.fills if f.address == "buena")
    venue.markets["csplit"] = resolved("split", 1.0, SPLIT + 5 * DAY)
    venue.fills += [
        # Ampliación de una posición previa y emisión de ambos resultados: no son señales.
        fill(
            "BUY",
            900,
            0.5,
            SPLIT + DAY,
            market_symbol=old.market_symbol,
            condition_id=old.condition_id,
            **extra,
        ),
        fill(
            "BUY",
            900,
            0.5,
            SPLIT + DAY,
            market_symbol="yessplit",
            condition_id="csplit",
            kind="split",
            **extra,
        ),
    ]
    item = loader(venue, tmp_path)
    signals = await item.signals(FOLD, ["buena"])
    assert signals
    for s in signals:
        assert FOLD.split_ms < s.episode.opened_at_ms <= FOLD.oos_end_ms
        assert s.token not in (old.market_symbol, "yessplit")
        assert s.actor != "buena"  # el informe no publica direcciones
    tapes = await item.tapes(signals)
    assert set(tapes) == {s.token for s in signals}


async def test_download_errors_are_counted_not_hidden(venue: FakeVenue, tmp_path: Path) -> None:
    venue.broken = {"mala"}
    item = loader(venue, tmp_path)
    assert (await item.select(FOLD, ["buena", "mala"]))[2] == 1
    assert item.errors["fills"] == 1


async def test_cache_avoids_repeating_downloads(tmp_path: Path) -> None:
    calls = 0

    async def load() -> int:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0)
        return 42

    cache = run.DiskCache(tmp_path)
    assert [await cache.get("a", load), await cache.get("a", load)] == [42, 42]
    assert calls == 1


def test_report_files_are_written(tmp_path: Path) -> None:
    from tests.unit.test_walk_forward import full_report

    run.write_report(full_report(), tmp_path / "out")
    assert (tmp_path / "out" / "walk_forward.json").exists()
    assert "Walk-forward" in (tmp_path / "out" / "WALK_FORWARD_REPORT.md").read_text("utf-8")
