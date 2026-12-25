"""Series OHLCV validadas."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from src.core.logging import log_event

logger = logging.getLogger(__name__)

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


class DataValidationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Gap:
    after_ms: int
    before_ms: int
    missing_bars: int


@dataclass(frozen=True, slots=True)
class Bars:
    """Velas cerradas. `open_ms` es la apertura; una vela es visible desde `close_ms`."""

    open_ms: Ints
    open: Floats
    high: Floats
    low: Floats
    close: Floats
    volume: Floats
    interval_ms: int
    taker_buy_volume: Floats | None = None
    gaps: tuple[Gap, ...] = ()

    def __len__(self) -> int:
        return len(self.open_ms)

    @property
    def close_ms(self) -> Ints:
        return self.open_ms + self.interval_ms

    def slice(self, start: int, stop: int) -> Bars:
        taker = self.taker_buy_volume
        return Bars(
            self.open_ms[start:stop],
            self.open[start:stop],
            self.high[start:stop],
            self.low[start:stop],
            self.close[start:stop],
            self.volume[start:stop],
            self.interval_ms,
            None if taker is None else taker[start:stop],
        )

    def closed_as_of(self, timestamp_ms: int) -> Bars:
        """Solo velas ya cerradas en ese instante."""
        return self.slice(0, int(np.searchsorted(self.close_ms, timestamp_ms, side="right")))


def make_bars(
    open_ms: Ints,
    open_: Floats,
    high: Floats,
    low: Floats,
    close: Floats,
    volume: Floats,
    interval_ms: int,
    taker_buy_volume: Floats | None = None,
) -> Bars:
    """Valida y construye la serie. Rechaza datos inválidos; los huecos se registran."""
    columns = {"open": open_, "high": high, "low": low, "close": close, "volume": volume}
    if taker_buy_volume is not None:
        columns["taker_buy_volume"] = taker_buy_volume
    size = len(open_ms)
    for name, values in columns.items():
        if len(values) != size:
            raise DataValidationError(f"{name}: longitud distinta de open_ms")
        if not np.isfinite(values).all():
            raise DataValidationError(f"{name}: contiene NaN o infinito")
        if name in ("volume", "taker_buy_volume"):
            if (values < 0).any():
                raise DataValidationError(f"{name}: volumen negativo")
        elif (values <= 0).any():
            raise DataValidationError(f"{name}: precio <= 0")
    if (high < np.maximum(open_, close)).any() or (low > np.minimum(open_, close)).any():
        raise DataValidationError("high/low incoherentes con open/close")
    steps = np.diff(open_ms)
    if (steps <= 0).any():
        raise DataValidationError("timestamps no estrictamente crecientes")
    if (steps % interval_ms != 0).any():
        raise DataValidationError("timestamps fuera de la rejilla del intervalo")
    gaps = tuple(
        Gap(int(open_ms[i]), int(open_ms[i + 1]), int(steps[i] // interval_ms) - 1)
        for i in np.flatnonzero(steps > interval_ms).tolist()
    )
    for gap in gaps:
        log_event(
            logger,
            "data_gap",
            level=logging.WARNING,
            after_ms=gap.after_ms,
            before_ms=gap.before_ms,
            missing_bars=gap.missing_bars,
        )
    return Bars(open_ms, open_, high, low, close, volume, interval_ms, taker_buy_volume, gaps)


def load_bars(path: Path, interval_ms: int) -> Bars:
    """Lee CSV o Parquet con columnas timestamp|open_ms, OHLCV y taker_buy_volume opcional."""
    frame = pl.read_parquet(path) if path.suffix == ".parquet" else pl.read_csv(path)
    if "open_ms" not in frame.columns:
        frame = frame.with_columns(
            pl.col("timestamp")
            .str.to_datetime(time_unit="ms", time_zone="UTC")
            .dt.epoch("ms")
            .alias("open_ms")
        )

    def column(name: str) -> Floats:
        return frame[name].cast(pl.Float64).to_numpy().astype(np.float64)

    return make_bars(
        frame["open_ms"].cast(pl.Int64).to_numpy().astype(np.int64),
        column("open"),
        column("high"),
        column("low"),
        column("close"),
        column("volume"),
        interval_ms,
        column("taker_buy_volume") if "taker_buy_volume" in frame.columns else None,
    )
