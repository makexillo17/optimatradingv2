"""Series sintéticas deterministas."""

from __future__ import annotations

import numpy as np

from src.optima_quant.market_data import Bars, Floats, make_bars

HOUR = 3_600_000


def fractional_path(hurst: float, size: int, seed: int) -> Floats:
    """Log-precio de movimiento browniano fraccionario (Cholesky exacto)."""
    k = np.arange(size, dtype=np.float64)
    gamma = 0.5 * (
        np.abs(k + 1) ** (2 * hurst) - 2 * k ** (2 * hurst) + np.abs(k - 1) ** (2 * hurst)
    )
    index = np.abs(k[:, None] - k[None, :]).astype(int)
    root = np.linalg.cholesky(gamma[index] + 1e-10 * np.eye(size))
    noise = np.random.default_rng(seed).standard_normal(size)
    return np.asarray(np.cumsum(root @ noise), dtype=np.float64)


def prices_from(path: Floats, scale: float = 0.01, base: float = 100.0) -> Floats:
    return np.asarray(base * np.exp(scale * path), dtype=np.float64)


def random_bars(size: int = 600, seed: int = 7, scale: float = 0.01) -> Bars:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, scale, size)))
    open_ = np.concatenate([[100.0], close[:-1]])
    wiggle = np.abs(rng.normal(0, scale / 2, (2, size)))
    high = np.maximum(open_, close) * (1 + wiggle[0])
    low = np.minimum(open_, close) * (1 - wiggle[1])
    volume = rng.lognormal(5, 0.6, size)
    taker = volume * rng.uniform(0.2, 0.8, size)
    times = np.arange(size, dtype=np.int64) * HOUR
    return make_bars(times, open_, high, low, close, volume, HOUR, taker)


def flat_bars(size: int, price: float = 100.0, width: float = 1.0) -> dict[str, Floats]:
    """Columnas editables para construir escenarios exactos."""
    base = np.full(size, price)
    return {
        "open": base.copy(),
        "high": base + width,
        "low": base - width,
        "close": base.copy(),
        "volume": np.full(size, 1e6),
    }


def bars_from(columns: dict[str, Floats]) -> Bars:
    size = len(columns["open"])
    return make_bars(
        np.arange(size, dtype=np.int64) * HOUR,
        columns["open"],
        columns["high"],
        columns["low"],
        columns["close"],
        columns["volume"],
        HOUR,
    )
