"""Indicadores causales: el valor en `i` solo usa velas cerradas hasta `i`, inclusive."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.optima_quant.market_data import Floats

Regime = Literal["TRENDING", "MEAN_REVERTING", "RANDOM_WALK"]
CvdTrend = Literal["CONFIRMING", "BULLISH_DIVERGENCE", "BEARISH_DIVERGENCE", "NEUTRAL"]

HURST_WINDOW = 256
HURST_LAGS = (1, 2, 3, 4, 6, 10, 16)
# Con 256 velas el error estándar del estimador es ~0,05 en un paseo aleatorio.
# El corte a 1,6 errores deja cerca de un 10 % de falsas detecciones entre ambos lados.
HURST_TRENDING = 0.58
HURST_REVERTING = 0.42


# --- Volatilidad -----------------------------------------------------------------


def true_range(high: Floats, low: Floats, close: Floats) -> Floats:
    result = high - low
    if len(close) > 1:
        previous = close[:-1]
        result[1:] = np.maximum(
            result[1:], np.maximum(np.abs(high[1:] - previous), np.abs(low[1:] - previous))
        )
    return result


def atr(high: Floats, low: Floats, close: Floats, period: int = 14) -> Floats:
    """ATR de Wilder. NaN hasta reunir `period` velas."""
    ranges = true_range(high, low, close)
    out = np.full(len(close), np.nan)
    if len(close) < period:
        return out
    out[period - 1] = ranges[:period].mean()
    for i in range(period, len(close)):
        out[i] = (out[i - 1] * (period - 1) + ranges[i]) / period
    return out


def trailing_percentile(values: Floats, window: int = 200, min_periods: int = 30) -> float:
    """Fracción [0, 1] de la ventana pasada que queda por debajo del último valor."""
    past = values[-window - 1 : -1]
    past = past[np.isfinite(past)]
    if len(past) < min_periods or not np.isfinite(values[-1]):
        return 0.5
    last = values[-1]
    return float(((past < last).sum() + 0.5 * (past == last).sum()) / len(past))


# --- Hurst -----------------------------------------------------------------------


def hurst_exponent(prices: Floats, window: int = HURST_WINDOW) -> float:
    """H por función de estructura de orden 2 sobre los últimos `window` log-precios.

    Mide cómo crece la raíz del cuadrado medio de los incrementos con el retardo.
    Devuelve 0,5 (sin información) si faltan datos o el precio es constante.
    """
    x = np.log(prices[-window:])
    if len(x) < HURST_LAGS[-1] * 4:
        return 0.5
    moments = np.array([np.mean((x[lag:] - x[:-lag]) ** 2) for lag in HURST_LAGS])
    if (moments <= 1e-24).any():
        return 0.5
    lags = np.log(np.array(HURST_LAGS, dtype=np.float64))
    centered = lags - lags.mean()
    slope = float(centered @ (0.5 * np.log(moments)) / (centered @ centered))
    return min(1.0, max(0.0, slope))


def rolling_hurst(prices: Floats, window: int = HURST_WINDOW) -> Floats:
    out = np.full(len(prices), np.nan)
    for i in range(window - 1, len(prices)):
        out[i] = hurst_exponent(prices[i - window + 1 : i + 1], window)
    return out


def classify_regime(hurst: float) -> Regime:
    if hurst > HURST_TRENDING:
        return "TRENDING"
    if hurst < HURST_REVERTING:
        return "MEAN_REVERTING"
    return "RANDOM_WALK"


# --- Kalman ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KalmanResult:
    level: Floats
    zscore: Floats


class KalmanFilter:
    """Tendencia local lineal sobre log-precios, solo filtrado hacia adelante.

    No existe suavizado RTS en este módulo. La covarianza usa la forma de Joseph,
    que la mantiene simétrica y semidefinida positiva.
    """

    def __init__(
        self, level_noise: float = 0.05, slope_noise: float = 0.0005, vol_window: int = 50
    ) -> None:
        self.level_noise = level_noise
        self.slope_noise = slope_noise
        self.vol_window = vol_window

    def run(self, prices: Floats, z_window: int = 100) -> KalmanResult:
        """z = (precio - predicción previa) / desviación típica de los residuos anteriores."""
        n = len(prices)
        level = np.full(n, np.nan)
        zscore = np.zeros(n)
        if n == 0:
            return KalmanResult(level, zscore)
        y = np.log(prices)
        steps = np.diff(y, prepend=y[0])
        residuals = np.zeros(n)
        x0, x1 = float(y[0]), 0.0
        start = 1e-4
        p00, p01, p11 = start, 0.0, start
        level[0] = prices[0]
        for i in range(1, n):
            recent = steps[max(1, i - self.vol_window) : i]
            variance = float(np.mean(recent**2)) if len(recent) else 1e-6
            variance = max(variance, 1e-12)
            # Predicción
            m0 = x0 + x1
            a00 = p00 + 2 * p01 + p11 + self.level_noise * variance
            a01 = p01 + p11
            a11 = p11 + self.slope_noise * variance
            # Actualización
            residual = float(y[i]) - m0
            s = a00 + variance
            k0, k1 = a00 / s, a01 / s
            x0, x1 = m0 + k0 * residual, x1 + k1 * residual
            c = 1.0 - k0
            p00 = c * c * a00 + k0 * k0 * variance
            p01 = c * (a01 - k1 * a00) + k0 * k1 * variance
            p11 = k1 * k1 * a00 - 2 * k1 * a01 + a11 + k1 * k1 * variance
            level[i] = np.exp(x0)
            residuals[i] = residual
            past = residuals[max(1, i - z_window) : i]
            if len(past) >= 20:
                scale = float(np.sqrt(np.mean(past**2)))
                zscore[i] = residual / scale if scale > 1e-12 else 0.0
        return KalmanResult(level, zscore)


# --- Fair value gaps ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FairValueGap:
    direction: Literal[1, -1]
    bottom: float
    top: float
    confirmed_at: int  # índice de la tercera vela, ya cerrada


def detect_fvgs(high: Floats, low: Floats, min_size: Floats | None = None) -> list[FairValueGap]:
    gaps: list[FairValueGap] = []
    for i in range(2, len(high)):
        minimum = 0.0
        if min_size is not None:
            minimum = float(min_size[i])
            if not np.isfinite(minimum):
                continue
        if low[i] - high[i - 2] > minimum:
            gaps.append(FairValueGap(1, float(high[i - 2]), float(low[i]), i))
        elif low[i - 2] - high[i] > minimum:
            gaps.append(FairValueGap(-1, float(high[i]), float(low[i - 2]), i))
    return gaps


def open_fvgs(gaps: list[FairValueGap], high: Floats, low: Floats) -> list[FairValueGap]:
    """Gaps aún sin rellenar por completo con las velas posteriores a su confirmación."""
    result = []
    for gap in gaps:
        after = slice(gap.confirmed_at + 1, None)
        filled = (low[after] <= gap.bottom) if gap.direction == 1 else (high[after] >= gap.top)
        if not filled.any():
            result.append(gap)
    return result


def nearest_fvg_distance_bps(price: float, gaps: list[FairValueGap]) -> float | None:
    """Distancia al gap más cercano; 0 si el precio está dentro; None si no hay gaps."""
    if not gaps:
        return None
    distance = min(max(gap.bottom - price, price - gap.top, 0.0) for gap in gaps)
    return distance / price * 10_000


# --- Estructura SMC ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Pivot:
    kind: Literal["high", "low"]
    index: int
    price: float
    confirmed_at: int


def detect_pivots(high: Floats, low: Floats, k: int = 2) -> list[Pivot]:
    """Swing con k velas a cada lado. No existe hasta el cierre de la vela index + k."""
    pivots: list[Pivot] = []
    for i in range(k, len(high) - k):
        if high[i] > max(np.max(high[i - k : i]), np.max(high[i + 1 : i + k + 1])):
            pivots.append(Pivot("high", i, float(high[i]), i + k))
        if low[i] < min(np.min(low[i - k : i]), np.min(low[i + 1 : i + k + 1])):
            pivots.append(Pivot("low", i, float(low[i]), i + k))
    return pivots


def unswept_levels(pivots: list[Pivot], high: Floats, low: Floats) -> list[Pivot]:
    """Swings cuyo nivel no fue superado después: ahí descansa la liquidez."""
    result = []
    for pivot in pivots:
        after = slice(pivot.index + 1, None)
        swept = high[after] > pivot.price if pivot.kind == "high" else low[after] < pivot.price
        if not swept.any():
            result.append(pivot)
    return result


def inside_liquidity_pool(price: float, levels: list[Pivot], tolerance: float) -> bool:
    return any(abs(price - level.price) <= tolerance for level in levels)


# --- CVD ---------------------------------------------------------------------------


def cumulative_volume_delta(taker_buy: Floats, volume: Floats) -> Floats:
    """Compras agresoras menos ventas agresoras, acumulado."""
    return np.cumsum(2.0 * taker_buy - volume)


def cvd_trend(
    close: Floats, taker_buy: Floats, volume: Floats, window: int = 12, threshold: float = 0.5
) -> CvdTrend:
    """Compara el movimiento del precio y del CVD, normalizados con las ventanas previas."""
    if len(close) < window * 4:
        return "NEUTRAL"
    cvd = cumulative_volume_delta(taker_buy, volume)
    price_moves = np.log(close[window:] / close[:-window])
    cvd_moves = cvd[window:] - cvd[:-window]
    price_scale = float(np.sqrt(np.mean(price_moves[:-1][-200:] ** 2)))
    cvd_scale = float(np.sqrt(np.mean(cvd_moves[:-1][-200:] ** 2)))
    if price_scale <= 1e-12 or cvd_scale <= 1e-12:
        return "NEUTRAL"
    price_z = float(price_moves[-1]) / price_scale
    cvd_z = float(cvd_moves[-1]) / cvd_scale
    if abs(price_z) < threshold or abs(cvd_z) < threshold:
        return "NEUTRAL"
    if price_z * cvd_z > 0:
        return "CONFIRMING"
    return "BULLISH_DIVERGENCE" if price_z < 0 else "BEARISH_DIVERGENCE"
