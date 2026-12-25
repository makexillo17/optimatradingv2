"""evaluate_context(): validación cuantitativa del contexto. No emite órdenes."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, Field

from src.core.clock import HOUR_MS
from src.optima_quant import indicators as ind
from src.optima_quant.market_data import Bars, Floats, Ints

Direction = Literal["long", "short"]
Level = tuple[float, float]  # (precio, tamaño)

BlockingReason = Literal[
    "OVEREXTENDED_KALMAN",
    "LOW_LIQUIDITY",
    "HIGH_SPREAD",
    "RANDOM_WALK_NOISE",
    "ADVERSE_CVD_DIVERGENCE",
]


class MarketRegime(BaseModel):
    hurst_exponent: float = Field(description="Exponente H en ventana rodante")
    regime_type: Literal["TRENDING", "MEAN_REVERTING", "RANDOM_WALK"]
    kalman_price: float = Field(description="Media estimada por el filtro causal")
    kalman_deviation_zscore: float = Field(description="Desviación estandarizada del precio")
    is_overextended: bool = Field(description="abs(zscore) > 2.0 en sentido de entrada")


class OrderFlowContext(BaseModel):
    cvd_trend: Literal["CONFIRMING", "BULLISH_DIVERGENCE", "BEARISH_DIVERGENCE", "NEUTRAL"]
    nearest_fvg_distance_bps: float | None = Field(description="None si no hay FVG abiertos")
    inside_liquidity_pool: bool
    spread_bps: float
    orderbook_depth_usd_1pct: float


class ContextEvaluation(BaseModel):
    symbol: str
    timestamp_utc: int
    direction: Direction
    regime: MarketRegime
    order_flow: OrderFlowContext
    volatility_atr_percentile: float
    already_moved_pct_1h: float = Field(
        description="Movimiento de 1 h en sentido de entrada: % en cripto, puntos de probabilidad "
        "x 100 en Polymarket"
    )
    tick_size: float | None = None
    volume_anomaly_ratio: float | None = Field(
        default=None, description="Volumen de la última hora / mediana de las horas anteriores"
    )
    environment_allows_entry: bool
    blocking_reasons: list[BlockingReason] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    timestamp_ms: int
    bids: tuple[Level, ...]  # mejor precio primero
    asks: tuple[Level, ...]
    tick_size: float

    @property
    def mid(self) -> float | None:
        if not self.bids or not self.asks:
            return None
        return (self.bids[0][0] + self.asks[0][0]) / 2


@dataclass(frozen=True, slots=True)
class PredictionMarketView:
    """Token de Polymarket: probabilidades observadas, libro y volumen por horas cerradas."""

    times_ms: Ints
    prices: Floats
    book: BookSnapshot | None
    hourly_volume_usd: Floats | None = None


@dataclass(frozen=True, slots=True)
class CryptoView:
    bars: Bars
    book: BookSnapshot | None


MarketView = PredictionMarketView | CryptoView


class ViewSource(Protocol):
    """Datos ya en memoria. La evaluación no hace E/S para respetar el límite de latencia."""

    def get(self, symbol: str) -> MarketView | None: ...


@dataclass(frozen=True)
class ContextLimits:
    max_zscore: float = 2.0
    max_book_age_ms: int = 60_000
    crypto_max_spread_bps: float = 10.0
    crypto_min_depth_usd: float = 50_000.0
    # Un tick de 0,01 a precio 0,10 ya son 1.000 bps: se bloquea solo si además supera 2 ticks.
    pm_max_spread_bps: float = 500.0
    pm_max_spread_ticks: float = 2.0
    pm_min_depth_usd: float = 500.0
    pm_max_jump_points: float = 15.0
    pm_price_range: tuple[float, float] = (0.01, 0.99)


def _depth_usd(book: BookSnapshot, direction: Direction, band: float) -> float:
    """Nocional disponible en el lado que consumiría la entrada, hasta `band` del mejor precio."""
    levels = book.asks if direction == "long" else book.bids
    if not levels:
        return 0.0
    best = levels[0][0]
    return sum(price * size for price, size in levels if abs(price - best) <= band + 1e-12)


def _moved(times: Ints, prices: Floats, timestamp_ms: int) -> tuple[float, float] | None:
    """(precio hace 1 h, último precio) con datos no posteriores a la marca."""
    last = int(np.searchsorted(times, timestamp_ms, side="right")) - 1
    before = int(np.searchsorted(times, timestamp_ms - HOUR_MS, side="right")) - 1
    if last < 0:
        return None
    return float(prices[max(before, 0)]), float(prices[last])


class ContextService:
    def __init__(self, source: ViewSource, limits: ContextLimits | None = None) -> None:
        self._source = source
        self._limits = limits or ContextLimits()

    def evaluate_context(
        self, symbol: str, timestamp_utc: int, direction: Direction
    ) -> ContextEvaluation:
        """`timestamp_utc` en milisegundos. Sin datos suficientes, el entorno no se autoriza."""
        view = self._source.get(symbol)
        if isinstance(view, CryptoView):
            return self._crypto(symbol, timestamp_utc, direction, view)
        return self._prediction(symbol, timestamp_utc, direction, view)

    # --- Componentes comunes -------------------------------------------------------------

    def _regime(self, prices: Floats, direction: Direction) -> MarketRegime:
        if not len(prices):
            return MarketRegime(
                hurst_exponent=0.5,
                regime_type="RANDOM_WALK",
                kalman_price=0.0,
                kalman_deviation_zscore=0.0,
                is_overextended=False,
            )
        hurst = ind.hurst_exponent(prices)
        kalman = ind.KalmanFilter().run(prices[-600:])
        zscore = float(kalman.zscore[-1])
        signed = zscore if direction == "long" else -zscore
        return MarketRegime(
            hurst_exponent=hurst,
            regime_type=ind.classify_regime(hurst),
            kalman_price=float(kalman.level[-1]),
            kalman_deviation_zscore=zscore,
            is_overextended=signed > self._limits.max_zscore,
        )

    def _usable_book(self, book: BookSnapshot | None, timestamp_ms: int) -> BookSnapshot | None:
        """Descarta libros futuros (look-ahead), caducados o de un solo lado."""
        if book is None or book.mid is None:
            return None
        age = timestamp_ms - book.timestamp_ms
        return book if 0 <= age <= self._limits.max_book_age_ms else None

    @staticmethod
    def _spread_bps(book: BookSnapshot) -> float:
        bid, ask = book.bids[0][0], book.asks[0][0]
        return (ask - bid) / ((ask + bid) / 2) * 1e4

    # --- Polymarket (modo por defecto) ---------------------------------------------------

    def _prediction(
        self,
        symbol: str,
        timestamp_ms: int,
        direction: Direction,
        view: PredictionMarketView | None,
    ) -> ContextEvaluation:
        limits = self._limits
        reasons: list[BlockingReason] = []
        prices = np.array([], dtype=np.float64)
        moved = 0.0
        ratio: float | None = None
        if view is not None:
            end = int(np.searchsorted(view.times_ms, timestamp_ms, side="right"))
            prices = view.prices[:end]
            change = _moved(view.times_ms, view.prices, timestamp_ms)
            if change is not None:
                moved = (change[1] - change[0]) * 100 * (1 if direction == "long" else -1)
            volumes = view.hourly_volume_usd
            if volumes is not None and len(volumes) > 1:
                typical = float(np.median(volumes[:-1]))
                ratio = float(volumes[-1]) / typical if typical > 0 else None
        book = self._usable_book(view.book if view else None, timestamp_ms)
        spread = depth = 0.0
        if book is None:
            reasons.append("LOW_LIQUIDITY")
        else:
            spread = self._spread_bps(book)
            mid = book.mid or 0.0
            depth = _depth_usd(book, direction, max(0.01 * mid, 0.01))
            ticks = (book.asks[0][0] - book.bids[0][0]) / book.tick_size
            low, high = limits.pm_price_range
            if depth < limits.pm_min_depth_usd or not low <= mid <= high:
                reasons.append("LOW_LIQUIDITY")
            if spread > limits.pm_max_spread_bps and ticks > limits.pm_max_spread_ticks + 1e-9:
                reasons.append("HIGH_SPREAD")
        regime = self._regime(prices[prices > 0], direction)
        if moved > limits.pm_max_jump_points:
            # El salto previo equivale a la sobre-extensión: el precio ya incorporó la noticia.
            regime = regime.model_copy(update={"is_overextended": True})
            reasons.append("OVEREXTENDED_KALMAN")
        return ContextEvaluation(
            symbol=symbol,
            timestamp_utc=timestamp_ms,
            direction=direction,
            regime=regime,
            order_flow=OrderFlowContext(
                cvd_trend="NEUTRAL",
                nearest_fvg_distance_bps=None,
                inside_liquidity_pool=False,
                spread_bps=spread,
                orderbook_depth_usd_1pct=depth,
            ),
            volatility_atr_percentile=ind.trailing_percentile(np.abs(np.diff(prices))),
            already_moved_pct_1h=moved,
            tick_size=book.tick_size if book else None,
            volume_anomaly_ratio=ratio,
            environment_allows_entry=not reasons,
            blocking_reasons=reasons,
        )

    # --- Cripto: módulos completos -------------------------------------------------------

    def _crypto(
        self, symbol: str, timestamp_ms: int, direction: Direction, view: CryptoView
    ) -> ContextEvaluation:
        limits = self._limits
        bars = view.bars.closed_as_of(timestamp_ms)
        bars = bars.slice(max(0, len(bars) - 600), len(bars))
        reasons: list[BlockingReason] = []
        regime = self._regime(bars.close, direction)
        if regime.is_overextended:
            reasons.append("OVEREXTENDED_KALMAN")
        book = self._usable_book(view.book, timestamp_ms)
        spread = depth = 0.0
        if book is not None:
            spread = self._spread_bps(book)
            depth = _depth_usd(book, direction, 0.01 * (book.mid or 0.0))
        if depth < limits.crypto_min_depth_usd:
            reasons.append("LOW_LIQUIDITY")
        if spread > limits.crypto_max_spread_bps:
            reasons.append("HIGH_SPREAD")
        if regime.regime_type == "RANDOM_WALK":
            reasons.append("RANDOM_WALK_NOISE")

        cvd: ind.CvdTrend = "NEUTRAL"
        if bars.taker_buy_volume is not None:
            cvd = ind.cvd_trend(bars.close, bars.taker_buy_volume, bars.volume)
        adverse = "BEARISH_DIVERGENCE" if direction == "long" else "BULLISH_DIVERGENCE"
        if cvd == adverse:
            reasons.append("ADVERSE_CVD_DIVERGENCE")

        distance: float | None = None
        pool = False
        percentile = 0.5
        moved = 0.0
        if len(bars):
            price = float(bars.close[-1])
            atr = ind.atr(bars.high, bars.low, bars.close)
            percentile = ind.trailing_percentile(atr / bars.close)
            gaps = ind.open_fvgs(ind.detect_fvgs(bars.high, bars.low), bars.high, bars.low)
            distance = ind.nearest_fvg_distance_bps(price, gaps)
            if np.isfinite(atr[-1]):
                pivots = ind.detect_pivots(bars.high, bars.low)
                levels = ind.unswept_levels(pivots, bars.high, bars.low)
                pool = ind.inside_liquidity_pool(price, levels, 0.25 * float(atr[-1]))
            change = _moved(bars.close_ms, bars.close, timestamp_ms)
            if change is not None:
                sign = 1 if direction == "long" else -1
                moved = (change[1] / change[0] - 1) * 100 * sign
        return ContextEvaluation(
            symbol=symbol,
            timestamp_utc=timestamp_ms,
            direction=direction,
            regime=regime,
            order_flow=OrderFlowContext(
                cvd_trend=cvd,
                nearest_fvg_distance_bps=distance,
                inside_liquidity_pool=pool,
                spread_bps=spread,
                orderbook_depth_usd_1pct=depth,
            ),
            volatility_atr_percentile=percentile,
            already_moved_pct_1h=moved,
            tick_size=book.tick_size if book else None,
            environment_allows_entry=not reasons,
            blocking_reasons=reasons,
        )


class MappingSource:
    """Fuente en memoria a partir de un diccionario o de una función."""

    def __init__(
        self, views: Mapping[str, MarketView] | Callable[[str], MarketView | None]
    ) -> None:
        self._get = views if callable(views) else views.get

    def get(self, symbol: str) -> MarketView | None:
        return self._get(symbol)
