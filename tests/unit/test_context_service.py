from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np
import pytest

from src.optima_quant.context_service import (
    BookSnapshot,
    ContextEvaluation,
    ContextService,
    CryptoView,
    Direction,
    MappingSource,
    MarketView,
    PredictionMarketView,
)
from src.optima_quant.market_data import Bars, make_bars
from tests.fixtures.series import HOUR, fractional_path, prices_from

T = 600 * HOUR


def crypto_bars(
    close: np.ndarray, taker_share: float | np.ndarray = 0.5, last_close: float | None = None
) -> Bars:
    close = close.copy()
    if last_close is not None:
        close[-1] = last_close
    open_ = np.concatenate([[close[0]], close[:-1]])
    volume = np.full(len(close), 1e4)
    noise = np.random.default_rng(1).normal(0, 0.03, len(close))
    return make_bars(
        np.arange(len(close), dtype=np.int64) * HOUR,
        open_,
        np.maximum(open_, close) * 1.001,
        np.minimum(open_, close) * 0.999,
        close,
        volume,
        HOUR,
        volume * np.clip(taker_share + noise, 0, 1),
    )


def book(mid: float, spread: float, size: float, tick: float, at: int = T) -> BookSnapshot:
    return BookSnapshot(
        at, ((mid - spread / 2, size), (0.001, 9e9)), ((mid + spread / 2, size),), tick
    )


def evaluate(view: MarketView | None, direction: Direction = "long") -> ContextEvaluation:
    views = {} if view is None else {"x": view}
    return ContextService(MappingSource(views)).evaluate_context("x", T, direction)


def trending() -> np.ndarray:
    return prices_from(fractional_path(0.85, 600, 2), 0.004)


def crypto_view(bars: Bars) -> CryptoView:
    price = float(bars.close[-1])
    return CryptoView(bars, book(price, price * 1e-4, 1e6 / price, 0.01))


def test_clean_crypto_environment_is_allowed() -> None:
    result = evaluate(crypto_view(crypto_bars(trending())))
    assert result.regime.regime_type == "TRENDING"
    assert result.environment_allows_entry and not result.blocking_reasons


def test_kalman_overextension_blocks_only_in_entry_direction() -> None:
    path = trending()
    view = crypto_view(crypto_bars(path, last_close=path[-2] * 1.08))
    long, short = evaluate(view), evaluate(view, "short")
    assert "OVEREXTENDED_KALMAN" in long.blocking_reasons
    assert not long.environment_allows_entry
    assert long.already_moved_pct_1h == pytest.approx(8)
    assert "OVEREXTENDED_KALMAN" not in short.blocking_reasons
    assert short.already_moved_pct_1h == pytest.approx(-8)


def test_adverse_cvd_divergence_blocks() -> None:
    close = trending()
    close[-12:] = close[-13] * np.exp(0.003 * np.arange(1, 13))
    share = np.full(600, 0.5)
    share[-12:] = 0.1  # sube el precio mientras domina la venta agresiva
    view = crypto_view(crypto_bars(close, share))
    assert "ADVERSE_CVD_DIVERGENCE" in evaluate(view).blocking_reasons
    assert "ADVERSE_CVD_DIVERGENCE" not in evaluate(view, "short").blocking_reasons


def test_random_walk_spread_and_depth_block_crypto() -> None:
    bars = crypto_bars(prices_from(fractional_path(0.5, 600, 1)))
    price = float(bars.close[-1])
    reasons = evaluate(CryptoView(bars, book(price, price * 0.01, 1, 0.01))).blocking_reasons
    assert {"RANDOM_WALK_NOISE", "HIGH_SPREAD", "LOW_LIQUIDITY"} <= set(reasons)


def market(prices: list[float], snapshot: BookSnapshot | None, **extra: object) -> MarketView:
    times = T - np.arange(len(prices) - 1, -1, -1, dtype=np.int64) * (HOUR // 2)
    return PredictionMarketView(times, np.array(prices), snapshot, **extra)  # type: ignore[arg-type]


def test_polymarket_mode_allows_liquid_quiet_market() -> None:
    result = evaluate(
        market(
            [0.40, 0.41, 0.41, 0.42],
            book(0.42, 0.01, 5_000, 0.01),
            hourly_volume_usd=np.array([100.0, 100.0, 100.0, 900.0]),
        )
    )
    assert result.environment_allows_entry
    assert result.tick_size == 0.01
    assert result.volume_anomaly_ratio == 9
    assert result.order_flow.spread_bps == pytest.approx(0.01 / 0.42 * 1e4)


def test_polymarket_jump_blocks_chasing_but_not_the_other_side() -> None:
    view = market([0.30, 0.30, 0.60, 0.85], book(0.85, 0.01, 5_000, 0.01))
    chase = evaluate(view)
    assert chase.already_moved_pct_1h == pytest.approx(55)
    assert chase.blocking_reasons == ["OVEREXTENDED_KALMAN"]
    assert evaluate(view, "short").environment_allows_entry


@pytest.mark.parametrize(
    ("snapshot", "reason"),
    [
        (None, "LOW_LIQUIDITY"),
        (book(0.42, 0.01, 10, 0.01), "LOW_LIQUIDITY"),
        (book(0.42, 0.06, 5_000, 0.01), "HIGH_SPREAD"),
        (book(0.42, 0.01, 5_000, 0.01, at=T + 1), "LOW_LIQUIDITY"),  # libro futuro
        (book(0.42, 0.01, 5_000, 0.01, at=T - 61_000), "LOW_LIQUIDITY"),  # caducado
        (book(0.995, 0.001, 5_000, 0.001), "LOW_LIQUIDITY"),
        (BookSnapshot(T, (), ((0.4, 9_999.0),), 0.01), "LOW_LIQUIDITY"),
    ],
)
def test_polymarket_microstructure_blocks(snapshot: BookSnapshot | None, reason: str) -> None:
    assert reason in evaluate(market([0.42, 0.42], snapshot)).blocking_reasons


def test_minimum_tick_spread_on_cheap_token_is_not_penalised() -> None:
    result = evaluate(market([0.05, 0.05], book(0.05, 0.01, 50_000, 0.01)))
    assert result.order_flow.spread_bps == pytest.approx(2_000)
    assert "HIGH_SPREAD" not in result.blocking_reasons


def test_unknown_symbol_is_not_authorised() -> None:
    assert not evaluate(None).environment_allows_entry


def test_future_data_does_not_change_the_evaluation() -> None:
    bars = crypto_bars(prices_from(fractional_path(0.6, 900, 4)))
    snapshot = book(float(bars.close[599]), 0.01, 1e6, 0.01)
    full = evaluate(CryptoView(bars, snapshot))
    assert full == evaluate(CryptoView(bars.slice(0, 600), snapshot))
    past = market([0.4, 0.41], book(0.41, 0.01, 5_000, 0.01))
    assert isinstance(past, PredictionMarketView)
    extended = replace(
        past,
        times_ms=np.append(past.times_ms, T + 1),
        prices=np.append(past.prices, 0.99),
    )
    assert evaluate(past) == evaluate(extended)


def test_latency_is_below_50_ms() -> None:
    view = crypto_view(crypto_bars(trending()))
    samples = []
    for _ in range(40):
        start = perf_counter()
        evaluate(view)
        samples.append((perf_counter() - start) * 1000)
    assert np.percentile(samples, 95) < 50
