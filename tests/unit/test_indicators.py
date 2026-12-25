from __future__ import annotations

import numpy as np
import pytest

from src.optima_quant import indicators as ind
from src.optima_quant.strategies import MODULES, combine, filter_by_regime, relative_volume
from tests.fixtures.series import fractional_path, prices_from, random_bars


def mean_hurst(h: float) -> float:
    return float(
        np.mean([ind.hurst_exponent(prices_from(fractional_path(h, 256, s))) for s in range(30)])
    )


def test_hurst_converges_on_random_walk() -> None:
    assert mean_hurst(0.5) == pytest.approx(0.5, abs=0.03)


def test_hurst_detects_persistence_and_reversion() -> None:
    assert mean_hurst(0.75) > 0.60
    assert mean_hurst(0.25) < 0.40


def test_hurst_on_trend_and_mean_reverting_prices() -> None:
    rng = np.random.default_rng(3)
    trend = 100 * np.exp(np.cumsum(0.01 + rng.normal(0, 0.005, 300)))
    assert ind.hurst_exponent(trend) > 0.60
    x = np.zeros(300)
    for i in range(1, 300):
        x[i] = 0.5 * x[i - 1] + rng.normal(0, 0.01)
    assert ind.hurst_exponent(100 * np.exp(x)) < 0.40


def test_hurst_false_positive_rate_on_random_walk_is_bounded() -> None:
    labels = [
        ind.classify_regime(ind.hurst_exponent(prices_from(fractional_path(0.5, 256, s))))
        for s in range(200)
    ]
    assert labels.count("RANDOM_WALK") / len(labels) > 0.82


@pytest.mark.parametrize("prices", [np.array([]), np.full(300, 5.0), np.array([1.0, 2.0])])
def test_hurst_edge_cases_are_uninformative(prices: np.ndarray) -> None:
    assert ind.hurst_exponent(prices) == 0.5


def test_kalman_converges_to_constant_price_without_divergence() -> None:
    rng = np.random.default_rng(1)
    noisy = 100 * np.exp(rng.normal(0, 0.01, 5000))
    result = ind.KalmanFilter().run(noisy)
    assert np.isfinite(result.level).all() and np.isfinite(result.zscore).all()
    error = np.abs(result.level[1000:] / 100 - 1)
    assert error.mean() < 0.004  # menor que el ruido de medición (0,8 % en media)


def test_kalman_zscore_is_calibrated_and_flags_a_jump() -> None:
    bars = random_bars(3000, seed=5)
    z = ind.KalmanFilter().run(bars.close).zscore[200:]
    assert 0.8 < z.std() < 1.25
    jumped = np.concatenate([bars.close[:500], [bars.close[499] * 1.10]])
    assert ind.KalmanFilter().run(jumped).zscore[-1] > 5


@pytest.mark.parametrize("size", [0, 1, 2])
def test_kalman_short_series(size: int) -> None:
    assert len(ind.KalmanFilter().run(np.full(size, 10.0)).level) == size


def test_kalman_constant_series_has_zero_deviation() -> None:
    assert (ind.KalmanFilter().run(np.full(200, 10.0)).zscore == 0).all()


def test_atr_matches_hand_calculation() -> None:
    high = np.array([10.0, 12.0, 11.0])
    low = np.array([9.0, 10.0, 7.0])
    close = np.array([9.5, 11.0, 8.0])
    # TR = 1; max(2, 2,5, 0,5) = 2,5; max(4, 0, 4) = 4
    out = ind.atr(high, low, close, period=2)
    assert np.isnan(out[0])
    assert out[1:] == pytest.approx([1.75, 2.875])


def test_fvg_exists_only_after_third_candle_closes() -> None:
    high = np.array([10.0, 13.0, 14.0, 14.0])
    low = np.array([9.0, 10.0, 11.0, 10.5])
    assert ind.detect_fvgs(high[:2], low[:2]) == []
    gaps = ind.detect_fvgs(high[:3], low[:3])
    assert gaps == [ind.FairValueGap(1, 10.0, 11.0, 2)]
    assert ind.open_fvgs(gaps, high, low) == gaps
    assert ind.open_fvgs(gaps, high, np.array([9.0, 10.0, 11.0, 9.9])) == []
    assert ind.nearest_fvg_distance_bps(10.5, gaps) == 0.0
    assert ind.nearest_fvg_distance_bps(20.0, gaps) == pytest.approx(4500)
    assert ind.nearest_fvg_distance_bps(20.0, []) is None


def test_pivot_is_confirmed_k_bars_later() -> None:
    high = np.array([1.0, 2.0, 5.0, 3.0, 2.0])
    low = high - 0.5
    assert ind.detect_pivots(high[:4], low[:4]) == []
    pivots = ind.detect_pivots(high, low)
    assert [(p.kind, p.index, p.confirmed_at) for p in pivots] == [("high", 2, 4)]
    assert ind.unswept_levels(pivots, high, low) == pivots
    assert ind.unswept_levels(pivots, np.append(high, 6.0), np.append(low, 5.0)) == []
    assert ind.inside_liquidity_pool(5.1, pivots, 0.2)
    assert not ind.inside_liquidity_pool(4.0, pivots, 0.2)


def test_cvd_trend_directions() -> None:
    n = 120
    rng = np.random.default_rng(2)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    volume = np.full(n, 100.0)
    taker = 50 + rng.normal(0, 5, n)

    def ending(price_step: float, buy: float) -> str:
        c, t = close.copy(), taker.copy()
        c[-12:] = c[-13] * np.exp(price_step * np.arange(1, 13))
        t[-12:] = buy
        return ind.cvd_trend(c, t, volume)

    assert ending(0.004, 90) == "CONFIRMING"
    assert ending(-0.004, 10) == "CONFIRMING"
    assert ending(0.004, 10) == "BEARISH_DIVERGENCE"
    assert ending(-0.004, 90) == "BULLISH_DIVERGENCE"
    assert ind.cvd_trend(close[:10], taker[:10], volume[:10]) == "NEUTRAL"
    assert ind.cvd_trend(np.full(n, 5.0), taker, volume) == "NEUTRAL"


def test_trailing_percentile_excludes_current_value_from_reference() -> None:
    assert ind.trailing_percentile(np.arange(100.0)) == 1.0
    assert ind.trailing_percentile(-np.arange(100.0)) == 0.0
    assert ind.trailing_percentile(np.full(100, 3.0)) == 0.5
    assert ind.trailing_percentile(np.arange(5.0)) == 0.5


@pytest.mark.parametrize("cut", [310, 377, 450])
def test_no_look_ahead_in_any_indicator(cut: int) -> None:
    """Truncar la serie no puede cambiar ningún valor ya emitido."""
    full, part = random_bars(600), random_bars(600).slice(0, cut)
    for compute in (
        lambda b: ind.atr(b.high, b.low, b.close),
        lambda b: ind.rolling_hurst(b.close),
        lambda b: ind.KalmanFilter().run(b.close).zscore,
        lambda b: ind.KalmanFilter().run(b.close).level,
        relative_volume,
    ):
        np.testing.assert_array_equal(compute(full)[:cut], compute(part))
    known = [p for p in ind.detect_pivots(full.high, full.low) if p.confirmed_at < cut]
    assert known == ind.detect_pivots(part.high, part.low)


@pytest.mark.parametrize("name", list(MODULES))
def test_no_look_ahead_in_strategies(name: str) -> None:
    full = random_bars(600)
    whole, part = MODULES[name](full), MODULES[name](full.slice(0, 420))
    np.testing.assert_array_equal(whole.side[:420], part.side)
    if whole.stop is not None and part.stop is not None:
        np.testing.assert_array_equal(whole.stop[:420], part.stop)


def test_combination_and_regime_filter() -> None:
    bars = random_bars(400)
    parts = [module(bars) for module in MODULES.values()]
    assert set(np.unique(combine(parts).side)) <= {-1, 0, 1}
    filtered = filter_by_regime(parts[0], np.full(400, 0.5))
    assert not filtered.side.any()
    assert not filter_by_regime(parts[0], np.full(400, np.nan)).side.any()
