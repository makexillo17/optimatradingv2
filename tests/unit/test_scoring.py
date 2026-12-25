from __future__ import annotations

from math import sqrt

import numpy as np
import pytest

from src.anemona import scoring_engine as se
from src.anemona.episode_builder import Episode
from src.connectors.base import PriceSeries
from tests.fixtures.radar import DAY, HOUR, T0, episode, series


def test_wilson_reference_values() -> None:
    z2 = 1.96**2
    assert se.wilson_lower_bound(0, 0) == 0
    assert se.wilson_lower_bound(0, 10) == 0
    assert se.wilson_lower_bound(5, 5) == pytest.approx(5 / (5 + z2), abs=1e-12)
    for wins, n in ((8, 10), (50, 100), (3, 7), (199, 200)):
        bound = se.wilson_lower_bound(wins, n)
        # El límite es la raíz menor de (p - x)^2 = z^2 x (1 - x) / n.
        assert (wins / n - bound) ** 2 == pytest.approx(z2 * bound * (1 - bound) / n, abs=1e-12)
        assert bound < wins / n


def test_wilson_matches_textbook_formula_and_rejects_bad_input() -> None:
    p, n, z = 0.7, 40, 1.96
    centre = p + z * z / (2 * n)
    margin = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    assert se.wilson_lower_bound(28, 40) == pytest.approx((centre - margin) / (1 + z * z / n))
    with pytest.raises(ValueError):
        se.wilson_lower_bound(3, 2)


def test_profit_factor_and_top_share_edges() -> None:
    assert se.profit_factor([]) == 0
    assert se.profit_factor([5]) == 4.0
    assert se.profit_factor([-5]) == 0
    assert se.profit_factor([9, -3]) == 3
    assert se.profit_factor([90, -10]) == 9  # el tope solo sustituye al infinito
    assert se.top_trade_share([]) == se.top_trade_share([-1]) == 1.0
    assert se.top_trade_share([6, 2, 2, -50]) == pytest.approx(0.6)


def test_composite_formula_is_exact() -> None:
    assert se.composite_score(1, 4, 3, 0, 1) == pytest.approx(1.0)
    assert se.composite_score(0, 0, -9, 1, 0) == 0
    assert se.composite_score(0.6, 2, 1.5, 0.4, 0.5) == pytest.approx(
        0.18 + 0.10 + 0.125 + 0.09 + 0.05
    )
    assert se.composite_score(1, 99, 99, 0, 1) == pytest.approx(1.0)


def with_history(move: float, seed: int = 0, noise: float = 0.004) -> tuple[Episode, object]:
    rng = np.random.default_rng(seed)
    past = 0.5 + np.cumsum(rng.normal(0, noise, 24 * 14))
    entry = float(past[-1])
    item = episode(1, (len(past) - 1) * HOUR, first_price=entry, markout=move / entry)
    return item, series(past.tolist())


def test_timing_z_separates_anticipation_from_chance() -> None:
    skilled = [se.episode_timing_z(*with_history(0.10, s)) for s in range(12)]  # type: ignore[arg-type]
    assert se.timing_zscore([z for z in skilled if z is not None]) > 3
    rng = np.random.default_rng(42)
    totals = []
    for trial in range(200):
        zs = [
            se.episode_timing_z(
                *with_history(float(rng.normal(0, 0.004 * sqrt(24))), trial * 10 + k)  # type: ignore[arg-type]
            )
            for k in range(8)
        ]
        totals.append(se.timing_zscore([z for z in zs if z is not None]))
    assert abs(np.mean(totals)) < 0.3
    # Con timing al azar se supera 1,65 pocas veces (5 % teórico; la referencia es corta).
    assert np.mean(np.array(totals) >= 1.65) < 0.15


def test_timing_z_needs_history_and_ignores_the_future() -> None:
    item, prices = with_history(0.1)
    baseline = se.episode_timing_z(item, prices)  # type: ignore[arg-type]
    longer = series([*prices.prices.tolist(), 0.9, 0.1, 0.9])  # type: ignore[attr-defined]
    assert se.episode_timing_z(item, longer) == baseline
    assert se.episode_timing_z(episode(1), series([0.5] * 5)) is None
    assert se.episode_timing_z(episode(1, markout=None), series([0.5] * 500)) is None
    assert se.timing_zscore([]) == 0


def test_reference_returns_use_time_not_index() -> None:
    hourly = series([0.30 + 0.001 * i for i in range(400)])
    sparse = PriceSeries(hourly.times_ms[::3], hourly.prices[::3])
    opened = T0 + 399 * HOUR
    for prices in (hourly, sparse):
        returns = se._past_returns(prices, opened, DAY)
        assert returns == pytest.approx(np.full(len(returns), 0.024))
    assert len(se._past_returns(sparse, opened, DAY)) > 100


def test_flat_market_does_not_explode() -> None:
    item = episode(1, 399 * HOUR, markout=2.0)
    assert se.episode_timing_z(item, series([0.5] * 400)) == se.MAX_EPISODE_Z


def test_cadence_prefers_irregular_low_frequency() -> None:
    rng = np.random.default_rng(0)
    human = [episode(1, int(t)) for t in np.sort(rng.integers(0, 90 * DAY, 20))]
    cron = [episode(1, i * HOUR) for i in range(200)]
    same = {e.condition_id: "tema" for e in human}
    assert se.human_cadence_score(human, same) > 0.95
    assert se.human_cadence_score(cron, {}) < 0.05
    assert se.human_cadence_score([], {}) == 0
    assert 0 <= se.human_cadence_score([episode(1)], {}) <= 1


def test_score_ignores_open_and_incomplete_episodes() -> None:
    items = [
        episode(10, 0),
        episode(-5, DAY),
        episode(999, 2 * DAY, held=None),
        episode(999, 3 * DAY, incomplete=True),
    ]
    card = se.score_episodes(items, {}, {})
    assert (card.episodes_n, card.win_rate_raw, card.profit_factor) == (2, 0.5, 2.0)
    assert se.score_episodes([], {}, {}).composite_score == 0
    assert T0 % HOUR == 0
