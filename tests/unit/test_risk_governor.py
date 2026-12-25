from __future__ import annotations

import pytest

from src.optima_quant.risk_governor import PaperSignal, RiskGovernor


def signal(actor: str, at: int = 0, **extra: object) -> PaperSignal:
    values = {
        "actor": actor,
        "cohort": "c",
        "correlation_key": "evento",
        "outcome": "YES",
        "side": "long",
        "notional_usd": 800.0,
        "timestamp_ms": at,
    }
    return PaperSignal(**{**values, **extra})  # type: ignore[arg-type]


def test_drawdown_thresholds_are_exact() -> None:
    governor = RiskGovernor(10_000)
    assert governor.record_pnl("c", -499.99) == "normal"
    assert governor.record_pnl("c", -0.01) == "reduced"
    assert governor.weight("c") == 0.5
    assert governor.record_pnl("c", -499.99) == "reduced"
    assert governor.record_pnl("c", -0.01) == "paused"
    assert governor.weight("c") == 0


def test_drawdown_is_measured_from_the_peak() -> None:
    governor = RiskGovernor(10_000)
    governor.record_pnl("c", 10_000)
    assert governor.record_pnl("c", -1_000) == "reduced"
    assert governor.drawdown("c") == pytest.approx(0.05)
    assert governor.record_pnl("c", 500) == "normal"


def test_pause_requires_human_review() -> None:
    governor = RiskGovernor(10_000)
    governor.record_pnl("c", -1_000)
    assert governor.record_pnl("c", 5_000) == "paused"
    governor.resume_after_review("c")
    assert governor.state("c") == "normal"


def test_cohorts_are_independent() -> None:
    governor = RiskGovernor(10_000)
    governor.record_pnl("a", -2_000)
    assert (governor.state("a"), governor.state("b")) == ("paused", "normal")


def test_correlated_signals_make_one_alert_without_adding_notional() -> None:
    alerts = RiskGovernor().consolidate([signal("a"), signal("b", 10), signal("d", 20)])
    assert len(alerts) == 1
    assert (alerts[0].conviction, alerts[0].notional_usd) == ("high", 800)
    assert alerts[0].actors == ("a", "b", "d")


def test_same_actor_twice_is_not_consensus() -> None:
    assert RiskGovernor().consolidate([signal("a"), signal("a", 5)])[0].conviction == "single"


def test_opposite_thesis_or_distant_time_are_separate() -> None:
    governor = RiskGovernor()
    assert len(governor.consolidate([signal("a"), signal("b", outcome="NO")])) == 2
    assert len(governor.consolidate([signal("a"), signal("b", side="short")])) == 2
    assert len(governor.consolidate([signal("a"), signal("b", 3_600_001)])) == 2


def test_notional_cap_reduction_and_pause() -> None:
    governor = RiskGovernor(10_000)
    assert governor.paper_notional("c", 50_000) == 1_000
    governor.record_pnl("c", -500)
    assert governor.paper_notional("c", 50_000) == pytest.approx(475)
    governor.record_pnl("c", -600)
    assert governor.consolidate([signal("a")]) == []


def test_invalid_capital() -> None:
    with pytest.raises(ValueError):
        RiskGovernor(0)
