from __future__ import annotations

from dataclasses import replace

import pytest

from src.anemona.scoring_engine import ScoreCard
from src.anemona.state_machine import OosStats, Snapshot, next_transition, oos_stats
from tests.fixtures.radar import DAY, T0, episode

GOOD = ScoreCard(6, 1.0, 0.60, 4.0, 3.0, 0.3, 0.9, 0.85)
OOS = OosStats(5, 2.0, 0.05, 0, 0.0)
NOW = T0 + 40 * DAY


def snap(status: str = "candidate", **extra: object) -> Snapshot:
    base = Snapshot(
        status=status,  # type: ignore[arg-type]
        score=GOOD,
        oos=OOS,
        is_bot=False,
        is_infrastructure=False,
        promoted_at_ms=None if status == "candidate" else T0,
        last_activity_ms=NOW,
        trades_per_day=1.0,
        baseline_trades_per_day=1.0,
    )
    return replace(base, **extra)  # type: ignore[arg-type]


def target(item: Snapshot) -> str | None:
    result = next_transition(item, NOW)
    return result.target if result else None


def test_candidate_goes_to_probation_never_straight_to_active() -> None:
    assert target(snap()) == "probation"


@pytest.mark.parametrize(
    "change",
    [
        {"episodes_n": 4},
        {"composite_score": 0.6799},
        {"wilson_lb": 0.5199},
        {"profit_factor": 1.79},
        {"top_trade_share": 0.50},
    ],
)
def test_each_promotion_threshold_blocks(change: dict[str, float]) -> None:
    assert target(snap(score=replace(GOOD, **change))) is None


def test_bot_is_not_promoted() -> None:
    assert target(snap(is_bot=True)) is None
    assert target(snap("probation", is_bot=True)) is None


def test_quarantine_by_episodes_or_by_time() -> None:
    assert target(snap("probation")) == "active"
    three = replace(OOS, episodes_n=3)
    assert target(snap("probation", oos=three)) == "active"  # han pasado 40 días
    assert target(snap("probation", oos=three, promoted_at_ms=NOW - 29 * DAY)) is None
    assert target(snap("probation", oos=replace(OOS, episodes_n=2))) is None


@pytest.mark.parametrize(
    "change",
    [{"profit_factor": 1.49}, {"mean_markout_24h": 0.0}, {"mean_markout_24h": None}],
)
def test_quarantine_requirements(change: dict[str, float]) -> None:
    assert target(snap("probation", oos=replace(OOS, **change))) is None


def test_no_activation_without_out_of_sample_evidence() -> None:
    old = [episode(50, i * DAY) for i in range(20)]
    stats = oos_stats(old, T0 + 30 * DAY)
    assert stats.episodes_n == 0
    assert target(snap("probation", oos=stats)) is None
    assert target(snap("probation", promoted_at_ms=None)) is None
    assert target(snap("probation", score=replace(GOOD, composite_score=0.649))) is None


def test_episode_opened_at_promotion_instant_is_in_sample() -> None:
    items = [episode(1, 0), episode(1, 1)]
    assert oos_stats(items, T0).episodes_n == 1


@pytest.mark.parametrize("status", ["probation", "active"])
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"oos": replace(OOS, failure_streak=3)}, "oos_failure_streak"),
        ({"oos": replace(OOS, drawdown=0.41)}, "drawdown"),
        ({"trades_per_day": 5.01}, "frequency_shift"),
        ({"last_activity_ms": NOW - 181 * DAY}, "inactivity"),
    ],
)
def test_decay_rules(status: str, change: dict[str, object], reason: str) -> None:
    result = next_transition(snap(status, **change), NOW)
    assert result is not None and (result.target, result.reason) == ("decayed", reason)


def test_decay_limits_are_strict() -> None:
    edge = snap(
        "active",
        oos=replace(OOS, failure_streak=2, drawdown=0.40),
        trades_per_day=5.0,
        last_activity_ms=NOW - 180 * DAY,
    )
    assert target(edge) is None


def test_ignored_is_terminal_and_reachable_from_any_state() -> None:
    for status in ("candidate", "probation", "active", "decayed"):
        assert target(snap(status, is_infrastructure=True)) == "ignored"
    assert target(snap("ignored", is_infrastructure=True)) is None
    assert target(snap("decayed")) is None


def test_failure_streak_and_drawdown() -> None:
    items = [episode(20, 1), *(episode(-90, i * DAY, markout=-0.2) for i in range(1, 6))]
    stats = oos_stats(items, T0)
    assert stats.failure_streak == 5
    assert stats.drawdown == pytest.approx(0.45 / 1.02)
    # Una pérdida con markout favorable corta la racha.
    assert oos_stats([*items, episode(-10, 9 * DAY, markout=0.1)], T0).failure_streak == 0
