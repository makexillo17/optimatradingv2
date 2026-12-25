from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from anthropic import APIConnectionError
from pydantic import ValidationError

from src.ai_auditor.client import Completion
from src.ai_auditor.schemas import AIAuditContextResponse, AIAuditInput, AIAuditUnavailable
from src.ai_auditor.service import (
    AIAuditor,
    AuditRecord,
    ModelTier,
    build_auditor,
    cache_key,
    load_prompt,
    select_tier,
)
from src.core.cache import DailyBudgetBreaker
from src.core.settings import Settings

VALID = {
    "classification": "RETAIL_CHASE",
    "catalyst_summary": "Sin catalizador",
    "already_priced_in_risk": "HIGH",
    "confidence_score": 0.3,
    "invalidation_factors": ["x"],
    "reasoning_bullets": ["a", "b"],
}
EVENT = AIAuditInput(
    venue="polymarket",
    market_symbol="mercado",
    direction="long",
    notional_usd=9_000,
    optima_regime="TRENDING",
    kalman_deviation_zscore=0.4,
    recent_headlines=["uno", "dos"],
)


class FakeProvider:
    def __init__(self, reply: object) -> None:
        self.reply = reply
        self.calls: list[str] = []

    async def complete(self, *, model: str, **_: object) -> Completion:
        self.calls.append(model)
        if isinstance(self.reply, BaseException):
            raise self.reply
        if self.reply == "lento":
            await asyncio.sleep(5)
        assert isinstance(self.reply, Completion)
        return self.reply


def ok(text: str = json.dumps(VALID), stop: str = "end_turn") -> Completion:
    return Completion(text, stop, "modelo-real", 1_000, 500)


def auditor(
    provider: FakeProvider, budget: float = 1.0, records: list[AuditRecord] | None = None
) -> tuple[AIAuditor, DailyBudgetBreaker]:
    breaker = DailyBudgetBreaker(budget)

    async def record(item: AuditRecord) -> None:
        if records is not None:
            records.append(item)

    tiers = {"fast": ModelTier("rapido", 1, 5), "reasoning": ModelTier("profundo", 2, 10)}
    return AIAuditor(provider, tiers, breaker, 0.05, record), breaker  # type: ignore[arg-type]


async def test_valid_response_is_cached_costed_and_recorded() -> None:
    provider, records = FakeProvider(ok()), []
    service, breaker = auditor(provider, records=records)
    first = await service.audit(EVENT, "fast", 0)
    second = await service.audit(EVENT, "fast", 1_000)
    assert isinstance(first, AIAuditContextResponse) and first == second
    assert provider.calls == ["rapido"]
    assert breaker.spent_usd == pytest.approx((1_000 * 1 + 500 * 5) / 1e6)
    assert (records[0].model, records[0].input_tokens) == ("modelo-real", 1_000)


async def test_fast_cache_does_not_answer_reasoning_requests() -> None:
    provider = FakeProvider(ok())
    service, _ = auditor(provider)
    await service.audit(EVENT, "fast", 0)
    await service.audit(EVENT, "reasoning", 0)
    assert provider.calls == ["rapido", "profundo"]


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        ("lento", "timeout"),
        (APIConnectionError(request=httpx.Request("POST", "https://x")), "provider_error"),
        (RuntimeError("clave secreta"), "unexpected_error"),
        (ok("{no json"), "invalid_response"),
        (ok(json.dumps({**VALID, "confidence_score": 7})), "invalid_response"),
        (ok(stop="refusal"), "stop_reason:refusal"),
        (ok(stop="max_tokens"), "stop_reason:max_tokens"),
        (ok(stop="schema_enforcement_failed"), "stop_reason:schema"),
    ],
)
async def test_every_failure_degrades_and_is_not_cached(reply: object, reason: str) -> None:
    provider, records = FakeProvider(reply), []
    service, breaker = auditor(provider, records=records)
    for _ in range(2):
        result = await service.audit(EVENT, "fast", 0)
        assert isinstance(result, AIAuditUnavailable)
        assert result.reason.startswith(reason)
        assert "secreta" not in result.reason
    assert len(provider.calls) == len(records) == 2
    assert breaker.spent_usd > 0


async def test_budget_breaker_stops_calls_before_overspending() -> None:
    provider = FakeProvider(Completion(json.dumps(VALID), "end_turn", "m", 1_000, 2_000))
    service, breaker = auditor(provider, budget=0.05)
    results = [
        await service.audit(EVENT.model_copy(update={"market_symbol": str(i)}), "fast", 0)
        for i in range(20)
    ]
    assert isinstance(results[0], AIAuditContextResponse)
    assert results[-1] == AIAuditUnavailable(reason="daily_budget_exceeded")
    assert 0 < len(provider.calls) < 20
    assert breaker.spent_usd <= 0.05


async def test_zero_budget_and_missing_configuration_make_no_calls() -> None:
    provider = FakeProvider(ok())
    service, _ = auditor(provider, budget=0)
    assert isinstance(await service.audit(EVENT, "fast", 0), AIAuditUnavailable)
    assert not provider.calls
    bare = await build_auditor(Settings(_env_file=None), None)  # type: ignore[call-arg]
    assert await bare.audit(EVENT, "fast", 0) == AIAuditUnavailable(reason="not_configured")


async def test_recorder_failure_does_not_break_the_audit() -> None:
    async def broken(_: AuditRecord) -> None:
        raise ConnectionError

    service = AIAuditor(
        FakeProvider(ok()), {"fast": ModelTier("m", 1, 1)}, DailyBudgetBreaker(1), 1, broken
    )
    assert isinstance(await service.audit(EVENT, "fast", 0), AIAuditContextResponse)


def test_tier_routing() -> None:
    assert select_tier("active", True, 5_000, 5_000) == "reasoning"
    assert select_tier("active", False, 5_000, 5_000) == "fast"
    assert select_tier("active", True, 4_999, 5_000) == "fast"
    assert select_tier("probation", True, 9_999, 5_000) == "fast"


def test_cache_key_components() -> None:
    base = cache_key(EVENT, 0)
    assert base == cache_key(EVENT, 899_999)
    assert base != cache_key(EVENT, 900_000)
    assert base != cache_key(EVENT.model_copy(update={"direction": "short"}), 0)
    assert base != cache_key(EVENT.model_copy(update={"recent_headlines": ["otra"]}), 0)


def test_models_require_prices() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ai_model_fast="m")  # type: ignore[call-arg]


def test_prompt_is_versioned_and_no_model_id_in_python() -> None:
    assert "JSON" in load_prompt()
    for path in Path("src").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "claude-" not in source and "gpt-" not in source, path
