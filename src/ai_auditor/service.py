"""Enrutamiento por niveles, caché, presupuesto y modo degradado."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, time
from pathlib import Path
from time import perf_counter
from uuid import UUID, uuid4

from anthropic import AnthropicError
from pydantic import ValidationError
from sqlalchemy import func, select

from src.ai_auditor.client import AnthropicProvider, Completion, Provider
from src.ai_auditor.schemas import (
    AIAuditContextResponse,
    AIAuditInput,
    AIAuditUnavailable,
    AuditResult,
    Tier,
)
from src.core.cache import DailyBudgetBreaker, TTLCache
from src.core.clock import utc_now
from src.core.db import Database
from src.core.logging import log_event
from src.core.models import AIAuditLog
from src.core.settings import Settings

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v1_audit_event"
CACHE_TTL_SECONDS = 15 * 60
MAX_TOKENS: dict[Tier, int] = {"fast": 2_000, "reasoning": 6_000}
MAX_HEADLINES = 10
MAX_TEXT = 300
MAX_RULES = 3_000


@dataclass(frozen=True)
class ModelTier:
    model: str
    input_usd_per_mtok: float
    output_usd_per_mtok: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        total = input_tokens * self.input_usd_per_mtok + output_tokens * self.output_usd_per_mtok
        return total / 1e6


@dataclass(frozen=True)
class AuditRecord:
    request_id: UUID
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int
    response: dict[str, object]


Recorder = Callable[[AuditRecord], Awaitable[None]]


def select_tier(
    entity_status: str, passes_filters: bool, notional_usd: float, min_notional_usd: float
) -> Tier:
    """El modelo de razonamiento queda reservado a entidades activas con evento relevante."""
    relevant = passes_filters and notional_usd >= min_notional_usd
    return "reasoning" if entity_status == "active" and relevant else "fast"


def cache_key(event: AIAuditInput, timestamp_ms: int) -> str:
    bucket = timestamp_ms // (CACHE_TTL_SECONDS * 1000)
    catalyst = hashlib.sha256("\n".join(sorted(event.recent_headlines)).encode()).hexdigest()
    raw = f"{event.market_symbol}:{event.direction}:{bucket}:{catalyst}"
    return hashlib.sha256(raw.encode()).hexdigest()


def load_prompt(version: str = PROMPT_VERSION) -> str:
    return (Path(__file__).parent / "prompts" / f"{version}.txt").read_text(encoding="utf-8")


def _bounded(event: AIAuditInput) -> AIAuditInput:
    return event.model_copy(
        update={
            "market_symbol": event.market_symbol[:MAX_TEXT],
            "resolution_rules": event.resolution_rules[:MAX_RULES],
            "recent_headlines": [h[:MAX_TEXT] for h in event.recent_headlines[:MAX_HEADLINES]],
        }
    )


class AIAuditor:
    def __init__(
        self,
        provider: Provider | None,
        tiers: dict[Tier, ModelTier],
        breaker: DailyBudgetBreaker,
        timeout_seconds: float,
        recorder: Recorder | None = None,
    ) -> None:
        self._provider = provider
        self._tiers = tiers
        self._breaker = breaker
        self._timeout = timeout_seconds
        self._recorder = recorder
        self._prompt = load_prompt()
        # Una caché por nivel: un triaje rápido no debe sustituir a una auditoría profunda.
        self._caches: dict[Tier, TTLCache[AIAuditContextResponse]] = {
            "fast": TTLCache(CACHE_TTL_SECONDS),
            "reasoning": TTLCache(CACHE_TTL_SECONDS),
        }

    async def audit(self, event: AIAuditInput, tier: Tier, timestamp_ms: int) -> AuditResult:
        """Nunca lanza por fallos del proveedor: devuelve AIAuditUnavailable."""
        config = self._tiers.get(tier)
        if self._provider is None or config is None:
            return AIAuditUnavailable(reason="not_configured")
        event = _bounded(event)
        key = cache_key(event, timestamp_ms)
        cached = self._caches[tier].get(key)
        if cached is not None:
            return cached

        # Un token por carácter es una cota superior amplia del texto enviado (más el esquema).
        max_input = len(self._prompt) + len(event.model_dump_json()) + 1_000
        reserved = config.cost(max_input, MAX_TOKENS[tier])
        if not self._breaker.try_reserve(reserved):
            log_event(logger, "ai_budget_exhausted", level=logging.WARNING, tier=tier)
            return AIAuditUnavailable(reason="daily_budget_exceeded")

        start = perf_counter()
        completion: Completion | None = None
        try:
            async with asyncio.timeout(self._timeout):
                completion = await self._provider.complete(
                    model=config.model,
                    tier=tier,
                    system=self._prompt,
                    event=event,
                    max_tokens=MAX_TOKENS[tier],
                )
            result = self._parse(completion)
        except TimeoutError:
            result = AIAuditUnavailable(reason="timeout")
        except AnthropicError as exc:
            result = AIAuditUnavailable(reason=f"provider_error:{type(exc).__name__}")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log_event(logger, "ai_unexpected_error", level=logging.ERROR, error=type(exc).__name__)
            result = AIAuditUnavailable(reason="unexpected_error")

        latency = int((perf_counter() - start) * 1000)
        if completion is None:
            # No se sabe si el proveedor facturó: se conserva la reserva completa.
            cost, used = reserved, (0, 0)
        else:
            used = (completion.input_tokens, completion.output_tokens)
            cost = config.cost(*used)
            self._breaker.settle(reserved, cost)
        if isinstance(result, AIAuditContextResponse):
            self._caches[tier].set(key, result)
        model = completion.model if completion else config.model
        await self._record(
            AuditRecord(uuid4(), model, *used, cost, latency, result.model_dump(mode="json"))
        )
        return result

    @staticmethod
    def _parse(completion: Completion) -> AuditResult:
        if completion.stop_reason != "end_turn":
            return AIAuditUnavailable(reason=f"stop_reason:{completion.stop_reason}")
        try:
            return AIAuditContextResponse.model_validate_json(completion.text)
        except ValidationError:
            return AIAuditUnavailable(reason="invalid_response")

    async def _record(self, record: AuditRecord) -> None:
        log_event(
            logger,
            "ai_audit",
            latency_ms=record.latency_ms,
            model=record.model,
            cost_usd=round(record.cost_usd, 6),
            status=record.response.get("status", "ok"),
        )
        if self._recorder is None:
            return
        try:
            await self._recorder(record)
        except Exception as exc:  # la auditoría no debe tumbar el flujo de alertas
            log_event(logger, "ai_log_failed", level=logging.ERROR, error=type(exc).__name__)


def database_recorder(database: Database) -> Recorder:
    async def record(item: AuditRecord) -> None:
        async with database.sessions.begin() as session:
            session.add(
                AIAuditLog(
                    request_id=item.request_id,
                    prompt_version=PROMPT_VERSION,
                    model_name=item.model[:64],
                    input_tokens=item.input_tokens,
                    output_tokens=item.output_tokens,
                    estimated_cost_usd=item.cost_usd,
                    latency_ms=item.latency_ms,
                    response_json=item.response,
                )
            )

    return record


async def spent_today(database: Database, now: datetime | None = None) -> float:
    midnight = datetime.combine((now or utc_now()).date(), time(), UTC)
    query = select(func.coalesce(func.sum(AIAuditLog.estimated_cost_usd), 0)).where(
        AIAuditLog.created_at >= midnight
    )
    async with database.sessions() as session:
        return float((await session.execute(query)).scalar_one())


async def build_auditor(settings: Settings, database: Database | None) -> AIAuditor:
    """Sin clave o sin modelos configurados, el auditor queda en modo degradado."""
    tiers: dict[Tier, ModelTier] = {}
    if settings.ai_model_fast:
        tiers["fast"] = ModelTier(
            settings.ai_model_fast,
            settings.ai_fast_input_usd_per_mtok,
            settings.ai_fast_output_usd_per_mtok,
        )
    if settings.ai_model_reasoning:
        tiers["reasoning"] = ModelTier(
            settings.ai_model_reasoning,
            settings.ai_reasoning_input_usd_per_mtok,
            settings.ai_reasoning_output_usd_per_mtok,
        )
    provider = None
    if settings.anthropic_api_key is not None and tiers:
        provider = AnthropicProvider(
            settings.anthropic_api_key.get_secret_value(),
            settings.ai_timeout_seconds,
            settings.ai_reasoning_fallback,
        )
    breaker = DailyBudgetBreaker(settings.ai_max_daily_usd)
    if database is not None:
        breaker.seed(await spent_today(database))
    recorder = database_recorder(database) if database is not None else None
    return AIAuditor(provider, tiers, breaker, settings.ai_timeout_seconds, recorder)
