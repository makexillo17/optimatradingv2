"""Cliente del proveedor de IA. Es el único módulo que conoce el SDK."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol, cast

from anthropic import AsyncAnthropic, transform_schema, types

from src.ai_auditor.schemas import AIAuditContextResponse, AIAuditInput, Tier

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass(frozen=True)
class Completion:
    text: str
    stop_reason: str
    model: str
    input_tokens: int
    output_tokens: int


class Provider(Protocol):
    async def complete(
        self, *, model: str, tier: Tier, system: str, event: AIAuditInput, max_tokens: int
    ) -> Completion: ...


class AnthropicProvider:
    def __init__(self, api_key: str, timeout: float, reasoning_fallback: bool) -> None:
        # Un solo reintento: el plazo total lo impone el servicio.
        self._client = AsyncAnthropic(api_key=api_key, timeout=timeout, max_retries=1)
        self._reasoning_fallback = reasoning_fallback

    async def complete(
        self, *, model: str, tier: Tier, system: str, event: AIAuditInput, max_tokens: int
    ) -> Completion:
        reasoning = tier == "reasoning"
        output_config = {
            "effort": "medium" if reasoning else "low",
            "format": {"type": "json_schema", "schema": transform_schema(AIAuditContextResponse)},
        }
        messages: list[types.beta.BetaMessageParam] = [
            {"role": "user", "content": json.dumps(event.model_dump(), ensure_ascii=False)}
        ]
        config = cast("types.beta.BetaOutputConfigParam", output_config)
        if reasoning and self._reasoning_fallback:
            # Si el modelo declina la petición, la API la repite en su modelo de respaldo.
            response = await self._client.beta.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
                output_config=config,
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        else:
            response = await self._client.beta.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
                output_config=config,
            )
        usage = response.usage
        # `iterations` detalla cada modelo que intervino; sin ella basta el total.
        parts = [
            (getattr(i, "input_tokens", 0), getattr(i, "output_tokens", 0))
            for i in usage.iterations or []
        ] or [(usage.input_tokens, usage.output_tokens)]
        return Completion(
            text="".join(block.text for block in response.content if block.type == "text"),
            stop_reason=str(response.stop_reason),
            model=str(response.model),
            input_tokens=sum(p[0] for p in parts),
            output_tokens=sum(p[1] for p in parts),
        )

    async def aclose(self) -> None:
        await self._client.close()
