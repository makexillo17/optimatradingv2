"""Entrega de alertas a Telegram, Discord o un webhook propio."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

import httpx

from src.core.logging import log_event
from src.core.settings import Settings

logger = logging.getLogger(__name__)
MAX_TEXT = 1_900  # Discord admite 2.000 caracteres y Telegram 4.096


@dataclass(frozen=True, slots=True)
class AlertMessage:
    alert_id: str
    question: str
    outcome: str
    url: str
    action: str
    notional_usd: float
    price: float
    context: dict[str, Any]
    ai_audit: dict[str, Any]
    risk: dict[str, Any]
    oos: dict[str, Any]

    def text(self) -> str:
        reasons = self.context.get("blocking_reasons") or []
        regime = self.context.get("regime", {})
        flow = self.context.get("order_flow", {})
        entry = "favorable" if not reasons else "bloqueado: " + ", ".join(reasons)
        if self.ai_audit.get("classification"):
            verdict = (
                f"{self.ai_audit['classification']} "
                f"(confianza {self.ai_audit['confidence_score']:.2f}). "
                f"{self.ai_audit['catalyst_summary']}"
            )
        else:
            verdict = f"no disponible ({self.ai_audit.get('reason', 'sin datos')})"
        factor, markout = self.oos.get("profit_factor"), self.oos.get("mean_markout_24h")
        history = f"{self.oos.get('episodes_n', 0)} episodios"
        if factor is not None:
            history += f", PF {factor:.2f}"
        if markout is not None:
            history += f", markout 24 h {markout:+.1%}"
        lines = [
            f"[PAPER] {self.action.upper()} {self.outcome} a {self.price:.3f}",
            self.question,
            f"Nocional de la cuenta: ${self.notional_usd:,.0f}",
            f"Entorno: {entry}",
            f"Régimen {regime.get('regime_type')} · spread {flow.get('spread_bps', 0):.0f} bps · "
            f"movido 1 h {self.context.get('already_moved_pct_1h', 0):+.1f} pts",
            f"Riesgo: {self.risk.get('state')} · convicción {self.risk.get('conviction')} · "
            f"nocional simulado ${self.risk.get('authorized_usd', 0):,.0f}",
            f"IA: {verdict}",
            f"Fuera de muestra: {history}",
        ]
        return "\n".join(lines)[: MAX_TEXT - len(self.url) - 1] + "\n" + self.url


class Notifier:
    def __init__(
        self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._client = httpx.AsyncClient(timeout=10, transport=transport)
        self._telegram = settings.telegram_bot_token
        self._chat = settings.telegram_chat_id
        self._discord = settings.discord_webhook_url
        self._webhook = settings.alert_webhook_url

    @property
    def enabled(self) -> bool:
        return bool((self._telegram and self._chat) or self._discord or self._webhook)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def send(self, message: AlertMessage) -> bool:
        """True si al menos un canal la aceptó."""
        text = message.text()
        jobs = []
        if self._telegram and self._chat:
            url = f"https://api.telegram.org/bot{self._telegram.get_secret_value()}/sendMessage"
            jobs.append(self._post("telegram", url, {"chat_id": self._chat, "text": text}))
        if self._discord:
            # Sin menciones: los nombres de mercado son texto ajeno.
            body = {"content": text, "allowed_mentions": {"parse": []}}
            jobs.append(self._post("discord", self._discord.get_secret_value(), body))
        if self._webhook:
            body = {"alert_id": message.alert_id, "text": text, "url": message.url}
            jobs.append(self._post("webhook", self._webhook.get_secret_value(), body))
        return any(await asyncio.gather(*jobs))

    async def _post(self, channel: str, url: str, body: dict[str, Any]) -> bool:
        """El registro nunca incluye la URL: contiene el secreto del canal."""
        status: int | None = None
        error = ""
        for attempt in range(3):
            try:
                response = await self._client.post(url, json=body)
                status = response.status_code
                if status < 300:
                    return True
                if status not in (429, 500, 502, 503, 504):
                    break
            except httpx.HTTPError as exc:
                error = type(exc).__name__
            await asyncio.sleep(2**attempt)
        log_event(
            logger,
            "notification_failed",
            level=logging.ERROR,
            channel=channel,
            status=status,
            error=error,
        )
        return False
