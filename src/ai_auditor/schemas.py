"""Contratos de entrada y salida del auditor."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AIAuditInput(BaseModel):
    venue: str
    market_symbol: str
    direction: str
    notional_usd: float
    optima_regime: str
    kalman_deviation_zscore: float
    recent_headlines: list[str] = Field(default_factory=list)
    resolution_rules: str = ""


class AIAuditContextResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    classification: Literal[
        "INFORMED_ACCUMULATION", "NOISE_DISTRIBUTION", "HEDGE_FLOW", "RETAIL_CHASE"
    ] = Field(description="Clasificación cualitativa de la intencionalidad del flujo")
    catalyst_summary: str = Field(description="Resumen conciso del evento macro o noticioso")
    already_priced_in_risk: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        description="Probabilidad de que el catalizador ya esté reflejado en el precio"
    )
    confidence_score: float = Field(ge=0.0, le=1.0, description="Coherencia contextual, de 0 a 1")
    invalidation_factors: list[str] = Field(description="Condiciones que anulan la tesis")
    reasoning_bullets: list[str] = Field(description="Justificaciones analíticas concisas")


class AIAuditUnavailable(BaseModel):
    status: Literal["degraded"] = "degraded"
    reason: str


AuditResult = AIAuditContextResponse | AIAuditUnavailable
Tier = Literal["fast", "reasoning"]
