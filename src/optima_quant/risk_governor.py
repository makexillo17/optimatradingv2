"""Gobierno central del riesgo simulado: drawdown por cohorte y consolidación de alertas."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

HALVE_AT = 0.05
PAUSE_AT = 0.10

CohortState = Literal["normal", "reduced", "paused"]


@dataclass
class _Cohort:
    equity: float
    peak: float
    paused: bool = False

    @property
    def drawdown(self) -> float:
        return 1 - self.equity / self.peak


@dataclass(frozen=True, slots=True)
class PaperSignal:
    """Señal de una cuenta. `actor` identifica el grupo independiente, no solo la dirección."""

    actor: str
    cohort: str
    correlation_key: str  # evento o grupo negative risk
    outcome: str  # tesis dentro del evento
    side: Literal["long", "short"]
    notional_usd: float
    timestamp_ms: int


@dataclass(frozen=True, slots=True)
class ConsolidatedAlert:
    correlation_key: str
    outcome: str
    side: Literal["long", "short"]
    actors: tuple[str, ...]
    notional_usd: float
    conviction: Literal["single", "high"]
    signals: tuple[PaperSignal, ...]


class RiskGovernor:
    def __init__(self, capital_per_cohort: float = 10_000.0, max_event_share: float = 0.10) -> None:
        if capital_per_cohort <= 0:
            raise ValueError("el capital por cohorte debe ser positivo")
        self._capital = capital_per_cohort
        self._max_event_share = max_event_share
        self._cohorts: dict[str, _Cohort] = {}

    def _cohort(self, name: str) -> _Cohort:
        return self._cohorts.setdefault(name, _Cohort(self._capital, self._capital))

    def record_pnl(self, cohort: str, pnl_usd: float) -> CohortState:
        """Registra PnL simulado realizado, en orden cronológico."""
        item = self._cohort(cohort)
        item.equity += pnl_usd
        item.peak = max(item.peak, item.equity)
        # La pausa no se levanta sola aunque el PnL se recupere: exige revisión humana.
        if item.drawdown >= PAUSE_AT - 1e-12:
            item.paused = True
        return self.state(cohort)

    def drawdown(self, cohort: str) -> float:
        return self._cohort(cohort).drawdown

    def state(self, cohort: str) -> CohortState:
        item = self._cohort(cohort)
        if item.paused:
            return "paused"
        return "reduced" if item.drawdown >= HALVE_AT - 1e-12 else "normal"

    def weight(self, cohort: str) -> float:
        return {"normal": 1.0, "reduced": 0.5, "paused": 0.0}[self.state(cohort)]

    def resume_after_review(self, cohort: str) -> None:
        """Acción humana. Reinicia el máximo para medir el drawdown desde este punto."""
        item = self._cohort(cohort)
        item.paused = False
        item.peak = item.equity

    def paper_notional(self, cohort: str, requested_usd: float) -> float:
        item = self._cohort(cohort)
        cap = max(item.equity, 0.0) * self._max_event_share
        return min(max(requested_usd, 0.0), cap) * self.weight(cohort)

    def consolidate(
        self, signals: Iterable[PaperSignal], window_ms: int = 3_600_000
    ) -> list[ConsolidatedAlert]:
        """Agrupa señales de la misma tesis. El nocional es el mayor autorizado, nunca la suma."""
        groups: list[list[PaperSignal]] = []
        latest: dict[tuple[str, str, str], list[PaperSignal]] = {}
        for signal in sorted(signals, key=lambda s: s.timestamp_ms):
            if self.state(signal.cohort) == "paused":
                continue
            key = (signal.correlation_key, signal.outcome, signal.side)
            group = latest.get(key)
            if group is None or signal.timestamp_ms - group[0].timestamp_ms > window_ms:
                group = []
                latest[key] = group
                groups.append(group)
            group.append(signal)
        alerts = []
        for group in groups:
            actors = tuple(sorted({s.actor for s in group}))
            first = group[0]
            alerts.append(
                ConsolidatedAlert(
                    correlation_key=first.correlation_key,
                    outcome=first.outcome,
                    side=first.side,
                    actors=actors,
                    notional_usd=max(self.paper_notional(s.cohort, s.notional_usd) for s in group),
                    conviction="high" if len(actors) > 1 else "single",
                    signals=tuple(group),
                )
            )
        return alerts
