"""Tiempo UTC con milisegundos."""

from __future__ import annotations

from datetime import UTC, datetime

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS


def utc_now() -> datetime:
    return datetime.now(UTC)


def to_ms(value: datetime) -> int:
    if value.tzinfo is None:
        raise ValueError("datetime sin zona horaria: use UTC explícito")
    return round(value.timestamp() * 1000)


def from_ms(value: int) -> datetime:
    return datetime.fromtimestamp(value / 1000, tz=UTC)


def now_ms() -> int:
    return to_ms(utc_now())
