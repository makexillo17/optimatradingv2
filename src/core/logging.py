"""Logging JSON a stdout con correlation IDs."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from time import perf_counter
from typing import Any
from uuid import uuid4

correlation_id: ContextVar[str | None] = ContextVar("correlation_id", default=None)


def new_correlation_id() -> str:
    value = uuid4().hex
    correlation_id.set(value)
    return value


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        stamp = datetime.fromtimestamp(record.created, tz=UTC)
        payload: dict[str, Any] = {
            "timestamp": stamp.isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "module": record.name,
            "correlation_id": correlation_id.get(),
            "event_type": getattr(record, "event_type", "log"),
            "latency_ms": getattr(record, "latency_ms", None),
            "message": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        if record.exc_info and record.exc_info[0] is not None:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)
    # httpx registra URLs completas en INFO; los webhooks llevan el token en la URL.
    for noisy in ("httpx", "httpcore", "httpx2", "httpcore2", "websockets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def log_event(
    logger: logging.Logger,
    event_type: str,
    message: str = "",
    *,
    level: int = logging.INFO,
    latency_ms: float | None = None,
    **fields: Any,
) -> None:
    logger.log(
        level,
        message or event_type,
        extra={"event_type": event_type, "latency_ms": latency_ms, "fields": fields},
    )


@contextmanager
def timed_event(logger: logging.Logger, event_type: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """Registra la duración del bloque; el diccionario permite añadir campos."""
    start = perf_counter()
    try:
        yield fields
    finally:
        elapsed = round((perf_counter() - start) * 1000, 3)
        log_event(logger, event_type, latency_ms=elapsed, **fields)
