"""Último estado observado de cada conector externo."""

from __future__ import annotations

from typing import Literal

ConnectorState = Literal["unknown", "up", "down"]


class ConnectorRegistry:
    def __init__(self) -> None:
        self._states: dict[str, ConnectorState] = {}

    def register(self, name: str) -> None:
        self._states.setdefault(name, "unknown")

    def report(self, name: str, ok: bool) -> None:
        self._states[name] = "up" if ok else "down"

    def snapshot(self) -> dict[str, ConnectorState]:
        return dict(self._states)


connector_registry = ConnectorRegistry()
