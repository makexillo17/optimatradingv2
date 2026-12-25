from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.api.app import create_app
from src.core.connector_status import connector_registry
from src.core.settings import Settings


def app_client(**values: object) -> TestClient:
    return TestClient(create_app(Settings(_env_file=None, **values)))  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(connector_registry, "_states", {})


def test_health_is_independent_of_the_database() -> None:
    with app_client() as client:
        for path in ("/health", "/api/v1/health"):
            response = client.get(path)
            assert (response.status_code, response.json()) == (200, {"status": "ok"})


def test_ready_without_database_is_503() -> None:
    with app_client() as client:
        response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["database"] == "not_configured"


def test_ready_with_unreachable_database_is_503_and_hides_the_url() -> None:
    with app_client(database_url="postgresql://u:clave@127.0.0.1:1/x") as client:
        response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["database"] == "error"
    assert "clave" not in response.text


def test_correlation_id_is_propagated_or_replaced() -> None:
    with app_client() as client:
        kept = client.get("/health", headers={"x-correlation-id": "abcdef-123"})
        replaced = client.get("/health", headers={"x-correlation-id": "mal id!"})
    assert kept.headers["x-correlation-id"] == "abcdef-123"
    assert len(replaced.headers["x-correlation-id"]) == 32


def test_cors_allows_only_configured_origin() -> None:
    with app_client(cors_origins="https://ok.test") as client:
        good = client.get("/health", headers={"origin": "https://ok.test"})
        bad = client.get("/health", headers={"origin": "https://otro.test"})
    assert good.headers["access-control-allow-origin"] == "https://ok.test"
    assert "access-control-allow-origin" not in bad.headers


def test_websocket_rejects_foreign_origin_and_missing_database() -> None:
    with app_client(cors_origins="https://ok.test") as client:
        for origin, code in {"https://otro.test": 1008, "https://ok.test": 1013}.items():
            with (
                pytest.raises(WebSocketDisconnect) as error,
                client.websocket_connect("/ws/alerts", headers={"origin": origin}),
            ):
                pass
            assert error.value.code == code


def test_data_endpoints_without_database_are_503() -> None:
    with app_client() as client:
        assert client.get("/api/v1/entities").status_code == 503
