from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from src.api.app import create_app
from src.core.db import Database
from src.core.settings import Settings

pytestmark = pytest.mark.postgres


async def test_schema_is_created_and_reachable(db: Database) -> None:
    await db.ping()
    async with db.sessions() as session:
        assert (await session.execute(text("SELECT count(*) FROM ai_audit_logs"))).scalar() == 0


def test_ready_is_200_with_postgres() -> None:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("requiere TEST_DATABASE_URL")
    settings = Settings(_env_file=None, database_url=url)  # type: ignore[arg-type]
    with TestClient(create_app(settings)) as client:
        response = client.get("/ready")
    assert (response.status_code, response.json()["status"]) == (200, "ready")
