"""Cada prueba usa un esquema propio en la base de TEST_DATABASE_URL."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from uuid import uuid4

import pytest
from sqlalchemy import event, text

from src.core.db import Database
from src.core.models import Base
from src.core.settings import Settings


@pytest.fixture
async def db() -> AsyncIterator[Database]:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("requiere TEST_DATABASE_URL")
    schema = f"test_{uuid4().hex}"
    database = Database(Settings(_env_file=None, database_url=url))  # type: ignore[arg-type]

    @event.listens_for(database.engine.sync_engine, "connect")
    def use_schema(connection: object, _: object) -> None:
        cursor = connection.cursor()  # type: ignore[attr-defined]
        cursor.execute(f"SET search_path TO {schema}")
        cursor.close()
        connection.commit()  # type: ignore[attr-defined]

    async with database.engine.begin() as connection:
        await connection.execute(text(f"CREATE SCHEMA {schema}"))
        await connection.run_sync(Base.metadata.create_all)
    try:
        yield database
    finally:
        async with database.engine.begin() as connection:
            await connection.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        await database.dispose()
