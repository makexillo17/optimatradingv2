"""Entorno de Alembic. La URL sale de DATABASE_URL, nunca de alembic.ini."""

from __future__ import annotations

import asyncio

from alembic import context
from sqlalchemy import Connection

from src.core.db import Database
from src.core.models import Base
from src.core.settings import get_settings


def run(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=Base.metadata,
        # La tabla `signals` del sistema anterior no se gestiona aquí: no debe borrarse.
        include_object=lambda obj, name, kind, reflected, other: (
            not (kind == "table" and reflected and other is None)
        ),
        compare_server_default=False,
    )
    with context.begin_transaction():
        context.run_migrations()


async def online() -> None:
    database = Database(get_settings())
    async with database.engine.connect() as connection:
        await connection.run_sync(run)
        await connection.commit()
    await database.dispose()


if context.is_offline_mode():
    context.configure(
        url=get_settings().async_database_url,
        target_metadata=Base.metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()
else:
    asyncio.run(online())
