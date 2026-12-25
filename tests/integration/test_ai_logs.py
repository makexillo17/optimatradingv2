from __future__ import annotations

from datetime import timedelta
from uuid import uuid4

import pytest

from src.ai_auditor.service import AuditRecord, database_recorder, spent_today
from src.core.clock import utc_now
from src.core.db import Database

pytestmark = pytest.mark.postgres


async def test_spend_survives_a_restart(db: Database) -> None:
    record = database_recorder(db)
    await record(AuditRecord(uuid4(), "m", 10, 5, 0.25, 12, {"a": 1}))
    await record(AuditRecord(uuid4(), "m", 10, 5, 0.5, 12, {"a": 1}))
    assert await spent_today(db) == pytest.approx(0.75)
    assert await spent_today(db, utc_now() + timedelta(days=1)) == 0
