"""Registra la revisión humana que reanuda una cohorte pausada por drawdown.

Uso: python -m src.anemona.review polymarket:active "motivo de la reanudación"
"""

from __future__ import annotations

import argparse
import asyncio

from src.core.db import Database
from src.core.models import RiskReview
from src.core.settings import get_settings


async def main(cohort: str, note: str) -> None:
    database = Database(get_settings())
    try:
        async with database.sessions.begin() as session:
            session.add(RiskReview(cohort=cohort, note=note))
    finally:
        await database.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort")
    parser.add_argument("note")
    args = parser.parse_args()
    asyncio.run(main(args.cohort, args.note))
