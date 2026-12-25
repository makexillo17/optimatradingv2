"""Punto de entrada histórico (`uvicorn main.main:app`). La aplicación vive en src/api."""

from src.api.app import create_app

app = create_app()


@app.get("/engine/status")
async def get_status() -> dict[str, str]:
    """Contrato del frontend desplegado antes de /api/v1."""
    return {"status": "active", "engine": "Optima V2", "mode": "paper"}
