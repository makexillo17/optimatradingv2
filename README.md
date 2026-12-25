# OptimaTrading V2 · Anémona

Radar que vigila cuentas de Polymarket con buen historial y emite alertas con contexto
cuantitativo, riesgo simulado y, si se activa, una auditoría de IA. **No envía órdenes ni usa
claves con fondos**: solo existe el modo simulado.

Antes de confiar en las alertas, lea la [validación fuera de muestra](audit/phase6/WALK_FORWARD_REPORT.md)
y la [ablación de los módulos cuantitativos](ABLATION_REPORT.md).

## Procesos

| Proceso | Comando | Función |
|---|---|---|
| `optima-api` | `uvicorn main.main:app` | REST y WebSocket para el panel |
| `anemona-worker` | `python -m src.anemona.watch_worker` | Vigila cuentas en cuarentena y activas |
| `anemona-cron` | `python -m src.anemona.batch --every-hours 6` | Descubre cuentas, puntúa y cambia estados |

Los tres comparten PostgreSQL. El panel está en `frontend/` (Svelte 5).

## Desarrollo

Requiere Python 3.11 o posterior, [uv](https://docs.astral.sh/uv/), PostgreSQL 16 y Node 22.

```bash
uv sync
cp .env.example .env            # defina DATABASE_URL
uv run alembic upgrade head
uv run python -m src.anemona.batch
uv run uvicorn main.main:app --port 8080
```

```bash
cd frontend
cp .env.example .env
npm ci && npm run dev           # añada http://localhost:5173 a CORS_ORIGINS
```

Con Docker: `POSTGRES_PASSWORD=... docker compose up --build`.

## Ciclo de una cuenta

`candidate` → `probation` (score suficiente) → `active` (cuarentena superada con episodios
posteriores a la promoción) → `decayed`. Las cuentas en cuarentena solo generan registros; las
activas generan avisos. Los umbrales están en `src/anemona/state_machine.py`.

Si una cohorte pierde un 10 % simulado, queda en pausa hasta que una persona la revise:

```bash
uv run python -m src.anemona.review polymarket:active "motivo de la reanudación"
```

## API

| Ruta | Contenido |
|---|---|
| `GET /api/v1/health`, `/ready` | Proceso vivo; base de datos y servicios |
| `GET /api/v1/entities?status=active&venue=polymarket&limit=50` | Cuentas con su último score |
| `GET /api/v1/entities/{id}/episodes`, `/scores` | Posiciones con markouts; evolución del score |
| `GET /api/v1/alerts/feed?severity=notify&limit=50` | Alertas con diagnóstico |
| `GET /api/v1/stats/overview`, `/stats/walk-forward` | Recuentos; última validación |
| `WS /ws/alerts` | Alertas en vivo. Enviar `ping` devuelve `pong` |

La API es pública y de solo lectura: no hay autenticación.

## Calidad

```bash
export TEST_DATABASE_URL=postgresql://...   # sin ella se omiten las pruebas de integración
uv run pytest -v --cov=src
uv run ruff check . && uv run mypy --strict src
```

## Estructura

- `src/core`: configuración, base de datos, HTTP, WebSocket y registro.
- `src/connectors`: contrato de los venues y Polymarket.
- `src/optima_quant`: indicadores, contexto, backtest y riesgo.
- `src/anemona`: episodios, scoring, estados, lote, worker y walk-forward.
- `src/ai_auditor`: auditor de IA con límite de gasto diario.
- `legacy/`: código anterior, fuera del despliegue. El diagnóstico está en `AUDIT_REPORT.md`.
