# Despliegue en Hostinger / Easypanel

Un servicio de PostgreSQL y tres servicios de aplicación con la misma imagen (`Dockerfile`).

## 1. Base de datos

Cree un servicio PostgreSQL 16 y copie su URL interna.

## 2. Servicios

| Servicio | Comando | Puerto | Réplicas |
|---|---|---|---|
| `optima-api` | el del `Dockerfile` | 8080 | 1 o más |
| `anemona-worker` | `python -m src.anemona.watch_worker` | ninguno | 1 |
| `anemona-cron` | `python -m src.anemona.batch --every-hours 6` | ninguno | 1 |

Un segundo worker o cron no duplica trabajo: espera o termina gracias a un bloqueo en PostgreSQL.

Variables para los tres: `APP_ENV=production` y `DATABASE_URL`. Además:

- `optima-api`: `CORS_ORIGINS` con el origen exacto del panel en Vercel. También protege el WebSocket.
- `anemona-worker`: canales de alerta y, si quiere la auditoría de IA, `ANTHROPIC_API_KEY` y
  `AI_MAX_DAILY_USD` mayor que 0. Con 0 no se hace ninguna llamada de pago.
- `anemona-cron`: opcionalmente los límites `ANEMONA_*`.

La lista completa está en `.env.example`. Defina los secretos en Easypanel, nunca en el repositorio.

## 3. Migraciones

Ejecute `alembic upgrade head` en la consola de `optima-api` antes del primer arranque del worker y
en cada versión con migraciones nuevas.

## 4. Panel

En Vercel, con directorio raíz `frontend`, defina `VITE_API_BASE` con la URL pública de
`optima-api` y vuelva a desplegar: el valor se fija al compilar.

## 5. Comprobaciones

1. `GET /api/v1/ready` devuelve 200, `database: ok` y `anemona-worker: ok`.
2. El registro del worker muestra `geoblock` con `blocked: false`, `worker_started` y `roster_reloaded`.
3. El panel muestra «EN VIVO».
4. Deje el worker al menos 12 horas y revise que `failures` no crezca en `service_heartbeats`.

`/ready` pasa a `degraded` si el worker lleva 3 minutos sin señal o el cron, 25 horas.

## 6. Validación fuera de muestra

```bash
python -m src.anemona.walk_forward --folds 4 --out /tmp/wf --save
```

Tarda alrededor de una hora por los límites del venue. `--save` la publica en el panel.

## Otros despliegues del repositorio

- `.github/workflows/fly-deploy.yml` despliega la API en Fly con cada push a `main`. Si Easypanel es
  el único destino, desactívelo.
- `render.yaml` describe solo la API, con despliegue automático desactivado.
