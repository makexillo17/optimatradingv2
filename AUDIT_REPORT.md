# AUDIT_REPORT — OptimaTradingV2, Fase 0

**Fecha:** 2026-12-25 · **Rama:** `audit/modernize-v2` · **Commit auditado:** `0674245` · **Alcance:** solo inspección; ninguna línea de lógica existente fue modificada.

## 1. Conclusiones

1. **Hay credenciales reales en un repositorio público de GitHub.** `config/config.yaml` contiene claves de Binance (con `testnet: false`) y de otros cinco proveedores. Deben revocarse antes de cualquier otra tarea.
2. **El backtest oficial no puede operar.** Devuelve 0 trades porque el cliente LLM entrega un número y el motor espera `"BUY"` o `"SELL"`. No mide la calidad de la estrategia.
3. **Los stops no funcionan en modo aislado.** El monitor de SL/TP tuvo 0 activaciones en 2.064 ticks. Las ganancias de ese modo no son fiables.
4. **El backend desplegable es un esqueleto.** `main/main.py` tiene un solo endpoint, y el frontend depende de seis rutas, cinco de ellas inexistentes.
5. **`requirements.txt` no es instalable en Python 3.11,** la versión del Dockerfile. Además, omite dependencias que el código importa.
6. **No existen migraciones Alembic, `nixpacks.toml`, CVD ni un order book real.** El plan maestro los da por existentes.

## 2. Entorno y método

| Elemento | Resultado |
|---|---|
| Python | `.venv` con 3.13. Versiones en [environment_freeze.txt](audit/phase0/environment_freeze.txt) |
| Instalación según `requirements.txt` | Falla en 3.11 (`pandas==1.3.5` sin wheel). Se instala en 3.10, pero el código no arranca completo (ver C-05) |
| PostgreSQL | 16.2, instancia local desechable; ya detenida |
| Migraciones | **No existen.** Se probó el único mecanismo real, `init_db()` / `create_all`, que crea la tabla `signals` |
| Docker | No disponible en el equipo: imagen **no construida**. El fallo de instalación se comprobó resolviendo dependencias para Linux |
| LLM | Sustituido por un stub local mediante `ANTHROPIC_BASE_URL`; no se gastó saldo |

Para reproducirlo (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r audit\phase0\environment_freeze.txt
.venv\Scripts\python -m uvicorn main.main:app --port 8080
.venv\Scripts\python -W default backtest_engine.py
```

El último comando usa la clave de Anthropic del `.env`, hace 516 llamadas facturables y sobrescribe los reportes versionados. Para evitar el gasto, defina `ANTHROPIC_BASE_URL` hacia un servidor local.

Con SQLAlchemy 2.1, `DATABASE_URL` debe empezar por `postgresql+psycopg2://` (ver C-07).

## 3. Línea base

Detalle completo en [baseline_metrics.txt](audit/phase0/baseline_metrics.txt).

| Métrica | Consenso (oficial) | `gap_sniper` aislado | `smc_ict` aislado |
|---|---|---|---|
| Retorno neto | 0,00 % | 3,88 % | 0,71 % |
| Sharpe (derivado) | N/D | 2,10 | 0,61 |
| Max drawdown | 0,00 % | 5,32 % | 8,05 % |
| Win rate | 0 % | 100 % | 100 % |
| Profit factor | inf, sin trades | inf, sin pérdidas | inf, sin pérdidas |
| Trades | **0** | **2** | **1** |

**No deben usarse como evidencia de rentabilidad.** Cubren 21,5 días, tienen 0 a 2 trades y los stops estaban inactivos. El motor no calcula Sharpe; se derivó de la curva de equity.

### Arranque y pruebas

| Prueba | Resultado |
|---|---|
| `main.main:app` | Arranca. `/engine/status` 200; `/health` 404 |
| `optimatrading.api.routes:app` | **No arranca.** Pydantic 2: `regex` eliminado. Con los pins en 3.10: falta `jwt` |
| Importación de 47 módulos Python | 30 correctos, 17 fallan (uno, `dashboard.app`, por no instalar Streamlit; también importa una clase eliminada) |
| `tests/unit/test_cache.py` | 12 de 12 fallan (el fixture devuelve `None`) |
| `test_logger.py`, `test_system.py` | Error de importación al recolectar |
| `tests/test_sniper.py` | Es un script que descarga datos; no contiene tests. No ejecutado |
| Frontend `svelte-check` | 0 errores, 0 avisos. Build de producción no ejecutado |
| Backend en Easypanel | Sin respuesta desde este equipo (un intento). Estado real sin confirmar |

### Advertencias registradas

- `MovedIn20Warning`: `declarative_base()` en `modulos/database.py:12`.
- `DeprecationWarning`: `datetime.utcnow()` en `modulos/database.py:19`.
- `ResourceWarning`: transporte sin cerrar al terminar el backtest.
- Error, no advertencia: `Field(regex=)` y `constr(regex=)` impiden importar gran parte de `optimatrading/`.

## 4. Inventario de componentes

Estados: **Funcional** (se ejecuta), **Roto**, **Obsoleto**, **Duplicado**.

### Backend e infraestructura

| Ruta | Función | Estado |
|---|---|---|
| `main/main.py` | API FastAPI mínima. El commit `0674245` eliminó 590 líneas, incluidos `OptimatradingMain`, el WebSocket y los endpoints de control | Funcional, incompleto |
| `main/consensus.py` | Consenso síncrono; el motor lo ejecuta en un executor | Funcional, con código muerto |
| `backtest_engine.py` | Motor de backtest por eventos | Roto en lógica |
| `dispatcher/` | Carga dinámica de módulos | Funcional, sin consumidores |
| `loader/` | Datos de seis proveedores y Kraken | Importa; llamadas externas no probadas |
| `modulos/database.py` | SQLAlchemy síncrono + psycopg2, tabla `signals` | Funcional con driver explícito |
| `optimatrading/api/` | API alternativa: tokens, webhooks y **órdenes reales vía ccxt** | Roto |
| `optimatrading/backtesting/` | Segundo motor de backtest | Roto, Duplicado |
| `optimatrading/{cache,config,logging,ml,ui,validation}` | Infraestructura paralela | Roto |
| `optimatrading/utils/performance.py` | Utilidades de rendimiento | Importa, sin consumidores |
| `data_loader.py`, `utils/data_loader.py` | Descarga de Kraken | Duplicado |
| `utils/logger.py` | Logger de consola | Funcional |
| `utils/data_validator.py`, `metricas de rendimiento/` | Importan `logging.logger_manager`, inexistente | Roto |
| `dashboard.py`, `dashboard_tecnico.py`, `dashboard/app.py` | Tres dashboards Streamlit que dependen de endpoints o clases eliminados | Roto, Duplicado |
| `refactor_*.py`, `integrate_anemona.py` | Scripts de un solo uso que **reescriben código fuente** | Obsoleto |
| `debug_*.py`, `check_backend.py`, `generate_problems.py` | Diagnóstico puntual | Obsoleto |
| `setup.py`, `examples/` | Empaquetado y ejemplo que importa `optimatrading.main`, inexistente | Obsoleto / Roto |
| `Dockerfile` | Python 3.11 con pins incompatibles | Roto |
| `render.yaml` | Python 3.9; arranca la API rota | Roto |
| `docker-compose.yml` | Sin PostgreSQL; su segundo servicio arranca la API rota | Roto |
| `fly.toml`, `fly-deploy.yml` | Despliegue automático a Fly con cada push a `main` | Activo en configuración |
| `Procfile`, `runtime.txt`, `main/.python-version` | Versiones de Python 3.11.6 y 3.10.14 | Inconsistente |
| `*_report.json`, `flake8_report.txt`, `__pycache__` versionado | Artefactos generados | Obsoleto |
| Carpetas de `.txt` y PDF (`contexto/`, `mejoras/`, etc.) | Documentación | Conservar fuera del código |

No hay asyncpg, ORM asíncrono ni gestor de tareas en segundo plano.

### Capa de IA

| Ruta | Función | Estado |
|---|---|---|
| `llm_client.py` | Cliente Anthropic. Prompts incrustados; respuesta extraída con regex | Roto en contrato |
| `explainer/explainer.py` | OpenAI con `ChatCompletion` y `gpt-4` fijo | Obsoleto |
| `sentiment_service.py` | Dice usar Phi-3.5; genera **números aleatorios** | Simulación |
| `anemona_service.py`, `protos/` | gRPC con flujos ETF, SEC y on-chain **aleatorios**; QuestDB | Simulación |

El `anemona_service.py` actual **no tiene relación** con el radar forense Anémona del plan maestro. Conviene archivarlo antes de la Fase 4 para evitar la confusión de nombres.

### Contrato del frontend (Svelte 5 / Vercel)

| Ruta consumida | Backend actual |
|---|---|
| `GET /engine/status` | 200, pero sin el campo `mode`: la interfaz muestra `IDLE`, y `ERROR` cuando se agotan los reintentos del WebSocket |
| `POST /engine/mode/consensus` | 404 |
| `POST /engine/mode/isolation` | 404 |
| `POST /engine/config` | 404 |
| `GET /test-sniper` | 404 |
| `WS /ws/telemetry` | No existe |

La URL del backend está fija en `frontend/src/lib/state/app.svelte.ts:13`. `/api/signals` y `/api/backtest`, citadas en el plan, no se usan.

### Localización de rutinas cuantitativas

| Rutina | Ubicación |
|---|---|
| FVG | `modulos/gap_sniper.py`; duplicada en `smc_ict.py::_detect_fvgs` |
| SMC / Order Blocks | `modulos/smc_ict.py` |
| Hurst y Kalman | `modulos/market_regime.py` |
| Volatilidad | `volatility_guard.py`, `volatility_arb.py`, `dynamic_hedging.py` |
| Half-Kelly y trailing ATR | `modulos/risk_engine.py`; **ningún componente lo usa** |
| CVD | **No existe** |
| OBI | `modulos/microstructure.py`; se simula con una vela OHLCV |

## 5. Matriz de incidentes

Origen: **[E]** comprobado ejecutando; **[L]** determinado leyendo el código.

### Crítico

| ID | Incidente | Evidencia | Acción |
|---|---|---|---|
| C-01 | Claves reales en repositorio público: Binance, Finnhub, Polygon, TwelveData, AlphaVantage y NinjaAPIs | [E] `config/config.yaml:3-22`. Cuatro de ellas también en `optimatrading/config/config.yaml.example` desde 2025-05-29. Validez no probada | **Revocar ya.** Después, limpiar archivos e historial |
| C-02 | El LLM devuelve `float` y el motor compara con `"BUY"`/`"SELL"`: ninguna entrada es posible en modo consenso | [E] `llm_client.py:238`, `backtest_engine.py:356`. 0 trades con ambos stubs | Fase 1: decidir el tratamiento en la línea base; Fase 2: contrato tipado |
| C-03 | El monitor de SL/TP no se ejecuta: el bucle no cede el control a asyncio. En consenso solo puede actuar durante la llamada al LLM, no en cada tick | [E] aislado, 0 activaciones en 2.064 ticks; [L] consenso. `backtest_engine.py:574` | Fase 1: evaluar salidas de forma síncrona en cada tick |
| C-04 | El Dockerfile no puede instalar sus dependencias | [E] `pandas==1.3.5` sin wheel para 3.11; el mismo comando de instalación falla | Fase 1: versiones actuales y lockfile |
| C-05 | Dependencias ausentes y pins contradictorios: faltan `grpcio`, `protobuf`, `PyJWT`, `boto3`, `google-cloud-storage`, `azure-storage-blob`, `cachetools` y `openai`. `risk_engine` exige Pydantic 2 y la API exige Pydantic 1 | [E] Con los pins no importan `backtest_engine`, `risk_engine` ni la API | Fase 1 |
| C-06 | `optimatrading.api.routes` no arranca, y es el servicio que despliega `render.yaml` | [E] | Fase 1: archivar o sanear |
| C-07 | La persistencia falla en silencio. SQLAlchemy sin versión fija instala 2.1, que busca `psycopg` y no `psycopg2`. También se pierden señales con tipos NumPy | [E] `modulos/database.py:48`; dos de tres inserciones de prueba perdidas | Fase 1: fijar driver, convertir tipos y propagar errores |

### Alto

| ID | Incidente | Evidencia | Acción |
|---|---|---|---|
| A-01 | Riesgo latente de dinero real: la API crea órdenes con ccxt y `modo_simulacion` es `False` por defecto. Hoy no arranca, y la conexión usa `await` sobre un cliente síncrono | [L] `optimatrading/api/trading.py:142`, `models.py:59` | **No reparar: eliminar en Fase 1.** Contradice el modo paper |
| A-02 | Autenticación ficticia: `/token` entrega rol `trader` sin comprobar la contraseña, la clave JWT está fija y CORS acepta `*` | [L] `optimatrading/api/routes.py:39,47,96` | Fase 1 |
| A-03 | Frontend y backend desconectados | [E] Sección 4 | Restaurar contrato en Fase 6; decidir antes si la web queda en mantenimiento |
| A-04 | Datos aleatorios presentados como señales. Si el servicio gRPC está activo, el backtest deja de ser determinista | [L] `anemona_service.py:50-104`, `sentiment_service.py:30` | Archivar en Fase 1 |
| A-05 | Ejecución al cierre de la misma vela que genera la señal | [L] `backtest_engine.py:402` | Fase 1: apertura siguiente |
| A-06 | Hurst clasifica mal: en 400 caminos aleatorios da media 0,571 y marca 23,8 % como `TRENDING` | [E] `market_regime.py:301`. Ventana de 100 con sesgo de muestra pequeña | Fase 1: corrección de sesgo y calibración |
| A-07 | El detector de *liquidity sweep* es imposible de activar: compara la vela con un mínimo que la incluye | [E] `gap_sniper.py:124-130`; 0 en 516 velas y 0 en un caso sintético | Fase 1: excluir la vela actual |
| A-08 | El prompt es siempre el mismo: OBI vale 0 y `rvol` y `structure` nunca se envían. Además, el sistema pide una palabra y el usuario pide un decimal | [E] 516 llamadas, 1 prompt distinto. `llm_client.py:214` | Fase 2 |
| A-09 | OBI simulado con una sola vela; el campo de `smc_ict` está fijo en 0 y el motor lo lee de una clave inexistente. El veto matemático nunca se invoca | [E/L] `smc_ict.py:86`, `microstructure.py:3` | Sustituir por libro real en Fase 3 |
| A-10 | Las señales prioritarias `STRONG_BUY_GAP` y `STRONG_SELL_GAP` se convierten en señal 0 | [L] `backtest_engine.py:343` | Fase 1 |
| A-11 | Fragmentos de la clave de Anthropic impresos en consola; una ruta alternativa imprime líneas completas del `.env` | [E/L] `backtest_engine.py:53`, `llm_client.py:121,161` | Fase 1 |
| A-12 | Vulnerabilidades: 21 paquetes Python afectados con los pins; 8 en npm (1 crítica, 5 altas) | [E] `pip-audit`, `npm audit` | Fase 1 |
| A-13 | El protocolo de pánico imprime cancelaciones `[OK]` en MEXC y Bitso que nunca se realizan | [L] `modulos/execution_manager.py` | Archivar |

### Medio

| ID | Incidente | Evidencia | Acción |
|---|---|---|---|
| M-01 | Kalman conserva estado global entre ejecuciones: el mismo punto da 91.726 o 93.750 según el historial | [E] `market_regime.py:340` | Fase 1: una instancia por serie |
| M-02 | Umbral de volumen reducido en `NOISE` y nunca restaurado | [L] `backtest_engine.py:300,334` | Fase 1 |
| M-03 | Pesos, correlaciones y multiplicadores del consenso nunca se aplican; el peso 3.0 de SMC no tiene efecto | [L] `main/consensus.py:9,264` | Archivar en Fase 3 |
| M-04 | Orden intravela fijo, máximo antes que mínimo: favorece a los largos | [L] `backtest_engine.py:225` | Fase 1: criterio conservador |
| M-05 | Fricciones incompletas: comisión única, slippage del 5 % del ATR y sin funding | [L] `backtest_engine.py:406` | Fase 1 |
| M-06 | Muestra insuficiente: 721 velas, 516 evaluadas; 75 % bloqueadas por `NOISE` | [E] | Fase 1: ampliar histórico |
| M-07 | Excepciones silenciadas con `except: pass` | [L] `backtest_engine.py:302-336` | Fase 1 |
| M-08 | Red sin timeouts explícitos, reintentos ni manejo de 429 en proveedores | [L] `loader/providers.py` | Fase 1 |
| M-09 | Rutas absolutas de Windows: configuración y `.env` no se encuentran en contenedores | [L] `backtest_engine.py:45`, `llm_client.py:39` | Fase 1 |
| M-10 | Fechas sin zona horaria y columna sin `TIMESTAMPTZ` | [E] tabla `signals` | Fase 1 |
| M-11 | Sin Alembic, `/health` ni `/ready` | [E] | Fase 1 |
| M-12 | Cuatro versiones de Python declaradas (3.9, 3.10, 3.11.6, 3.11) y cuatro destinos (Render, Fly, Easypanel, Vercel) | [L] | Fase 1: una versión y un destino |
| M-13 | Sin tests efectivos | [E] Sección 3 | Fase 1 |

### Bajo

| ID | Incidente | Acción (Fase 1) |
|---|---|---|
| B-01 | Nombres engañosos: `pairs_trading` es un estocástico, `carry_trade` es ADX + SuperTrend, `yield_anomaly` es MACD | Renombrar o archivar |
| B-02 | La columna `Hurst_Score` guarda la señal de consenso (`backtest_engine.py:501`) | Corregir |
| B-03 | `requirements.txt` en UTF-16; cinco `.pyc` versionados | Normalizar |
| B-04 | Artefactos de análisis y scripts temporales en la raíz | Limpiar |
| B-05 | Umbrales comentados que no coinciden con el código: comentario 0,45–0,55; real 0,45–0,65 | Documentar |
| B-06 | README y `.env.example` incompletos; falta `DATABASE_URL` | Actualizar |

### Revisión de fuga temporal

No se encontró `.shift(-1)`, suavizado RTS ni normalización global en los módulos usados por `backtest_engine.py`. Kalman solo filtra, cada módulo recibe datos hasta la vela actual, y los pivotes SMC esperan dos velas de confirmación. El problema temporal identificado es la **ejecución al cierre de la vela señal** (A-05). Es una revisión por lectura; la Fase 1 debe confirmarla con tests.

## 6. Decisión por módulo cuantitativo

Son recomendaciones basadas en código y en pruebas puntuales. La ablación de la Fase 1 debe confirmarlas antes de eliminar nada.

| Módulo | Contenido real | Decisión | Motivo |
|---|---|---|---|
| `backtest_engine.py` | Simulador por eventos | **CONSERVAR Y SANEAR** | Estructura útil; corregir C-02, C-03, A-05 |
| `risk_engine.py` | Half-Kelly, stops y trailing ATR | **CONSERVAR Y SANEAR** | Base para `RiskGovernor`; nunca integrado ni probado |
| `dynamic_hedging.py` | ATR, volatilidad relativa, Chandelier | **CONSERVAR Y SANEAR** | Fuente del percentil ATR |
| `base_module.py` | Interfaz común | **CONSERVAR Y SANEAR** | Sustituir diccionarios por tipos |
| `database.py` | Persistencia de señales | **CONSERVAR Y SANEAR** | Migrar a asyncpg y Alembic |
| `market_regime.py` | Hurst R/S y Kalman | **REFACTORIZAR A CONTEXTO** | Núcleo de `MarketRegime`; corregir A-06 y M-01 |
| `gap_sniper.py` | FVG, RVOL, sweeps | **REFACTORIZAR A CONTEXTO** | Aporta distancia a FVG; corregir A-07 |
| `smc_ict.py` | Pivotes y order blocks | **REFACTORIZAR A CONTEXTO** | Zonas de liquidez; unificar FVG; los *breakers* nunca se generan |
| `broker_behavior.py` | RVOL y Wyckoff | **REFACTORIZAR A CONTEXTO** | Solo volumen anómalo |
| `volatility_guard.py` | Volatilidad realizada y RSI | **REFACTORIZAR A CONTEXTO** | Filtro de crisis; no es VIX ni RSI diario |
| `stat_arb.py` | Z-score sobre SMA20 | **ARCHIVAR/ELIMINAR** | Redundante con el Z-score de Kalman |
| `liquidity_provision.py` | Canal de regresión | **ARCHIVAR/ELIMINAR** | No mide liquidez; redundante |
| `volatility_arb.py` | TTM Squeeze | **ARCHIVAR/ELIMINAR** | Señal direccional sin lugar en el nuevo contrato |
| `carry_trade.py` | ADX + SuperTrend | **ARCHIVAR/ELIMINAR** | No es carry; solapa con el régimen |
| `yield_anomaly.py` | MACD y divergencia de 5 velas | **ARCHIVAR/ELIMINAR** | Señal técnica genérica; fuerza cierres |
| `pairs_trading.py` | Estocástico de un activo | **ARCHIVAR/ELIMINAR** | No es pairs trading; el motor no lo usa |
| `market_making.py` | ADX + RSI | **ARCHIVAR/ELIMINAR** | Siempre devuelve `neutral` |
| `microstructure.py` | OBI simulado | **ARCHIVAR/ELIMINAR** | Reemplazar por el libro CLOB real |
| `execution_manager.py` | Veto y pánico simulados | **ARCHIVAR/ELIMINAR** | Mensajes falsos de ejecución |
| `feedback_loop.py` | "Estado de ánimo" del bot | **ARCHIVAR/ELIMINAR** | Relaja umbrales por inactividad; su umbral no se aplica |
| `main/consensus.py` | Votación de señales | **ARCHIVAR/ELIMINAR** | Lo reemplazan `ContextEvaluation` y `RiskGovernor` |

El **CVD** debe construirse desde cero y requiere trades con lado agresor; las velas OHLCV actuales no bastan.

## 7. Discrepancias con el plan maestro

| El plan supone | Realidad |
|---|---|
| Migraciones Alembic | No existen |
| `nixpacks.toml` y scripts de Easypanel | No existen; hay Dockerfile, Render y Fly |
| CVD implementado | No existe |
| Half-Kelly y trailing ATR activos | Código sin integrar |
| Fuga por normalización global | No hallada en el motor principal |
| Uso de `claude-2` | No; usa `claude-haiku-4-5` desde YAML. El modelo por defecto en código es `claude-3-5-sonnet-20240620` |

**Umbral de Wilson.** El plan fija `wilson_lb >= 0.55` en 1.2 y 4.4, pero `>= 0.52` en 5.1. También exige solo 5 episodios: con 5 aciertos de 5, el límite inferior es aproximadamente 0,57; con 4 de 5, 0,38. Con ese mínimo solo pasaría un historial perfecto. Conviene resolverlo antes de la Fase 4.

## 8. Criterio de aceptación de la Fase 0

- [x] Rama `audit/modernize-v2` creada.
- [x] Entorno local probado y documentado.
- [x] Métricas originales registradas en texto plano.
- [x] `AUDIT_REPORT.md` con matriz de cuatro niveles y decisión por módulo.
- [x] Cero líneas de lógica modificadas.
- [ ] Autorización explícita del operador para iniciar la Fase 1.

---

## Seguimiento: Fase 1 (25-dic-2026)

| Discrepancia | Resolución |
|---|---|
| Backtest con look-ahead y sin costos completos | Motor nuevo en `src/optima_quant/backtest_engine.py`: entrada en la vela siguiente, stop prioritario, comisión, slippage y funding |
| Hurst R/S sesgado (0,571 en paseo aleatorio) | Función de estructura: 0,494 con H real 0,5 |
| Dos APIs incompatibles y una rota | Una sola aplicación, `src/api/app.py`. `main/main.py` la expone con el mismo nombre desplegado |
| Enrutamiento de órdenes reales vía ccxt | Archivado en `legacy/`, fuera de la imagen. `TRADING_MODE` solo admite `paper` |
| Claves en archivos versionados | Valores vaciados. **El historial de Git todavía las contiene: hay que revocarlas** |
| Dependencias sin bloqueo reproducible y con avisos de seguridad | `pyproject.toml` + `uv.lock` |
| Sin migraciones | Alembic en `migrations/`; no toca la tabla `signals` anterior |
| Tests rotos | Archivados en `legacy/tests`; suite nueva en `tests/` |

El código anterior está en `legacy/` sin cambios de lógica, movido con `git mv`. El motivo de cada módulo está en `ABLATION_REPORT.md`.

## Seguimiento: Fases 2 a 6 (25-dic-2026)

| Fase | Entregado | Desviaciones respecto al plan |
|---|---|---|
| 2 | `src/ai_auditor`: salida estructurada, límite de gasto diario, modo degradado | Desactivado por defecto (`AI_MAX_DAILY_USD=0`). Sin llamadas reales de prueba |
| 3 | `context_service.py`, `risk_governor.py` | `nearest_fvg_distance_bps` admite `None` cuando no hay FVG |
| 4 | `src/connectors`, episodios, scoring, estados y lote | Se aplica Wilson 0,52 (matriz 5.1), no 0,55. Agrupación opcional de cuentas (4B) sin implementar |
| 5 | `watch_worker.py`, canales de alerta | El WebSocket público no identifica cuentas: se sondea la API cada 15 s |
| 6 | Walk-forward, API, WebSocket, panel y despliegue | Resultados en `audit/phase6/WALK_FORWARD_REPORT.md` |

Decisiones sobre el frontend: los controles de encendido, calibración y backtest llamaban a rutas
que no existían en el backend. Están en `legacy/frontend/`; se conserva el sistema visual.

Límites conocidos del venue:

- El histórico de precios pierde detalle: pasados unos 30 días solo quedan puntos cada 3 horas.
- No hay libros históricos ni filtro por fecha en las operaciones de un mercado.
