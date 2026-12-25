# Estudio de ablación cuantitativa

**Conclusión: ningún módulo ni combinación muestra una ventaja estadísticamente significativa después de costos.** Todos quedan como fuentes de contexto. Ninguno emite órdenes.

## Método

- BTCUSDT 1 h de Binance: 17.520 velas de dos años, sin huecos. Se evalúa el último año (8.760 velas); el anterior solo sirve de calentamiento.
- La orden entra en la apertura de la vela siguiente a la señal. Si una vela toca stop y objetivo, cuenta el stop.
- Costos: comisión, slippage según ATR y participación en el volumen, y funding histórico real.
- Riesgo del 1 % del capital por operación. Los módulos archivados se ejecutan sin tocar su código, con 250 velas cerradas por llamada.
- `t` es el estadístico t del retorno medio por operación. Hay decenas de variantes probadas sobre el mismo año, así que un |t| cercano a 2 no basta para afirmar una ventaja.

Reproducir:

```
uv run python -m scripts.fetch_history --days 730
uv run --group legacy python -m scripts.legacy_signals
uv run python -m scripts.ablation
```

`fetch_history` descarga hasta la fecha actual; estas cifras corresponden a los parquet incluidos en `data/`.

## Respuestas a las preguntas del plan

**¿Se sobre-opera cuando Hurst indica paseo aleatorio?** Sí. Entre el 74 % y el 78 % de las señales de los módulos que no usan Hurst caen en RANDOM_WALK (tabla 5). El filtro de régimen reduce mucho las operaciones y la caída máxima de casi todos, pero no crea ventaja: la expectativa de `atr_breakout` pasa de +5,7 a -9,3 bps y la del voto de -2,1 a -14,9 bps. Sirve para reducir exposición, no para generar retorno.

**¿Los stops ajustados perjudican?** Sí. Con 1 ATR, los seis módulos pierden entre un 27 % y un 62 %. Con 2 ATR pierden menos en todos los casos. Con 4 ATR no hay un ganador claro.

**¿Half-Kelly protege en rachas adversas?** Reduce la caída máxima en los seis módulos porque deja de operar cuando el historial es malo (por ejemplo, 321 a 46 operaciones en `kalman`). No es una mejora de la señal: la expectativa por operación sigue siendo negativa en los seis.

**¿Aporta la combinación?** No de forma fiable. El voto da +2,1 % en el año, con +14,2 % en el primer semestre y -9,6 % en el segundo. Quitar `hurst` lo mejora a +13,2 %, pero con 54 operaciones y t = 0,93.

**¿Dónde se va la ventaja?** En los costos. `atr_breakout` gana 45 % sin costos (t = 2,21) y pierde 1,3 % con ellos. `broker_behavior` pasa de +75 % a -4 %.

## Decisión por módulo

| Módulo | Decisión | Motivo |
|---|---|---|
| Hurst | Conservar como filtro de régimen | Como señal direccional pierde 47,5 % (t = -4,07) |
| Kalman | Conservar como medida de sobre-extensión | Sin ventaja como señal |
| FVG, liquidez SMC | Conservar como contexto de precio | Sin ventaja significativa |
| CVD | Conservar como divergencia adversa | Pocas operaciones, sin significancia |
| ATR | Conservar para volatilidad y stops | Única ventaja bruta con t > 2; desaparece con costos |
| Half-Kelly | Conservar como límite de tamaño | Reduce caída; no usar para aumentar riesgo |
| `yield_anomaly`, `stat_arb`, `liquidity_provision`, `pairs_trading` | Archivar | Pérdida significativa con costos (t entre -3,5 y -5,7) |
| `carry_trade`, `volatility_arb`, `broker_behavior`, `smc_ict`, `gap_sniper` | Archivar | Sin ventaja; lo útil está reescrito en `src/optima_quant` |
| `market_making` | Archivar | 0 operaciones en un año |
| Consenso antiguo | Archivar | En Fase 0 no operó; por voto simple pierde 51,5 % |

## Límites

Un solo activo, una sola temporalidad y un año bajista. Los parámetros no se optimizaron. El slippage es un modelo, no ejecuciones reales. Estos resultados no describen Polymarket, que se mide aparte en la Fase 6.

## Tablas

Comprar y mantener en el mismo periodo: -43.87%.

### 1. Módulos saneados, individuales, con costos

| Módulo | Ops | Retorno | Sharpe | Sortino | MaxDD | PF | Acierto | Exp. bps | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kalman | 321 | -35.05% | -2.09 | -2.82 | 43.07% | 0.79 | 43.3% | -18.8 | -1.61 |
| hurst | 342 | -47.52% | -4.33 | -5.64 | 48.48% | 0.57 | 36.5% | -25.6 | -4.07 |
| fvg | 185 | -20.21% | -1.44 | -2.01 | 27.58% | 0.78 | 37.3% | +3.4 | +0.21 |
| smc_sweep | 371 | -43.93% | -3.55 | -4.71 | 47.67% | 0.68 | 40.2% | -16.7 | -2.65 |
| cvd | 119 | -8.54% | -0.65 | -0.90 | 17.72% | 0.88 | 44.5% | -17.1 | -0.97 |
| atr_breakout | 323 | -1.25% | 0.04 | 0.06 | 15.99% | 0.99 | 44.3% | +5.7 | +0.58 |

### 2. Los mismos módulos sin costos (ventaja bruta)

| Módulo | Ops | Retorno | Sharpe | Sortino | MaxDD | PF | Acierto | Exp. bps | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kalman | 321 | -4.32% | -0.13 | -0.19 | 23.70% | 0.98 | 43.9% | -1.1 | -0.10 |
| hurst | 342 | -15.56% | -1.13 | -1.58 | 18.74% | 0.86 | 47.4% | -8.6 | -1.39 |
| fvg | 185 | -1.02% | 0.00 | 0.00 | 16.42% | 0.99 | 37.3% | +19.4 | +1.23 |
| smc_sweep | 371 | -2.11% | -0.06 | -0.09 | 17.73% | 0.98 | 40.4% | -0.4 | -0.06 |
| cvd | 119 | +5.29% | 0.48 | 0.69 | 12.55% | 1.08 | 44.5% | -0.6 | -0.03 |
| atr_breakout | 323 | +45.25% | 1.93 | 2.90 | 9.20% | 1.25 | 44.9% | +21.5 | +2.21 |

### 3. Combinación por voto neto >= 2 y exclusión de un módulo cada vez

| Conjunto | Ops | Retorno | Sharpe | Sortino | MaxDD | PF | Acierto | Exp. bps | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| todos | 132 | +2.09% | 0.23 | 0.32 | 15.30% | 1.03 | 50.0% | -2.1 | -0.14 |
| sin kalman | 118 | +9.46% | 0.81 | 1.19 | 9.30% | 1.14 | 50.0% | +5.9 | +0.36 |
| sin hurst | 54 | +13.23% | 1.47 | 2.18 | 7.32% | 1.48 | 59.3% | +26.1 | +0.93 |
| sin fvg | 157 | -8.99% | -0.60 | -0.83 | 19.66% | 0.90 | 46.5% | -13.8 | -0.96 |
| sin smc_sweep | 76 | +7.31% | 0.76 | 1.09 | 9.06% | 1.17 | 52.6% | +7.8 | +0.39 |
| sin cvd | 101 | -2.81% | -0.21 | -0.30 | 15.82% | 0.95 | 47.5% | -6.5 | -0.39 |
| sin atr_breakout | 144 | -15.64% | -1.24 | -1.68 | 22.76% | 0.82 | 44.4% | -20.4 | -1.41 |

### 4. Con el filtro de régimen (sin operar en RANDOM_WALK)

| Módulo | Ops | Retorno | Sharpe | Sortino | MaxDD | PF | Acierto | Exp. bps | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kalman | 78 | -5.85% | -0.62 | -0.84 | 14.42% | 0.88 | 43.6% | +0.1 | +0.01 |
| hurst | 342 | -47.52% | -4.33 | -5.64 | 48.48% | 0.57 | 36.5% | -25.6 | -4.07 |
| fvg | 49 | -8.71% | -1.25 | -1.67 | 11.31% | 0.68 | 34.7% | -5.2 | -0.16 |
| smc_sweep | 83 | -6.93% | -0.94 | -1.25 | 11.75% | 0.79 | 44.6% | -8.3 | -0.81 |
| cvd | 28 | +3.08% | 0.52 | 0.77 | 3.10% | 1.22 | 53.6% | +4.9 | +0.17 |
| atr_breakout | 85 | -5.92% | -0.52 | -0.74 | 10.98% | 0.88 | 42.4% | -9.3 | -0.55 |
| todos (voto) | 93 | -6.05% | -0.58 | -0.80 | 14.34% | 0.89 | 46.2% | -14.9 | -0.92 |

### 5. Operaciones / expectativa (bps) según el régimen en la señal

| Módulo | TRENDING | RANDOM_WALK | MEAN_REVERTING |
|---|---:|---:|---:|
| kalman | 6 / +74.2 | 245 / -22.2 | 70 / -15.0 |
| hurst | 64 / -22.5 | 0 / +0.0 | 278 / -26.3 |
| fvg | 4 / -156.5 | 136 / +9.7 | 45 / -1.4 |
| smc_sweep | 12 / -35.3 | 289 / -19.0 | 70 / -4.2 |
| cvd | 3 / -48.2 | 93 / -23.2 | 23 / +11.5 |
| atr_breakout | 9 / +21.0 | 244 / +10.0 | 70 / -11.2 |

### 6. Anchura del stop en ATR (todas las señales con stop por ATR)

| Módulo x stop | Ops | Retorno | Sharpe | Sortino | MaxDD | PF | Acierto | Exp. bps | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kalman x 1.0 | 422 | -56.48% | -4.19 | -5.32 | 59.99% | 0.67 | 38.2% | -21.4 | -3.80 |
| kalman x 2.0 | 321 | -35.05% | -2.09 | -2.82 | 43.07% | 0.79 | 43.3% | -18.8 | -1.61 |
| kalman x 4.0 | 233 | -22.55% | -1.93 | -2.63 | 26.80% | 0.75 | 51.1% | -29.8 | -1.69 |
| hurst x 1.0 | 570 | -62.33% | -5.60 | -7.21 | 62.51% | 0.59 | 37.0% | -17.2 | -5.08 |
| hurst x 2.0 | 342 | -47.52% | -4.33 | -5.64 | 48.48% | 0.57 | 36.5% | -25.6 | -4.07 |
| hurst x 4.0 | 253 | -27.39% | -3.18 | -4.34 | 29.47% | 0.55 | 38.3% | -31.1 | -3.10 |
| fvg x 1.0 | 220 | -34.67% | -3.09 | -3.98 | 35.33% | 0.61 | 38.2% | -18.4 | -2.71 |
| fvg x 2.0 | 195 | -33.97% | -2.58 | -3.50 | 34.86% | 0.68 | 33.8% | -21.8 | -1.58 |
| fvg x 4.0 | 160 | -14.45% | -1.15 | -1.64 | 24.89% | 0.80 | 36.9% | -8.9 | -0.39 |
| smc_sweep x 1.0 | 355 | -45.83% | -3.55 | -4.63 | 48.70% | 0.69 | 40.0% | -17.8 | -3.42 |
| smc_sweep x 2.0 | 292 | -25.85% | -1.50 | -2.08 | 33.72% | 0.83 | 44.5% | -15.8 | -1.46 |
| smc_sweep x 4.0 | 230 | +7.84% | 0.62 | 0.91 | 11.23% | 1.08 | 57.8% | -3.3 | -0.17 |
| cvd x 1.0 | 170 | -26.63% | -2.52 | -3.28 | 28.82% | 0.65 | 39.4% | -20.8 | -2.64 |
| cvd x 2.0 | 119 | -8.54% | -0.65 | -0.90 | 17.72% | 0.88 | 44.5% | -17.1 | -0.97 |
| cvd x 4.0 | 87 | -4.02% | -0.39 | -0.54 | 11.06% | 0.91 | 47.1% | -24.8 | -0.72 |
| atr_breakout x 1.0 | 395 | -46.67% | -3.53 | -4.65 | 47.64% | 0.68 | 39.7% | -15.4 | -3.18 |
| atr_breakout x 2.0 | 323 | -1.25% | 0.04 | 0.06 | 15.99% | 0.99 | 44.3% | +5.7 | +0.58 |
| atr_breakout x 4.0 | 249 | -12.57% | -0.88 | -1.22 | 21.57% | 0.87 | 39.4% | -6.2 | -0.38 |

### 7. Riesgo fijo del 1 % frente a Half-Kelly

| Módulo | Ops | Retorno | Sharpe | Sortino | MaxDD | PF | Acierto | Exp. bps | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kalman fijo | 321 | -35.05% | -2.09 | -2.82 | 43.07% | 0.79 | 43.3% | -18.8 | -1.61 |
| kalman half-kelly | 46 | +7.45% | 1.42 | 2.26 | 3.51% | 1.71 | 50.0% | -1.6 | -0.06 |
| hurst fijo | 342 | -47.52% | -4.33 | -5.64 | 48.48% | 0.57 | 36.5% | -25.6 | -4.07 |
| hurst half-kelly | 21 | +0.59% | 0.22 | 0.34 | 3.03% | 1.13 | 42.9% | -1.4 | -0.09 |
| fvg fijo | 185 | -20.21% | -1.44 | -2.01 | 27.58% | 0.78 | 37.3% | +3.4 | +0.21 |
| fvg half-kelly | 20 | -8.33% | -1.85 | -2.23 | 11.60% | 0.42 | 25.0% | -23.4 | -0.41 |
| smc_sweep fijo | 371 | -43.93% | -3.55 | -4.71 | 47.67% | 0.68 | 40.2% | -16.7 | -2.65 |
| smc_sweep half-kelly | 32 | +3.20% | 0.86 | 1.41 | 1.96% | 1.53 | 46.9% | -0.3 | -0.02 |
| cvd fijo | 119 | -8.54% | -0.65 | -0.90 | 17.72% | 0.88 | 44.5% | -17.1 | -0.97 |
| cvd half-kelly | 42 | +5.94% | 1.10 | 1.68 | 4.13% | 1.56 | 45.2% | -2.3 | -0.08 |
| atr_breakout fijo | 323 | -1.25% | 0.04 | 0.06 | 15.99% | 0.99 | 44.3% | +5.7 | +0.58 |
| atr_breakout half-kelly | 20 | -2.59% | -0.49 | -0.65 | 6.37% | 0.78 | 40.0% | -11.1 | -0.39 |

### 8. Estabilidad por semestre

| Módulo | Ops | Retorno | Sharpe | Sortino | MaxDD | PF | Acierto | Exp. bps | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kalman sem. 1 | 171 | -19.53% | -1.99 | -2.67 | 30.16% | 0.81 | 43.3% | -17.8 | -1.19 |
| kalman sem. 2 | 149 | -21.86% | -2.60 | -3.47 | 24.97% | 0.72 | 42.3% | -24.7 | -1.34 |
| hurst sem. 1 | 166 | -25.74% | -4.10 | -5.25 | 27.65% | 0.57 | 39.8% | -23.0 | -2.90 |
| hurst sem. 2 | 173 | -30.42% | -4.83 | -6.32 | 30.86% | 0.55 | 31.8% | -30.5 | -3.16 |
| fvg sem. 1 | 85 | -13.30% | -1.81 | -2.49 | 14.59% | 0.73 | 35.3% | -12.8 | -0.58 |
| fvg sem. 2 | 99 | -9.09% | -1.27 | -1.77 | 17.86% | 0.81 | 38.4% | +14.4 | +0.64 |
| smc_sweep sem. 1 | 188 | -19.65% | -2.51 | -3.45 | 26.51% | 0.75 | 43.1% | -11.8 | -1.36 |
| smc_sweep sem. 2 | 183 | -30.24% | -4.73 | -6.02 | 32.69% | 0.59 | 37.2% | -21.8 | -2.39 |
| cvd sem. 1 | 57 | -0.00% | 0.06 | 0.09 | 9.39% | 1.00 | 47.4% | +3.9 | +0.16 |
| cvd sem. 2 | 62 | -8.57% | -1.35 | -1.83 | 14.18% | 0.77 | 41.9% | -36.4 | -1.44 |
| atr_breakout sem. 1 | 152 | +0.50% | 0.15 | 0.22 | 10.57% | 1.01 | 44.1% | +8.2 | +0.60 |
| atr_breakout sem. 2 | 170 | +0.28% | 0.13 | 0.19 | 12.87% | 1.00 | 44.7% | +5.9 | +0.42 |
| todos (voto) sem. 1 | 62 | +14.18% | 2.15 | 3.14 | 6.16% | 1.46 | 58.1% | +25.6 | +1.17 |
| todos (voto) sem. 2 | 70 | -9.63% | -1.56 | -2.15 | 13.67% | 0.75 | 42.9% | -22.9 | -1.07 |

### 9. Módulos archivados, con costos

| Módulo | Ops | Retorno | Sharpe | Sortino | MaxDD | PF | Acierto | Exp. bps | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smc_ict | 96 | -18.25% | -2.03 | -2.73 | 21.51% | 0.60 | 36.5% | -14.6 | -0.70 |
| gap_sniper | 178 | -20.67% | -1.52 | -2.09 | 27.60% | 0.76 | 37.6% | +2.2 | +0.13 |
| broker_behavior | 504 | -4.21% | -0.08 | -0.12 | 27.61% | 0.98 | 46.4% | -3.5 | -0.47 |
| yield_anomaly | 1325 | -82.86% | -5.97 | -8.12 | 84.00% | 0.67 | 33.7% | -18.0 | -5.37 |
| volatility_arb | 126 | -9.60% | -0.76 | -1.09 | 16.23% | 0.86 | 40.5% | -7.6 | -0.50 |
| carry_trade | 540 | -44.82% | -2.16 | -3.07 | 49.51% | 0.82 | 38.0% | -13.1 | -1.64 |
| stat_arb | 483 | -56.84% | -3.51 | -4.66 | 58.04% | 0.72 | 41.4% | -28.4 | -3.51 |
| liquidity_provision | 508 | -57.11% | -3.91 | -5.32 | 60.15% | 0.67 | 41.9% | -23.1 | -3.61 |
| market_making | 0 | +0.00% | 0.00 | 0.00 | 0.00% | 0.00 | 0.0% | +0.0 | +0.00 |
| pairs_trading | 770 | -80.30% | -5.89 | -7.68 | 81.08% | 0.65 | 44.7% | -32.2 | -5.70 |
| todos (voto) | 482 | -51.54% | -3.21 | -4.39 | 55.43% | 0.72 | 40.7% | -15.1 | -2.00 |

### 10. Módulos archivados, sin costos

| Módulo | Ops | Retorno | Sharpe | Sortino | MaxDD | PF | Acierto | Exp. bps | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smc_ict | 96 | -8.12% | -0.85 | -1.18 | 14.94% | 0.80 | 40.6% | +1.4 | +0.07 |
| gap_sniper | 178 | -2.41% | -0.10 | -0.14 | 16.51% | 0.97 | 37.6% | +18.2 | +1.13 |
| broker_behavior | 504 | +75.45% | 2.68 | 4.00 | 16.55% | 1.29 | 51.6% | +13.1 | +1.78 |
| yield_anomaly | 1325 | -0.85% | 0.11 | 0.16 | 22.03% | 1.00 | 41.6% | -0.5 | -0.16 |
| volatility_arb | 126 | +5.34% | 0.49 | 0.73 | 8.95% | 1.08 | 40.5% | +7.7 | +0.52 |
| carry_trade | 540 | +4.73% | 0.31 | 0.46 | 22.85% | 1.02 | 38.3% | +3.2 | +0.41 |
| stat_arb | 483 | -21.55% | -0.96 | -1.33 | 27.71% | 0.91 | 41.8% | -11.7 | -1.48 |
| liquidity_provision | 508 | -16.68% | -0.78 | -1.12 | 35.67% | 0.92 | 45.3% | -6.3 | -1.00 |
| market_making | 0 | +0.00% | 0.00 | 0.00 | 0.00% | 0.00 | 0.0% | +0.0 | +0.00 |
| pairs_trading | 770 | -45.91% | -2.21 | -3.01 | 50.92% | 0.85 | 46.2% | -14.7 | -2.64 |
