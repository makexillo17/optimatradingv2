# Walk-forward de Anémona en Polymarket

Datos hasta 2026-12-25. Generado el 2026-12-25.

**Resultado: NO CONCLUYENTE: Sharpe neto 1.84, pero el intervalo de la expectativa incluye el cero.**

## Comparación con 180 s de latencia

| Estrategia | Operaciones (eventos) | Sharpe | Sortino | Caída máx. | Profit factor | Expectativa neta | IC 95 % |
|---|---|---|---|---|---|---|---|
| A · teórica, sin costos ni latencia | 987 (637) | 1.66 | 13.84 | 10.4 % | 1.60 | +11.57 % | [-1.1; +34.6] % |
| B · copia ciega | 983 (636) | -0.72 | -1.02 | 19.9 % | 0.95 | -1.10 % | [-5.0; +2.7] % |
| C · con filtro de contexto | 424 (297) | 1.42 | 2.45 | 5.4 % | 1.14 | +2.71 % | [-3.2; +8.4] % |
| D · con contexto y gobernador | 413 (297) | 1.84 | 3.32 | 5.1 % | 1.18 | +3.80 % | [-2.0; +9.6] % |
| Control · cuentas no elegidas, copia ciega | 286 (220) | -4.12 | -4.60 | 31.9 % | 0.60 | -16.96 % | [-26.8; -7.2] % |

## Sensibilidad a la latencia

| Estrategia | Operaciones (eventos) | Sharpe | Sortino | Caída máx. | Profit factor | Expectativa neta | IC 95 % |
|---|---|---|---|---|---|---|---|
| B a 60 s | 983 (636) | -1.30 | -1.75 | 19.8 % | 0.91 | -1.80 % | [-5.5; +1.8] % |
| B a 180 s | 983 (636) | -0.72 | -1.02 | 19.9 % | 0.95 | -1.10 % | [-5.0; +2.7] % |
| B a 300 s | 983 (636) | -0.73 | -1.01 | 23.4 % | 0.95 | -1.15 % | [-5.1; +2.8] % |
| C a 60 s | 434 (298) | 1.80 | 3.09 | 8.3 % | 1.18 | +3.60 % | [-2.4; +9.4] % |
| C a 180 s | 424 (297) | 1.42 | 2.45 | 5.4 % | 1.14 | +2.71 % | [-3.2; +8.4] % |
| C a 300 s | 420 (295) | 1.09 | 1.90 | 6.6 % | 1.11 | +2.14 % | [-3.9; +7.6] % |
| D a 60 s | 423 (298) | 2.32 | 4.13 | 5.8 % | 1.24 | +4.41 % | [-1.4; +10.5] % |
| D a 180 s | 413 (297) | 1.84 | 3.32 | 5.1 % | 1.18 | +3.80 % | [-2.0; +9.6] % |
| D a 300 s | 412 (295) | 1.17 | 2.01 | 5.5 % | 1.12 | +2.42 % | [-3.6; +8.1] % |

## Filtro de contexto

- Operaciones bloqueadas: 559 (57 %).
- Evitadas con éxito (habrían perdido): 37 %.
- Expectativa de las bloqueadas: -3.99 %; de las permitidas: +2.71 %.
- Motivos: {'LOW_LIQUIDITY': 283, 'OVEREXTENDED_KALMAN': 185, 'HIGH_SPREAD': 197}.

## Ventanas

| Ventana OOS | Muestreadas | Medibles | Elegidas | Señales | B | C | D |
|---|---|---|---|---|---|---|---|
| 2026-08-13 a 2026-09-12 | 500 | 291 | 10 | 61 | 61 op., -19.54 % | 31 op., -11.35 % | 31 op., -11.35 % |
| 2026-09-12 a 2026-10-12 | 500 | 292 | 4 | 49 | 47 op., +5.99 % | 20 op., +3.85 % | 18 op., +4.30 % |
| 2026-10-12 a 2026-11-11 | 500 | 266 | 6 | 233 | 233 op., +3.70 % | 136 op., +9.96 % | 135 op., +10.05 % |
| 2026-11-11 a 2026-12-11 | 500 | 249 | 15 | 644 | 642 op., -1.61 % | 237 op., +0.29 % | 229 op., +2.12 % |

## Método y límites

- Cada ventana elige cuentas con 90 días de historia y mide los 30 siguientes. La muestra sale al azar de quienes operaron en mercados resueltos en ese periodo, no de la clasificación actual de ganadores.
- Se copian las cuentas que superan el paso de candidata a cuarentena. La cuarentena posterior no se simula porque exige más episodios de los que caben en 30 días.
- La entrada y la salida usan la primera ejecución taker real del mismo lado después de la latencia, más un impacto según volumen y volatilidad. Sin ejecución en una hora se usa el último precio más medio diferencial (36 % de los casos).
- El venue no publica libros históricos: el filtro usa un libro estimado con la cinta. La comisión es la vigente hoy en cada mercado.
- Señales con cinta completa: 987 de 987. Las demás, de mercados muy activos, se excluyen de todas las estrategias.
- Nocional fijo de $100 sobre un capital de $15,800. El Sharpe usa PnL realizado por día, así que no refleja la oscilación de las posiciones abiertas.
- El intervalo de confianza remuestrea eventos completos.
