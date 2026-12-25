"""Informe legible del walk-forward. Las conclusiones se derivan de los números."""

from __future__ import annotations

from typing import Any

TARGET_SHARPE = 1.2
NAMES = {
    "A": "A · teórica, sin costos ni latencia",
    "B": "B · copia ciega",
    "C": "C · con filtro de contexto",
    "D": "D · con contexto y gobernador",
}


def _pct(value: float | None, digits: int = 2) -> str:
    return "n/d" if value is None else f"{value * 100:+.{digits}f} %"


def _share(value: float | None) -> str:
    return "n/d" if value is None else f"{value * 100:.0f} %"


def _interval(value: Any) -> str:
    return "n/d" if value is None else f"[{value[0] * 100:+.1f}; {value[1] * 100:+.1f}] %"


def _row(name: str, item: dict[str, Any] | None) -> str:
    if item is None:
        return f"| {name} | 0 | | | | | | |"
    return (
        f"| {name} | {item['trades']} ({item['events']}) | {item['sharpe']:.2f} | "
        f"{item['sortino']:.2f} | {item['max_drawdown'] * 100:.1f} % | "
        f"{item['profit_factor']:.2f} | {_pct(item['expectancy'])} | "
        f"{_interval(item['expectancy_ci95'])} |"
    )


def verdict(report: dict[str, Any]) -> str:
    """Criterio del plan: ventaja neta con Sharpe superior a 1,2 en la estrategia integral."""
    final = report["strategies"].get(f"D@{report['primary_latency_s']}s")
    if final is None:
        return "NO EVALUABLE: la estrategia integral no llegó a operar."
    interval = final["expectancy_ci95"]
    if final["sharpe"] <= TARGET_SHARPE:
        return (
            f"NO CUMPLE: Sharpe neto {final['sharpe']:.2f}, por debajo del objetivo "
            f"{TARGET_SHARPE}."
        )
    if interval is None or interval[0] <= 0:
        return (
            f"NO CONCLUYENTE: Sharpe neto {final['sharpe']:.2f}, pero el intervalo de la "
            "expectativa incluye el cero."
        )
    return (
        f"CUMPLE: Sharpe neto {final['sharpe']:.2f} y expectativa neta positiva con un 95 % de "
        "confianza."
    )


def render_markdown(report: dict[str, Any]) -> str:
    latency = report["primary_latency_s"]
    strategies = report["strategies"]
    outcome = report["context_filter"]
    header = (
        "| Estrategia | Operaciones (eventos) | Sharpe | Sortino | Caída máx. | Profit factor | "
        "Expectativa neta | IC 95 % |\n|---|---|---|---|---|---|---|---|"
    )
    lines = [
        "# Walk-forward de Anémona en Polymarket",
        "",
        f"Datos hasta {report['as_of'][:10]}. Generado el {report['generated_at'][:10]}.",
        "",
        f"**Resultado: {verdict(report)}**",
        "",
        f"## Comparación con {latency} s de latencia",
        "",
        header,
        _row(NAMES["A"], strategies["A"]),
        *(_row(NAMES[k], strategies[f"{k}@{latency}s"]) for k in "BCD"),
        _row("Control · cuentas no elegidas, copia ciega", strategies[f"control_B@{latency}s"]),
        "",
        "## Sensibilidad a la latencia",
        "",
        header,
        *(
            _row(f"{k} a {s} s", strategies[f"{k}@{s}s"])
            for k in "BCD"
            for s in report["parameters"]["latencies_s"]
        ),
        "",
        "## Filtro de contexto",
        "",
        f"- Operaciones bloqueadas: {outcome['blocked']} ({_share(outcome['blocked_share'])}).",
        f"- Evitadas con éxito (habrían perdido): {_share(outcome['avoided_losers_share'])}.",
        f"- Expectativa de las bloqueadas: {_pct(outcome['blocked_expectancy'])}; de las "
        f"permitidas: {_pct(outcome['allowed_expectancy'])}.",
        f"- Motivos: {report['blocking_reasons'] or 'ninguno'}.",
        "",
        "## Ventanas",
        "",
        "| Ventana OOS | Muestreadas | Medibles | Elegidas | Señales | B | C | D |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for fold, chosen, result in zip(
        report["folds"], report["selection"], report["per_fold"], strict=True
    ):
        cells = " | ".join(
            f"{result[k]['trades']} op., {_pct(result[k]['expectancy'])}" for k in "BCD"
        )
        lines.append(
            f"| {fold['split'][:10]} a {fold['oos_end'][:10]} | {chosen['sampled']} | "
            f"{chosen['eligible']} | {chosen['selected']} | {chosen['signals']} | {cells} |"
        )
    main = strategies[f"B@{latency}s"]
    lines += [
        "",
        "## Método y límites",
        "",
        "- Cada ventana elige cuentas con 90 días de historia y mide los 30 siguientes. La "
        "muestra sale al azar de quienes operaron en mercados resueltos en ese periodo, no de "
        "la clasificación actual de ganadores.",
        "- Se copian las cuentas que superan el paso de candidata a cuarentena. La cuarentena "
        "posterior no se simula porque exige más episodios de los que caben en 30 días.",
        "- La entrada y la salida usan la primera ejecución taker real del mismo lado después de "
        "la latencia, más un impacto según volumen y volatilidad. Sin ejecución en una hora se "
        "usa el último precio más medio diferencial"
        + (f" ({main['estimated_price_share'] * 100:.0f} % de los casos)." if main else "."),
        "- El venue no publica libros históricos: el filtro usa un libro estimado con la cinta. "
        "La comisión es la vigente hoy en cada mercado.",
        f"- Señales con cinta completa: {report['signals_with_tape']} de {report['signals']}. "
        "Las demás, de mercados muy activos, se excluyen de todas las estrategias.",
        f"- Nocional fijo de ${report['stake_usd']:.0f} sobre un capital de "
        f"${report['capital_usd']:,.0f}. El Sharpe usa PnL realizado por día, así que no refleja "
        "la oscilación de las posiciones abiertas.",
        "- El intervalo de confianza remuestrea eventos completos.",
        "",
    ]
    return "\n".join(lines)
