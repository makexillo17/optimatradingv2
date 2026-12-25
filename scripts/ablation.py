"""Estudio de ablación. Escribe las tablas en audit/phase1/ablation_tables.md.

Uso: python -m scripts.ablation
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from src.core.clock import HOUR_MS
from src.optima_quant import indicators as ind
from src.optima_quant.backtest_engine import (
    NO_FRICTIONS,
    BacktestResult,
    EngineConfig,
    FundingSchedule,
    Signals,
    run_backtest,
)
from src.optima_quant.market_data import Bars, Floats, load_bars
from src.optima_quant.strategies import MODULES, combine, filter_by_regime

EVALUATED = 365 * 24
OUTPUT = Path("audit/phase1/ablation_tables.md")
LEGACY = Path("audit/phase1/legacy_signals.parquet")
HEADER = "| {} | Ops | Retorno | Sharpe | Sortino | MaxDD | PF | Acierto | Exp. bps | t |"


def t_stat(result: BacktestResult) -> float:
    values = np.array([trade.return_on_notional for trade in result.trades])
    if len(values) < 2 or values.std(ddof=1) == 0:
        return 0.0
    return float(values.mean() / values.std(ddof=1) * np.sqrt(len(values)))


def row(name: str, result: BacktestResult) -> str:
    p = result.performance()
    return (
        f"| {name} | {p.trades} | {p.total_return:+.2%} | {p.sharpe:.2f} | {p.sortino:.2f} "
        f"| {p.max_drawdown:.2%} | {p.profit_factor:.2f} | {p.win_rate:.1%} "
        f"| {p.expectancy * 1e4:+.1f} | {t_stat(result):+.2f} |"
    )


class Study:
    def __init__(self, bars: Bars, funding: FundingSchedule) -> None:
        self.bars = bars
        self.start = len(bars) - EVALUATED
        self.window = bars.slice(self.start, len(bars))
        self.funding = funding
        self.lines: list[str] = []

    def cut(self, signals: Signals) -> Signals:
        """Las señales se calculan con toda la historia previa y se evalúa el último año."""
        s = slice(self.start, None)
        return Signals(
            signals.side[s],
            None if signals.stop is None else signals.stop[s],
            None if signals.target is None else signals.target[s],
        )

    def run(self, signals: Signals, config: EngineConfig | None = None) -> BacktestResult:
        return run_backtest(self.window, signals, config, self.funding)

    def table(self, title: str, label: str, rows: list[str]) -> None:
        columns = HEADER.format(label)
        rule = "|---|" + "---:|" * (columns.count("|") - 2)
        self.lines += [f"### {title}", "", columns, rule, *rows, ""]


def legacy_signals() -> dict[str, Signals]:
    frame = pl.read_parquet(LEGACY)
    names = [column.removesuffix(".side") for column in frame.columns if column.endswith(".side")]
    return {
        name: Signals(
            frame[f"{name}.side"].to_numpy().astype(np.int8),
            frame[f"{name}.stop"].cast(pl.Float64).to_numpy(),
            frame[f"{name}.target"].cast(pl.Float64).to_numpy(),
        )
        for name in names
    }


def by_regime(result: BacktestResult, hurst: Floats, bars: Bars) -> list[str]:
    index = {int(ms): i for i, ms in enumerate(bars.close_ms.tolist())}
    rows = []
    for regime in ("TRENDING", "RANDOM_WALK", "MEAN_REVERTING"):
        pnl = [
            t.return_on_notional * 1e4
            for t in result.trades
            if ind.classify_regime(float(hurst[index[t.signal_ms]])) == regime
        ]
        mean = np.mean(pnl) if pnl else 0.0
        rows.append(f"{len(pnl)} / {mean:+.1f}")
    return rows


def main() -> None:
    raw = pl.read_parquet("data/btcusdt_funding.parquet")
    funding = FundingSchedule(raw["time_ms"].to_numpy(), raw["rate"].to_numpy())
    study = Study(load_bars(Path("data/btcusdt_1h.parquet"), HOUR_MS), funding)
    parts = {name: study.cut(module(study.bars)) for name, module in MODULES.items()}
    hurst = ind.rolling_hurst(study.bars.close)[study.start :]
    base = EngineConfig()
    free = replace(base, frictions=NO_FRICTIONS)
    names = list(parts)
    vote = combine(list(parts.values()))
    window = study.window
    hold = window.close[-1] / window.open[0] - 1
    study.lines.append(f"Comprar y mantener en el mismo periodo: {hold:+.2%}.\n")

    study.table(
        "1. Módulos saneados, individuales, con costos",
        "Módulo",
        [row(n, study.run(s)) for n, s in parts.items()],
    )
    empty = FundingSchedule(np.array([], dtype=np.int64), np.array([]))
    study.table(
        "2. Los mismos módulos sin costos (ventaja bruta)",
        "Módulo",
        [row(n, run_backtest(window, s, free, empty)) for n, s in parts.items()],
    )
    study.table(
        "3. Combinación por voto neto >= 2 y exclusión de un módulo cada vez",
        "Conjunto",
        [row("todos", study.run(vote))]
        + [
            row(f"sin {name}", study.run(combine([parts[n] for n in names if n != name])))
            for name in names
        ],
    )
    study.table(
        "4. Con el filtro de régimen (sin operar en RANDOM_WALK)",
        "Módulo",
        [row(n, study.run(filter_by_regime(s, hurst))) for n, s in parts.items()]
        + [row("todos (voto)", study.run(filter_by_regime(vote, hurst)))],
    )
    study.lines += [
        "### 5. Operaciones / expectativa (bps) según el régimen en la señal",
        "",
        "| Módulo | TRENDING | RANDOM_WALK | MEAN_REVERTING |",
        "|---|---:|---:|---:|",
        *(
            f"| {n} | " + " | ".join(by_regime(study.run(s), hurst, window)) + " |"
            for n, s in parts.items()
        ),
        "",
    ]
    plain = {n: Signals(s.side) for n, s in parts.items()}  # aísla el efecto del stop ATR
    study.table(
        "6. Anchura del stop en ATR (todas las señales con stop por ATR)",
        "Módulo x stop",
        [
            row(f"{n} x {k}", study.run(plain[n], replace(base, stop_atr=k)))
            for n in names
            for k in (1.0, 2.0, 4.0)
        ],
    )
    study.table(
        "7. Riesgo fijo del 1 % frente a Half-Kelly",
        "Módulo",
        [
            row(f"{n} {label}", study.run(s, replace(base, half_kelly=kelly)))
            for n, s in parts.items()
            for label, kelly in (("fijo", False), ("half-kelly", True))
        ],
    )
    half = EVALUATED // 2
    split = []
    for name, signals in {**parts, "todos (voto)": vote}.items():
        for label, s in (("sem. 1", slice(0, half)), ("sem. 2", slice(half, None))):
            piece = window.slice(s.start or 0, s.stop or EVALUATED)
            stop = None if signals.stop is None else signals.stop[s]
            result = run_backtest(piece, Signals(signals.side[s], stop), base, funding)
            split.append(row(f"{name} {label}", result))
    study.table("8. Estabilidad por semestre", "Módulo", split)
    if LEGACY.exists():
        old = legacy_signals()
        study.table(
            "9. Módulos archivados, con costos",
            "Módulo",
            [row(n, study.run(s)) for n, s in old.items()]
            + [row("todos (voto)", study.run(combine(list(old.values()))))],
        )
        study.table(
            "10. Módulos archivados, sin costos",
            "Módulo",
            [row(n, run_backtest(window, s, free, empty)) for n, s in old.items()],
        )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(study.lines), encoding="utf-8")
    print("\n".join(study.lines))


if __name__ == "__main__":
    main()
