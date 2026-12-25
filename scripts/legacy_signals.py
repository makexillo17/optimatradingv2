"""Señales de los módulos archivados en `legacy/modulos`, vela a vela y sin modificar su código.

Cada módulo recibe solo las 250 velas cerradas anteriores. El resultado se guarda para que
`scripts.ablation` lo evalúe con el mismo motor y los mismos costos que los módulos saneados.

Uso: uv run --group legacy python -m scripts.legacy_signals
"""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "btcusdt_1h.parquet"
OUTPUT = ROOT / "audit" / "phase1" / "legacy_signals.parquet"
NAMES = [
    "smc_ict",
    "gap_sniper",
    "broker_behavior",
    "yield_anomaly",
    "volatility_arb",
    "carry_trade",
    "stat_arb",
    "liquidity_provision",
    "market_making",
    "pairs_trading",
]
EVALUATED = 365 * 24
WINDOW = 250


def evaluate(bounds: tuple[int, int]) -> dict[str, list[float]]:
    import pandas as pd

    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, str(ROOT / "legacy"))
    base = importlib.import_module("modulos.base_module").BaseAnalysisModule
    modules = {}
    for name in NAMES:
        members = vars(importlib.import_module(f"modulos.{name}")).values()
        kind = next(
            m for m in members if inspect.isclass(m) and issubclass(m, base) and m is not base
        )
        modules[name] = kind()
    frame = pl.read_parquet(SOURCE)
    data = pd.DataFrame({column: frame[column].to_numpy() for column in frame.columns})
    data["timestamp"] = pd.to_datetime(data["open_ms"], unit="ms", utc=True)
    out: dict[str, list[float]] = {"index": []}
    for name in NAMES:
        for field in ("side", "stop", "target"):
            out[f"{name}.{field}"] = []
    for i in range(*bounds):
        view = data.iloc[i - WINDOW + 1 : i + 1].reset_index(drop=True)
        out["index"].append(i)
        for name, module in modules.items():
            result = module.analyze({"market_data": view})
            advice = result.get("recommendation")
            out[f"{name}.side"].append({"long": 1, "short": -1}.get(advice, 0))
            out[f"{name}.stop"].append(result.get("stop_loss") or np.nan)
            out[f"{name}.target"].append(result.get("take_profit") or np.nan)
    return out


def main() -> None:
    total = pl.scan_parquet(SOURCE).select(pl.len()).collect().item()
    start = total - EVALUATED
    edges = [*range(start, total, 120), total]
    workers = max(1, (os.cpu_count() or 2) * 2 // 3)
    with ProcessPoolExecutor(workers) as pool:
        parts = [pl.DataFrame(p) for p in pool.map(evaluate, pairwise(edges))]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pl.concat(parts).sort("index").write_parquet(OUTPUT)
    print(f"{EVALUATED} velas -> {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
