"""How the simulated market changes when one ingredient changes at a time.

    python -m apex.evaluation.market_study

Each configuration runs twice on the same seeds: once with APEX idle, to describe the
market itself, and once with the rule-based baseline, to show the effect on a market maker.
The seeds come from the calibration range and play no part in the strategy comparison.
"""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from apex.backend.storage import clean
from apex.config import REPO_ROOT, ApexConfig, ScenarioConfig, load_config
from apex.controllers.factory import make_controller
from apex.evaluation.metrics import compute_metrics
from apex.evaluation.runner import run_session
from apex.evaluation.stats import summarise
from apex.simulator.session import TradingSession
from apex.twin.seeds import seeds
from apex.types import QuoteDecision

OUTPUT = REPO_ROOT / "results" / "market_study"
SESSIONS = 16
HORIZON_S = 600
MEASURES = ("volatility", "spread", "pricing_error", "trades_per_s", "excess_kurtosis",
            "agent_pnl", "agent_drawdown", "agent_adverse", "agent_fill_rate")  # fmt: skip


def variants(base: ApexConfig) -> list[tuple[str, float, ApexConfig, ScenarioConfig]]:
    """(factor, level, configuration, scenario).  Every factor includes its base level."""
    quiet = ScenarioConfig(name="study", description="")
    m = base.market
    out = []
    for vol in (2.0, 4.0, 8.0, 16.0):
        out.append(("volatility", vol, base.with_updates(market={"fundamental_vol": vol}), quiet))
    for rate in (0.75, 1.5, 3.0, 6.0):
        out.append(("passive_liquidity", rate, base.with_updates(market={"zi_rate": rate}), quiet))
    for scale in (0.5, 1.0, 2.0, 4.0):
        update = {"noise_rate": m.noise_rate * scale, "value_rate": m.value_rate * scale}
        out.append(("arrival_rate", scale, base.with_updates(market=update), quiet))
    for ms in (1.0, 100.0, 400.0, 900.0):
        out.append(("latency_ms", ms, base.with_updates(session={"agent_latency_ms": ms}), quiet))
    for size in (0.0, 100.0, 250.0, 500.0):
        shocks = [{"start_s": 300, "duration_s": 10, "size": -size}] if size else []
        shocked = ScenarioConfig.model_validate({"name": "study", "description": "", "shocks": shocks})
        out.append(("shock_ticks", size, base, shocked))
    for makers in (0, 1, 2, 4):
        out.append(("competing_makers", makers, base.with_updates(market={"n_market_makers": makers}), quiet))
    return out


class Idle:
    name = version = "idle"

    def reset(self) -> None: ...

    def decide(self, _obs: Any, _perception: Any) -> QuoteDecision:
        return QuoteDecision.withdraw("idle")


def describe(session: TradingSession) -> dict[str, float]:
    records = session.records
    mid = np.array([r["true_mid"] for r in records], dtype=float)
    value = np.array([r["fundamental"] for r in records], dtype=float)
    change = np.diff(mid)
    centred = change - change.mean()
    variance = float(np.mean(centred**2))
    begin = session.market.trading_start_ns
    trades = sum(t.time_ns >= begin for t in session.market.exchange.trades)
    return {
        "volatility": float(np.sqrt(variance)),
        "spread": float(np.mean([r["spread"] for r in records])),
        "pricing_error": float(np.sqrt(np.mean((mid - value) ** 2))),
        "trades_per_s": trades / records[-1]["t"],
        "excess_kurtosis": float(np.mean(centred**4)) / variance**2 - 3 if variance else float("nan"),
    }


def study(task: tuple[str, float, ApexConfig, ScenarioConfig, int]) -> dict[str, Any]:
    factor, level, config, scenario, seed = task
    market = describe(run_session(Idle(), TradingSession(config, scenario, seed)))  # type: ignore[arg-type]
    agent = compute_metrics(run_session(make_controller("rule", config), TradingSession(config, scenario, seed)))
    return {
        "factor": factor, "level": level, "seed": seed, **market,
        "agent_pnl": agent["pnl"], "agent_drawdown": agent["max_drawdown"],
        "agent_adverse": agent["adverse_selection"], "agent_fill_rate": agent["fill_rate"],
    }  # fmt: skip


def run(output: Path = OUTPUT, block: Sequence[int] | None = None, workers: int = 10) -> dict[str, Any]:
    block = seeds("calibration", SESSIONS, 2_000) if block is None else block
    base = load_config().with_updates(session={"horizon_s": HORIZON_S})
    cells = variants(base)
    began = time.time()
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(study, [(*cell, seed) for cell in cells for seed in block]))
    summary = {
        "horizon_s": HORIZON_S, "seeds": list(block), "config_digest": base.digest(),
        "elapsed_s": round(time.time() - began),
        "table": [
            {"factor": f, "level": level,
             **{m: summarise([r[m] for r in rows if (r["factor"], r["level"]) == (f, level)]) for m in MEASURES}}
            for f, level, *_ in cells
        ],
    }  # fmt: skip
    output.mkdir(parents=True, exist_ok=True)
    with (output / "runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(clean(summary), indent=1, allow_nan=False))
    return summary


def main() -> None:
    print(f"{'factor':<18}{'level':>7}" + "".join(f"{m[:13]:>15}" for m in MEASURES))
    for row in run()["table"]:
        print(f"{row['factor']:<18}{row['level']:>7g}" + "".join(f"{row[m]['mean']:>15.2f}" for m in MEASURES))


if __name__ == "__main__":
    main()
