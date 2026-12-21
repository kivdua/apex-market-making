"""Exploratory follow-up: who holds what when the price crash hits?

Run after the main evaluation, on the same seeds and with nothing re-tuned.  Writes
results/evaluation/crash_analysis.json.
"""

from __future__ import annotations

import json

import numpy as np

from apex.config import REPO_ROOT, PriceShock, ScenarioConfig, load_config, load_scenario
from apex.controllers.factory import DEFAULT_CHECKPOINT
from apex.evaluation.runner import Job, run_jobs
from apex.evaluation.stats import summarise
from apex.twin.seeds import seeds

STRATEGIES = ("rule", "ppo", "mpc", "hybrid_v1")  # explains the first evaluation
START, END = 600, 640


def mirrored(crash: ScenarioConfig) -> ScenarioConfig:
    """The same event upwards: separates reacting to a move from a standing short bias."""
    shocks = tuple(PriceShock(**{**s.model_dump(), "size": -s.size}) for s in crash.shocks)
    return crash.model_copy(update={"name": "price_jump", "shocks": shocks})


def main() -> None:
    config = load_config()
    crash = load_scenario("price_crash")
    block = seeds("test", 30)
    scenarios = (crash, mirrored(crash))
    jobs = [Job(k, s, seed, config, str(DEFAULT_CHECKPOINT), keep_curve=True)
            for s in scenarios for k in STRATEGIES for seed in block]  # fmt: skip
    rows = run_jobs(jobs, workers=10)
    table = []
    for s in scenarios:
        for k in STRATEGIES:
            curves = [r["curve"] for r in rows if r["strategy"] == k and r["scenario"] == s.name]

            def at(name: str, t: int, curves=curves) -> np.ndarray:
                return np.array([np.interp(t, c["t"], c[name]) for c in curves])

            table.append({
                "scenario": s.name, "strategy": k,
                "inventory_before": summarise(at("inventory", START)),
                "inventory_after_5s": summarise(at("inventory", START + 5)),
                "inventory_after_10s": summarise(at("inventory", START + 10)),
                "pnl_during": summarise(at("pnl", END) - at("pnl", START)),
                "pnl_from_position_held": summarise(
                    at("inventory", START) * (at("mid", END) - at("mid", START)) / 100),
                "pnl_total": summarise([r["pnl"] for r in rows if r["strategy"] == k and r["scenario"] == s.name]),
            })  # fmt: skip
    path = REPO_ROOT / "results" / "evaluation" / "crash_analysis.json"
    path.write_text(json.dumps({"seeds": block, "window_s": [START, END], "table": table}, indent=1))
    for row in table:
        cells = [f"{m} {v['mean']:.0f} [{v['ci_low']:.0f}, {v['ci_high']:.0f}]" for m, v in row.items() if isinstance(v, dict)]
        print(row["scenario"], row["strategy"], *cells, sep=" | ")


if __name__ == "__main__":
    main()
