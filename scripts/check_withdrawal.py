"""Design check for the withdrawal rule, on calibration seeds and shocks no larger than in training.

Compares the three withdrawal modes and PPO on a 300-tick fall and a 300-tick jump.  Never
touches test seeds.  Writes results/withdrawal_check.json.
"""

from __future__ import annotations

import json

import numpy as np

from apex.config import REPO_ROOT, PriceShock, ScenarioConfig, load_config
from apex.controllers.factory import HYBRID_V1
from apex.evaluation.runner import Job, run_jobs
from apex.evaluation.stats import paired_test, summarise
from apex.twin.sampling import MAX_SHOCK
from apex.twin.seeds import seeds

ARMS = ("soft", "adding", "strict", "ppo")


def main() -> None:
    base = load_config().with_updates(session={"horizon_s": 900})
    block = seeds("calibration", 40, 5_000)
    scenarios = [
        ScenarioConfig(name=name, shocks=(PriceShock(start_s=300, duration_s=10, size=size, liquidation_shares=2000),))
        for name, size in (("mild_crash", -MAX_SHOCK), ("mild_jump", MAX_SHOCK))
    ]  # fmt: skip
    jobs = [
        Job("ppo", s, seed, base) if arm == "ppo"
        else Job("hybrid", s, seed, base.with_updates(hybrid={**HYBRID_V1, "withdrawal": arm}))
        for s in scenarios for arm in ARMS for seed in block
    ]  # fmt: skip
    rows = run_jobs(jobs)
    table = []
    for i, s in enumerate(scenarios):
        start = i * len(ARMS) * len(block)
        cell = {a: rows[start + j * len(block) : start + (j + 1) * len(block)] for j, a in enumerate(ARMS)}
        for arm in ARMS:
            entry = {"scenario": s.name, "arm": arm}
            for metric in ("pnl", "max_drawdown", "inventory_rms", "suspended"):
                values = np.array([float(r[metric]) for r in cell[arm]])
                soft = np.array([float(r[metric]) for r in cell["soft"]])
                entry[metric] = summarise(values)
                if arm != "soft":
                    entry[f"{metric}_minus_soft"] = paired_test(values, soft)
            table.append(entry)
            gain = entry.get("pnl_minus_soft")
            print(s.name, arm, *(f"{m}={entry[m]['mean']:.2f}" for m in ("pnl", "max_drawdown", "inventory_rms", "suspended")),
                  "" if gain is None else f"pnl vs soft {gain['difference']:+.0f} [{gain['ci_low']:+.0f}, {gain['ci_high']:+.0f}]")  # fmt: skip
    path = REPO_ROOT / "results" / "withdrawal_check.json"
    path.write_text(json.dumps({"seeds": block, "shock_ticks": MAX_SHOCK, "table": table}, indent=1))


if __name__ == "__main__":
    main()
