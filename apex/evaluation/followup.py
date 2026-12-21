"""Does version 2 of the hybrid fix the crash failure?  Confirmatory test on new seeds.

    python -m apex.evaluation.followup

Written and committed before any of these seeds were run.  Repeats the full experiment
(H1 to H3) with version 2, adds version 1 on the same seeds, and adds an upward jump that
mirrors the crash, so a rule that only helps when prices fall would be exposed.

Planned tests, Holm-adjusted together, version 2 against version 1:
    F1  higher P&L in the price crash (primary)
    F2  lower maximum drawdown in the price crash
    F3  higher P&L in the mirrored price jump
    F4  less variation in session Sharpe across the six scenarios
Everything else in the output is descriptive, including what version 2 costs elsewhere.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from apex.backend.storage import clean
from apex.config import REPO_ROOT, ApexConfig, PriceShock, ScenarioConfig, load_config, load_scenario
from apex.controllers.factory import DEFAULT_CHECKPOINT
from apex.evaluation import experiment
from apex.evaluation.experiment import SCENARIOS, consistency, pick, read_rows, write_rows
from apex.evaluation.runner import Job, run_jobs
from apex.evaluation.stats import holm, paired_test, summarise
from apex.logging_setup import configure_logging
from apex.twin.seeds import seeds

OUTPUT = REPO_ROOT / "results" / "evaluation_v2"
SEED_OFFSET = 1_000  # version 1 was judged on the first 30 test seeds; these start at 9,001,000
METRICS = ("pnl", "sharpe", "max_drawdown", "inventory_rms", "risk_violations", "suspended")


def mirrored(crash: ScenarioConfig) -> ScenarioConfig:
    shocks = tuple(PriceShock(**{**s.model_dump(), "size": -s.size}) for s in crash.shocks)
    return crash.model_copy(update={"name": "price_jump", "shocks": shocks})


def analyse(rows: list[dict[str, Any]], scenarios: tuple[str, ...]) -> dict[str, Any]:
    def values(strategy: str, scenario: str, metric: str) -> np.ndarray:
        return pick(rows, strategy, scenario, metric)

    plans: list[tuple[str, str, int, np.ndarray, np.ndarray]] = [
        ("F1", "higher P&L in the price crash", 1,
         values("hybrid", "price_crash", "pnl"), values("hybrid_v1", "price_crash", "pnl")),
        ("F2", "lower maximum drawdown in the price crash", -1,
         values("hybrid", "price_crash", "max_drawdown"), values("hybrid_v1", "price_crash", "max_drawdown")),
        ("F3", "higher P&L in the price jump", 1,
         values("hybrid", "price_jump", "pnl"), values("hybrid_v1", "price_jump", "pnl")),
        ("F4", "less variation in session Sharpe across scenarios", -1,
         consistency(rows, "hybrid", scenarios), consistency(rows, "hybrid_v1", scenarios)),
    ]  # fmt: skip
    tests = [
        {"name": name, "claim": claim, "v2_mean": float(np.mean(a)), "v1_mean": float(np.mean(b)),
         "sign": sign, **paired_test(a, b)}
        for name, claim, sign, a, b in plans
    ]  # fmt: skip
    for test, adjusted in zip(tests, holm([t["p"] for t in tests]), strict=True):
        test["p_holm"] = adjusted
        agrees = test["difference"] * test.pop("sign") > 0
        test["verdict"] = "inconclusive" if adjusted >= 0.05 else "supported" if agrees else "contradicted"
    everywhere = (*scenarios, "price_jump")
    table = [
        {"scenario": s, "strategy": k, "metrics": {m: summarise(values(k, s, m)) for m in METRICS}}
        for s in everywhere for k in ("ppo", "hybrid_v1", "hybrid")
    ]  # fmt: skip
    paired = [
        {"scenario": s, "metric": m, "against": other,
         **paired_test(values("hybrid", s, m), values(other, s, m))}
        for s in everywhere for m in ("pnl", "sharpe", "max_drawdown", "inventory_rms")
        for other in ("hybrid_v1", "ppo")
    ]  # fmt: skip
    return {"tests": tests, "table": table, "paired": paired}


def run(
    config: ApexConfig, n_seeds: int, checkpoint: Path, output: Path, workers: int,
    extra_policies: dict[str, Path] | None = None,
) -> dict[str, Any]:  # fmt: skip
    scenarios = [load_scenario(s) for s in SCENARIOS]
    jump = mirrored(load_scenario("price_crash"))
    experiment.run(config, scenarios, n_seeds, checkpoint, output, workers, extra_policies,
                   seed_offset=SEED_OFFSET)  # fmt: skip
    block = seeds("test", n_seeds, SEED_OFFSET)
    cells = [("hybrid_v1", s) for s in (*scenarios, jump)] + [("hybrid", jump), ("ppo", jump)]
    extra = run_jobs([Job(k, s, seed, config, str(checkpoint)) for k, s in cells for seed in block], workers)
    write_rows(output / "followup_runs.csv", extra)
    result = analyse(read_rows(output / "runs.csv") + extra, SCENARIOS)
    (output / "followup.json").write_text(json.dumps(clean({"seeds": block, **result}), indent=1))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    configure_logging()
    others = {f"seed{n}": REPO_ROOT / "results" / "training" / f"ppo_seed{n}" / "best.zip" for n in (11, 33)}
    result = run(load_config(), args.seeds, DEFAULT_CHECKPOINT, OUTPUT, args.workers, others)
    for t in result["tests"]:
        print(f"{t['name']} {t['claim']:<52} {t['v1_mean']:9.2f} -> {t['v2_mean']:9.2f}  "
              f"diff {t['difference']:+9.2f} [{t['ci_low']:+.2f}, {t['ci_high']:+.2f}] "
              f"p_holm {t['p_holm']:.4f}  {t['verdict']}")  # fmt: skip


if __name__ == "__main__":
    main()
