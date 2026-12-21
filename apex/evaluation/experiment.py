"""The comparative experiment behind every published result.

    python -m apex.evaluation.experiment

Hypotheses, metrics and tests are fixed in this file.  Each strategy runs on the same
held-out seeds in every scenario, so comparisons are paired.  Writes to
``results/evaluation/``: ``runs.csv`` (one row per session), ``summary.json`` (tables and
tests), ``curves.json`` (one example session per cell) and ``manifest.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from apex.backend.storage import clean
from apex.config import REPO_ROOT, ApexConfig, ScenarioConfig, load_config, load_scenario
from apex.controllers.factory import DEFAULT_CHECKPOINT, STRATEGIES
from apex.evaluation.runner import Job, run_jobs
from apex.evaluation.stats import holm, paired_test, summarise
from apex.logging_setup import configure_logging
from apex.twin.seeds import seeds

log = logging.getLogger(__name__)
OUTPUT = REPO_ROOT / "results" / "evaluation"
SCENARIOS = ("normal", "price_crash", "extreme_volatility", "liquidity_withdrawal",
             "latency_spike", "exchange_outage")  # fmt: skip
METRICS = ("pnl", "max_drawdown", "sharpe", "inventory_rms", "inventory_max_abs", "time_near_limit",
           "fill_rate", "spread_captured", "adverse_selection", "cancel_rate", "latency_ms_mean",
           "risk_violations", "inventory_breaches", "suspended", "volume", "fees", "solver_failures",
           "decision_ms_p95")  # fmt: skip
BASELINES = ("rule", "ppo", "mpc")
Rows = list[dict[str, Any]]


def pick(rows: Rows, strategy: str, scenario: str, metric: str) -> np.ndarray:
    chosen = [r for r in rows if r["strategy"] == strategy and r["scenario"] == scenario]
    return np.array([float(r[metric]) for r in sorted(chosen, key=lambda r: r["seed"])])


def consistency(rows: Rows, strategy: str, scenarios: tuple[str, ...]) -> np.ndarray:
    """Per seed: standard deviation of session Sharpe across scenarios.  Lower is steadier."""
    table = np.stack([pick(rows, strategy, s, "sharpe") for s in scenarios])
    return np.std(np.nan_to_num(table, nan=0.0), axis=0, ddof=1)


def hypotheses(rows: Rows, scenarios: tuple[str, ...]) -> list[dict[str, Any]]:
    tests: list[dict[str, Any]] = []

    def add(name: str, claim: str, scope: str, against: str, a: np.ndarray, b: np.ndarray) -> None:
        tests.append({"hypothesis": name, "claim": claim, "scope": scope, "against": against,
                      "hybrid_mean": float(np.mean(a)), "other_mean": float(np.mean(b)),
                      **paired_test(a, b)})  # fmt: skip

    for s in scenarios:
        add("H1", "lower inventory risk (RMS inventory) than PPO", s, "ppo",
            pick(rows, "hybrid", s, "inventory_rms"), pick(rows, "ppo", s, "inventory_rms"))  # fmt: skip
    for s in ("extreme_volatility", "price_crash"):
        if s in scenarios:
            add("H2", "fewer risk-constraint violations than PPO in volatile markets", s, "ppo",
                pick(rows, "hybrid", s, "risk_violations"), pick(rows, "ppo", s, "risk_violations"))  # fmt: skip
    for other in BASELINES:
        add("H3", "less variation in session Sharpe across scenarios", "all", other,
            consistency(rows, "hybrid", scenarios), consistency(rows, other, scenarios))  # fmt: skip
    for test, adjusted in zip(tests, holm([t["p"] for t in tests]), strict=True):
        test["p_holm"] = adjusted
        if adjusted >= 0.05:
            test["verdict"] = "inconclusive"
        else:  # every hypothesis predicts a lower value for the hybrid
            test["verdict"] = "supported" if test["difference"] < 0 else "contradicted"
    return tests


def summarise_rows(rows: Rows, scenarios: tuple[str, ...]) -> dict[str, Any]:
    table = [
        {"scenario": s, "strategy": k, "metrics": {m: summarise(pick(rows, k, s, m)) for m in METRICS}}
        for s in scenarios for k in STRATEGIES
    ]  # fmt: skip
    paired = [
        {"scenario": s, "metric": m, "against": other,
         **paired_test(pick(rows, "hybrid", s, m), pick(rows, other, s, m))}
        for s in scenarios for m in ("pnl", "sharpe", "max_drawdown", "inventory_rms") for other in BASELINES
    ]  # fmt: skip
    steadiness = {k: summarise(consistency(rows, k, scenarios)) for k in STRATEGIES}
    return {"table": table, "paired": paired, "consistency": steadiness,
            "hypotheses": hypotheses(rows, scenarios)}  # fmt: skip


def write_rows(path: Path, rows: Rows) -> None:
    names = [k for k in rows[0] if k not in ("curve", "violations_by_rule")]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> Rows:
    text = {"strategy", "scenario", "tag", "config_digest", "agent_version"}

    def parse(key: str, value: str) -> Any:
        if key in text:
            return value
        return {"True": 1.0, "False": 0.0}.get(value) if value in ("True", "False") else float(value)

    with path.open() as handle:
        return [{k: parse(k, v) for k, v in row.items()} for row in csv.DictReader(handle)]


def thin(curve: dict[str, list[float]], points: int = 300) -> dict[str, list[float]]:
    stride = max(1, len(curve["t"]) // points)
    return {k: [round(float(x), 2) for x in v[::stride]] for k, v in curve.items()}


def run(
    config: ApexConfig, scenarios: list[ScenarioConfig], n_seeds: int, checkpoint: Path, output: Path,
    workers: int, extra_policies: dict[str, Path] | None = None, extra_seeds: int = 10,
    seed_offset: int = 0,
) -> dict[str, Any]:  # fmt: skip
    output.mkdir(parents=True, exist_ok=True)
    names = tuple(s.name for s in scenarios)
    block = seeds("test", n_seeds, seed_offset)
    jobs = [
        Job(k, s, seed, config, str(checkpoint), keep_curve=seed == block[0])
        for s in scenarios for k in STRATEGIES for seed in block
    ]  # fmt: skip
    began = time.time()

    def report(done: int, total: int) -> None:
        if done % 60 == 0 or done == total:
            log.info("evaluation", extra={"fields": {"done": done, "total": total,
                                                     "elapsed_s": round(time.time() - began)}})  # fmt: skip

    rows = run_jobs(jobs, workers, report)
    summary = summarise_rows(rows, names)

    # Would another PPO training seed have changed the conclusion?
    others = extra_policies or {}
    if others:
        jobs = [
            Job(k, s, seed, config, str(path), tag=tag)
            for tag, path in others.items() for s in scenarios for k in ("ppo", "hybrid")
            for seed in block[:extra_seeds]
        ]  # fmt: skip
        repeats = run_jobs(jobs, workers, report)
        write_rows(output / "policy_seeds.csv", repeats)
        summary["policy_seeds"] = [
            {"policy": tag, "scenario": s, "strategy": k,
             "metrics": {m: summarise(pick([r for r in repeats if r["tag"] == tag], k, s, m))
                         for m in ("pnl", "sharpe", "max_drawdown", "inventory_rms", "risk_violations")}}
            for tag in others for s in names for k in ("ppo", "hybrid")
        ]  # fmt: skip

    summary |= {"strategies": list(STRATEGIES), "scenarios": list(names), "metrics": list(METRICS),
                "seeds": block, "config_digest": config.digest()}  # fmt: skip
    curves = [
        {"strategy": r["strategy"], "scenario": r["scenario"], "seed": r["seed"], **thin(r["curve"])}
        for r in rows if "curve" in r
    ]  # fmt: skip
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - began), "config": config.model_dump(mode="json"),
        "config_digest": config.digest(), "scenarios": [s.model_dump(mode="json") for s in scenarios],
        "seeds": block, "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {p: version(p) for p in ("numpy", "pandas", "torch", "stable-baselines3", "casadi",
                                             "gymnasium", "scipy")},
        "command": " ".join(sys.argv[1:]),
    }  # fmt: skip
    write_rows(output / "runs.csv", rows)
    for name, data in (("summary", summary), ("curves", curves), ("manifest", manifest)):
        (output / f"{name}.json").write_text(json.dumps(clean(data), indent=1, allow_nan=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--policy", action="append", default=[], metavar="NAME=PATH",
                        help="another PPO checkpoint for the policy-seed robustness check")  # fmt: skip
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    configure_logging()
    others = {name: Path(path) for name, path in (item.split("=", 1) for item in args.policy)}
    summary = run(load_config(), [load_scenario(s) for s in args.scenarios], args.seeds,
                  args.checkpoint, args.output, args.workers, others)  # fmt: skip
    for test in summary["hypotheses"]:
        print(f"{test['hypothesis']} {test['scope']:<22} vs {test['against']:<5} "
              f"diff {test['difference']:+9.3f} [{test['ci_low']:+.3f}, {test['ci_high']:+.3f}] "
              f"p_holm {test['p_holm']:.4f}  {test['verdict']}")  # fmt: skip


if __name__ == "__main__":
    main()
