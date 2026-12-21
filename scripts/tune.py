"""Tune the non-learning controllers on calibration seeds, with one criterion for all.

Criterion: mean over randomised training scenarios of dollars earned minus maximum
drawdown, the same number that selects PPO checkpoints.  Each strategy gets a similar
number of candidates, so the baseline is a serious opponent and not a strawman.

    python scripts/tune.py rule mpc     # before or during PPO training
    python scripts/tune.py hybrid       # needs a trained policy
"""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import yaml

from apex.config import CONFIG_DIR, REPO_ROOT, load_config
from apex.evaluation.runner import Job, run_jobs
from apex.training.train import utility
from apex.twin.sampling import sample_training_scenario
from apex.twin.seeds import seeds

GRIDS = {
    # Second pass.  The first grids (results/tuning_first_pass.json) had their best points on the edge.
    "rule": {"half_spread": [3.0, 4.0, 6.0], "skew_ticks": [10.0, 20.0, 30.0], "vol_multiplier": [0.0, 1.0]},
    "mpc": {"risk_aversion": [1e-5, 2.5e-5, 5e-5], "adverse_selection": [2.0, 2.5, 3.5],
            "terminal_penalty": [1e-4, 5e-4]},
    # Version 2.  Version 1's two passes are recorded as "hybrid" (first pass) and "hybrid_v1".
    "hybrid": {"withdrawal": ["adding", "strict"], "tracking_weight": [600.0, 2400.0, 9600.0],
               "risk_softening": [0.5, 0.75, 1.0]},
}  # fmt: skip
SESSIONS = 20
HORIZON_S = 900


def tune(name: str, workers: int) -> dict[str, float | str]:
    base = load_config().with_updates(session={"horizon_s": HORIZON_S})
    grid = GRIDS[name]
    candidates = [dict(zip(grid, values, strict=True)) for values in itertools.product(*grid.values())]
    rng = np.random.default_rng(777)
    cases = [(sample_training_scenario(rng, HORIZON_S), s) for s in seeds("calibration", SESSIONS, 500)]
    jobs = [
        Job(name, scenario, seed, base.with_updates(**{name: candidate}))
        for candidate in candidates for scenario, seed in cases
    ]  # fmt: skip
    rows = run_jobs(jobs, workers)
    scores = np.array([utility(r) for r in rows]).reshape(len(candidates), SESSIONS)
    order = np.argsort(-scores.mean(axis=1))
    evidence = [
        {**candidates[i], "score": round(float(scores[i].mean()), 2),
         "stderr": round(float(scores[i].std(ddof=1) / np.sqrt(SESSIONS)), 2)}
        for i in order
    ]  # fmt: skip
    path = REPO_ROOT / "results" / "tuning.json"
    record = json.loads(path.read_text()) if path.exists() else {}
    record[name] = evidence
    path.write_text(json.dumps(record, indent=1))
    print(name, *evidence[:4], sep="\n  ")
    return candidates[order[0]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("strategies", nargs="*", default=["rule", "mpc"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    path = CONFIG_DIR / "calibrated.yaml"
    for name in args.strategies:
        best = tune(name, args.workers)
        text = path.read_text()
        header = "".join(line for line in text.splitlines(keepends=True) if line.startswith("#"))
        data = yaml.safe_load(text) or {}
        data.setdefault(name, {}).update(best)
        path.write_text(header + yaml.safe_dump(data, sort_keys=True))


if __name__ == "__main__":
    main()
