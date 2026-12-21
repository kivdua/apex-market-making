"""Exploratory follow-up: does the MPC overrule a sound proposal during the crash?

Studies version 1 of the hybrid.  Compares its final bid with the bid its policy proposed, second by second, in calm
trading and in the first seconds of the crash.  Writes results/evaluation/override_analysis.json.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from apex.config import REPO_ROOT, load_config, load_scenario
from apex.controllers.factory import make_controller
from apex.evaluation.runner import safe_decide
from apex.simulator.session import TradingSession
from apex.twin.seeds import seeds

WINDOWS = {"calm": (300, 600), "crash": (601, 610)}


def observe(seed: int) -> list[dict]:
    config = load_config()
    controller = make_controller("hybrid_v1", config)
    controller.reset()
    session = TradingSession(config, load_scenario("price_crash"), seed)
    out = []
    while not session.done and session.elapsed_s < 611:
        obs = session.observation
        decision = safe_decide(controller, session)
        proposed = decision.diagnostics.get("proposed_bid")
        for window, (low, high) in WINDOWS.items():
            if low <= session.elapsed_s < high:
                out.append({
                    "window": window, "long": obs.inventory > 0,
                    "proposed_offset": None if proposed is None else obs.mid - proposed,
                    "final_offset": None if decision.bid_price is None else obs.mid - decision.bid_price,
                })  # fmt: skip
        session.step(decision)
    return out


def main() -> None:
    with ProcessPoolExecutor(10) as pool:
        rows = [r for part in pool.map(observe, seeds("test", 30)) for r in part]
    result = {}
    for window in WINDOWS:
        part = [r for r in rows if r["window"] == window]
        no_bid = [r for r in part if r["proposed_offset"] is None]
        both = [r for r in part if r["proposed_offset"] is not None and r["final_offset"] is not None]
        result[window] = {
            "decisions": len(part),
            "policy_proposed_no_bid": len(no_bid) / len(part),
            "bid_anyway_when_policy_proposed_none": float(np.mean([r["final_offset"] is not None for r in no_bid])) if no_bid else None,
            "median_bid_offset_when_policy_proposed_none": float(np.median([r["final_offset"] for r in no_bid if r["final_offset"] is not None] or [np.nan])),
            "hybrid_bid_present": float(np.mean([r["final_offset"] is not None for r in part])),
            "mean_offset_proposed": float(np.mean([r["proposed_offset"] for r in both])),
            "mean_offset_final": float(np.mean([r["final_offset"] for r in both])),
        }  # fmt: skip
    (REPO_ROOT / "results" / "evaluation" / "override_analysis.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
