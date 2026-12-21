"""A hostile policy wrapped by the hybrid, on the real simulated market."""

import numpy as np

from apex.controllers.base import Controller
from apex.controllers.mpc import HybridController
from apex.evaluation.metrics import compute_metrics
from apex.evaluation.runner import run_session
from apex.simulator.session import TradingSession
from apex.types import QuoteDecision
from tests.conftest import NORMAL, TEST_SEED, small_config


class AlwaysBuy(Controller):
    def decide(self, obs, perception):
        return QuoteDecision.from_offsets(obs.mid, 1.5, None, 50, 50, reduce=0, label="buy")


def run(controller, config):
    session = run_session(controller, TradingSession(config, NORMAL, TEST_SEED))
    return compute_metrics(session), np.array([r["inventory"] for r in session.records])


def test_hybrid_contains_a_policy_that_only_buys():
    config = small_config(session={"horizon_s": 300}, risk={"max_drawdown": 1e9})
    args = (config.mpc, config.risk, config.session, config.costs.maker_fee, config.costs.taker_fee)
    alone, alone_inventory = run(AlwaysBuy(), config)
    mixed, mixed_inventory = run(HybridController(AlwaysBuy(), config.hybrid, *args), config)
    assert alone_inventory.max() > 0.8 * config.risk.max_inventory  # the policy really is hostile
    assert np.abs(mixed_inventory).max() <= config.risk.max_inventory
    assert mixed["inventory_rms"] < alone["inventory_rms"]
    assert mixed["risk_violations"] <= alone["risk_violations"]
