"""The hybrid controller, with scripted stand-ins for the learned policy."""

import dataclasses

import pytest

from apex.config import ApexConfig
from apex.controllers.base import Controller
from apex.controllers.mpc import HybridController, MPCController
from apex.perception.engine import Observation
from apex.types import QuoteDecision

CONFIG = ApexConfig()
ARGS = (CONFIG.mpc, CONFIG.risk, CONFIG.session, CONFIG.costs.maker_fee, CONFIG.costs.taker_fee)


def make_observation(inventory):
    return Observation(
        time_ns=0, elapsed=0.1, bid=99_998, ask=100_002, mid=100_000.0, spread=4.0, imbalance=0.0,
        microprice=100_000.0, volatility=3.0, change_1=0.0, change_5=0.0, change_30=0.0,
        flow_imbalance=0.0, trade_intensity=10.0, data_age_s=0.5, inventory=inventory,
        inventory_fraction=inventory / 300, average_cost=100_000.0, cash=1e8, equity=1e8,
        unrealised=0.0, available_capital=1e8, drawdown=0.0, has_bid=True, has_ask=True,
    )  # fmt: skip


class Script(Controller):
    version = "script"

    def __init__(self, bid, ask, size=50, reduce=0):
        self.quote = (bid, ask, size, reduce)

    def decide(self, obs, perception):
        bid, ask, size, reduce = self.quote
        return QuoteDecision.from_offsets(obs.mid, bid, ask, size, size, reduce=reduce, label="script")


def hybrid(policy, **updates):
    return HybridController(policy, CONFIG.hybrid.model_copy(update=updates), *ARGS)


def offset(obs, price):
    return abs(obs.mid - price)


def test_zero_weight_reproduces_the_pure_mpc():
    obs = make_observation(inventory=80)
    mixed = hybrid(Script(2.0, 9.0), tracking_weight=0.0).decide(obs, None)
    pure = MPCController(*ARGS).decide(obs, None)
    assert (mixed.bid_price, mixed.ask_price, mixed.reduce) == (pure.bid_price, pure.ask_price, pure.reduce)


def test_heavy_weight_follows_a_safe_proposal():
    obs = make_observation(inventory=0)
    decision = hybrid(Script(3.0, 7.0), tracking_weight=1e5, risk_softening=0.0).decide(obs, None)
    assert offset(obs, decision.bid_price) == pytest.approx(3.0, abs=1.0)
    assert offset(obs, decision.ask_price) == pytest.approx(7.0, abs=1.0)


def test_policy_cannot_push_inventory_over_the_limit():
    """At the limit the bid closes, however hard the policy asks for it."""
    limit = CONFIG.risk.max_inventory
    obs = make_observation(inventory=limit)
    decision = hybrid(Script(1.5, None), tracking_weight=1e6, risk_softening=0.0).decide(obs, None)
    assert decision.bid_price is None


def test_influence_shrinks_as_inventory_grows():
    controller = hybrid(Script(2.0, 7.0), tracking_weight=20.0, risk_softening=0.75)
    proposal = Script(2.0, 7.0).decide(make_observation(inventory=0), None)
    weights = [controller._reference(make_observation(inventory=q), proposal).weight for q in (0, 150, 300)]
    assert weights == pytest.approx([20.0, 12.5, 5.0])


def test_withdrawal_and_half_size_map_to_lower_intensity():
    controller = hybrid(Script(3.0, 3.0))
    obs = make_observation(inventory=0)
    full = controller._reference(obs, Script(3.0, 3.0, 50).decide(obs, None))
    half = controller._reference(obs, Script(3.0, 3.0, 25).decide(obs, None))
    none = controller._reference(obs, QuoteDecision.withdraw("x"))
    assert half.bid == pytest.approx(full.bid / 2)
    assert none.bid == none.ask == controller.mpc.u_min


def test_solver_failure_withdraws_instead_of_passing_the_proposal_through(monkeypatch):
    controller = hybrid(Script(1.0, 1.0))
    good = controller.mpc.solve(0, 2.0, 3.0)
    monkeypatch.setattr(controller.mpc, "solve", lambda *a, **k: dataclasses.replace(good, success=False))
    decision = controller.decide(make_observation(inventory=0), None)
    assert decision.bid_price is None and decision.ask_price is None
    assert controller.failures == 1


@pytest.mark.parametrize("inventory", [-100, 0, 100])
def test_strict_withdrawal_closes_both_sides_at_any_inventory(inventory):
    obs = make_observation(inventory)
    decision = hybrid(Script(None, None), withdrawal="strict").decide(obs, None)
    assert decision.bid_price is None and decision.ask_price is None


def test_withdrawal_binds_even_when_the_policy_has_no_weight():
    obs = make_observation(inventory=0)
    decision = hybrid(Script(None, 2.0), withdrawal="strict", tracking_weight=0.0).decide(obs, None)
    assert decision.bid_price is None and decision.ask_price is not None


def test_adding_mode_never_blocks_a_quote_that_shrinks_the_position():
    long = hybrid(Script(None, None), withdrawal="adding").decide(make_observation(100), None)
    assert long.bid_price is None and long.ask_price is not None
    short = hybrid(Script(None, None), withdrawal="adding").decide(make_observation(-100), None)
    assert short.bid_price is not None and short.ask_price is None


def test_soft_mode_reproduces_the_original_flaw():
    """Version 1 turned 'no bid' into a wide bid."""
    obs = make_observation(inventory=0)
    decision = hybrid(Script(None, 2.0), withdrawal="soft", tracking_weight=20.0).decide(obs, None)
    assert decision.bid_price is not None


def test_withdrawal_lasts_one_decision():
    controller = hybrid(Script(None, None), withdrawal="strict")
    controller.decide(make_observation(0), None)
    controller.policy = Script(3.0, 3.0)
    decision = controller.decide(make_observation(0), None)
    assert decision.bid_price is not None and decision.ask_price is not None
