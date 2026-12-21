"""Hostile and broken controllers, exercised through the full execution path."""

import math

import pytest

from apex.config import ExchangeOutage, LatencySpike, PriceShock, ScenarioConfig
from apex.controllers.base import Controller
from apex.controllers.rule_based import RuleBasedController
from apex.evaluation.runner import run_session
from apex.risk import ApprovedOrder, RiskBypassError
from apex.simulator.session import TradingSession
from apex.types import BUY, OrderRequest, QuoteDecision
from tests.conftest import NORMAL, TEST_SEED, small_config


class Scripted(Controller):
    def __init__(self, function):
        self._function = function

    def decide(self, obs, perception):
        return self._function(obs)


def play(function, scenario=NORMAL, **updates):
    return run_session(Scripted(function), TradingSession(small_config(**updates), scenario, TEST_SEED))


def test_relentless_buyer_cannot_pass_the_inventory_limit():
    session = play(lambda o: QuoteDecision(bid_price=int(o.mid) + 10, bid_size=100), risk={"max_drawdown": 1e9})
    inventory = [r["inventory"] for r in session.records]
    assert max(inventory) == 300  # reaches the limit, and stops there
    assert session.risk.violations["max_inventory"] > 0
    assert session.risk.counts["inventory_breach"] == 0


def test_oversized_orders_never_reach_the_exchange():
    session = play(lambda o: QuoteDecision(int(o.mid) - 5, int(o.mid) + 5, 5_000, 5_000))
    assert session.orders_sent == 0 and not session.fills
    assert session.risk.violations["max_order_size"] == 240


@pytest.mark.parametrize(
    "bad",
    [
        lambda o: None,
        lambda o: "sell everything",
        lambda o: QuoteDecision(bid_price=math.nan, bid_size=50),
        lambda o: QuoteDecision(bid_price=99_990, bid_size="fifty"),
        lambda o: 1 / 0,
    ],
)
def test_broken_controllers_are_contained(bad):
    session = play(bad)
    assert session.orders_sent == 0
    assert sum(session.risk.violations.values()) >= 120  # flagged at every step


def test_gateway_refuses_unapproved_orders():
    session = TradingSession(small_config(), NORMAL, TEST_SEED)
    with pytest.raises(RiskBypassError):
        session.market.gateway.submit(ApprovedOrder(1, OrderRequest(BUY, 10, 99_990)))
    assert not session.market.gateway.working


def test_drawdown_suspends_cancels_and_flattens():
    crash = ScenarioConfig(name="c", shocks=(PriceShock(start_s=30, duration_s=5, size=-500, liquidation_shares=2000),))
    session = play(lambda o: QuoteDecision(bid_price=int(o.mid) + 5, bid_size=100), crash,
                   risk={"max_drawdown": 8_000.0})
    assert session.risk.state.value == "suspended"
    assert session.portfolio.inventory == 0
    assert not session.market.gateway.working
    first = next(i for i, r in enumerate(session.records) if r["risk_state"] == "suspended")
    after = [f for f in session.fills if f.time_ns > session.market.trading_start_ns + (first + 1) * 10**9]
    assert all(f.side == -1 for f in after)  # only liquidation from here on


def test_outage_is_detected_and_recovered():
    config = small_config()
    outage = ScenarioConfig(name="o", outages=(ExchangeOutage(start_s=40, duration_s=20),))
    session = run_session(
        RuleBasedController(config.rule, config.risk), TradingSession(config, outage, TEST_SEED)
    )
    states = {round(r["t"]): r["risk_state"] for r in session.records}
    assert states[39] == "normal"
    assert states[44] == "stale_data"
    assert states[50] == "disconnected"
    assert states[62] == "cooldown"
    assert states[70] == "normal"
    trades = [(t.time_ns - session.market.trading_start_ns) / 1e9 for t in session.market.exchange.trades]
    assert not [t for t in trades if 40 <= t < 60]
    assert [t for t in trades if t >= 60]


def test_latency_spike_is_measured():
    config = small_config()
    spike = ScenarioConfig(name="l", latency=(LatencySpike(start_s=0, duration_s=120, agent_extra_ms=150),))
    session = run_session(
        RuleBasedController(config.rule, config.risk), TradingSession(config, spike, TEST_SEED)
    )
    trips = session.market.gateway.round_trips_ns
    assert min(trips) >= 300e6
