"""Order placement, cancellation, matching and accounting against the real ABIDES book."""

from collections import Counter

import pytest

from apex.config import PriceShock, ScenarioConfig
from apex.controllers.rule_based import RuleBasedController
from apex.evaluation.metrics import compute_metrics
from apex.evaluation.runner import run_session
from apex.simulator.session import TradingSession
from apex.types import BUY, NS, QuoteDecision
from tests.conftest import NORMAL, TEST_SEED, small_config


@pytest.fixture(scope="module")
def finished():
    config = small_config()
    session = TradingSession(config, NORMAL, TEST_SEED)
    return run_session(RuleBasedController(config.rule, config.risk), session)


def test_market_has_competing_agents_that_trade(finished):
    types = Counter(finished.market.agent_types.values())
    for kind in ("NoiseAgent", "ValueAgent", "ZeroIntelligenceAgent", "MomentumAgent",
                 "MeanReversionAgent", "CompetingMarketMaker"):  # fmt: skip
        assert types[kind] > 0
    active = {finished.market.agent_types[t.aggressive_agent] for t in finished.market.exchange.trades}
    assert {"NoiseAgent", "ValueAgent", "ZeroIntelligenceAgent"} <= active


def test_book_is_never_crossed(finished):
    book = finished.market.exchange.order_books["ABM"]
    assert book.bids[0].price < book.asks[0].price
    assert all(r["bid"] < r["ask"] for r in finished.records if r["bid"] and r["ask"])


def test_apex_trades_and_its_books_match_abides(finished):
    gateway, portfolio = finished.market.gateway, finished.portfolio
    assert len(finished.fills) > 10
    assert gateway.get_holdings("ABM") == portfolio.inventory
    # ABIDES knows nothing about fees or initial capital, so remove both before comparing.
    ours = portfolio.cash + portfolio.fees - portfolio.initial_cash
    assert gateway.holdings["CASH"] == pytest.approx(ours, abs=1e-3)


def test_fills_match_the_public_tape(finished):
    tape = [t for t in finished.market.exchange.trades if 1 in (t.passive_agent, t.aggressive_agent)]
    assert sum(t.quantity for t in tape) == sum(f.quantity for f in finished.fills)
    assert sum(t.quantity for t in tape if t.passive_agent == 1) == sum(
        f.quantity for f in finished.fills if f.maker
    )


def test_apex_never_trades_with_itself(finished):
    assert not [t for t in finished.market.exchange.trades if t.passive_agent == t.aggressive_agent == 1]


def test_metrics_are_consistent(finished):
    m = compute_metrics(finished)
    assert m["volume"] == finished.portfolio.volume
    assert 0 < m["fill_rate"] <= 1 and 0 < m["cancel_rate"] <= 1
    assert m["max_drawdown"] >= 0
    assert m["latency_ms_mean"] >= 2.0  # two one-way trips of at least 1 ms
    assert m["risk_violations"] == 0


def test_place_then_cancel_a_passive_order():
    session = TradingSession(small_config(), NORMAL, TEST_SEED)
    price = session.observation.bid - 60  # deep enough not to fill in two seconds
    session.step(QuoteDecision(bid_price=price, bid_size=10))
    (order,) = session.market.gateway.working.values()
    assert order.accepted and order.price == price and order.side == BUY
    level = [lv for lv in session.market.exchange.order_books["ABM"].bids if lv.price == price]
    assert any(o.agent_id == 1 for o, _ in level[0].visible_orders)
    session.step(QuoteDecision.withdraw())
    assert not session.market.gateway.working
    assert session.market.gateway.cancel_acks == 1
    for level in session.market.exchange.order_books["ABM"].bids:
        assert all(o.agent_id != 1 for o, _ in level.visible_orders)


def test_marketable_order_pays_the_taker_fee():
    session = TradingSession(small_config(), NORMAL, TEST_SEED)
    session.step(QuoteDecision(bid_price=session.observation.ask + 5, bid_size=10))
    assert session.portfolio.inventory == 10
    assert not session.fills[0].maker
    assert session.portfolio.fees == pytest.approx(10 * session.config.costs.taker_fee)


def test_session_covers_exactly_the_horizon(finished):
    assert len(finished.records) == finished.config.session.horizon_s
    assert finished.records[0]["t"] == 0
    assert finished.now_ns - finished.market.trading_start_ns == pytest.approx(120 * NS)
    with pytest.raises(RuntimeError):
        finished.step(QuoteDecision.withdraw())


def test_a_crash_in_value_reaches_prices_quickly():
    """Guards the InformedValueAgent: with upstream ValueAgents the mid barely moved."""
    crash = ScenarioConfig(name="c", shocks=(PriceShock(start_s=30, duration_s=5, size=-300),))
    session = TradingSession(small_config(), crash, TEST_SEED)
    while not session.done:
        session.step(QuoteDecision.withdraw())
    mids = [r["true_mid"] for r in session.records]
    assert mids[60] - mids[29] < -200


def test_very_slow_connections_still_start_up():
    """With one-way latency above 0.5 s the market hours used to arrive after the open."""
    config = small_config(session={"agent_latency_ms": 900.0, "horizon_s": 30})
    session = TradingSession(config, NORMAL, TEST_SEED)
    while not session.done:
        session.step(QuoteDecision.withdraw("idle"))
    assert len(session.records) == 30
