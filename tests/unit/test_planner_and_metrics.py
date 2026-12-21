import math

import numpy as np
import pytest

from apex.evaluation.metrics import max_drawdown, session_sharpe
from apex.simulator.planner import plan
from apex.types import BUY, SELL, OrderRequest, QuoteDecision, WorkingOrder


def quotes(bid=998, ask=1002, size=50, reduce=0):
    return QuoteDecision(bid, ask, size, size, reduce)


def test_places_both_sides_when_nothing_is_working():
    p = plan(quotes(), [], 0, 999, 1001)
    assert p.cancels == ()
    assert set(p.orders) == {OrderRequest(BUY, 50, 998), OrderRequest(SELL, 50, 1002)}


def test_keeps_an_unchanged_order_and_its_queue_position():
    working = [WorkingOrder(1, BUY, 998, 40, 0), WorkingOrder(2, SELL, 1003, 50, 0)]
    p = plan(quotes(), working, 0, 999, 1001)
    assert p.cancels == (2,)
    assert p.orders == (OrderRequest(SELL, 50, 1002),)


def test_replaces_a_mostly_filled_order():
    assert plan(quotes(ask=None), [WorkingOrder(1, BUY, 998, 10, 0)], 0, 999, 1001).cancels == (1,)


def test_withdraw_cancels_everything_once():
    working = [WorkingOrder(1, BUY, 998, 50, 0), WorkingOrder(2, SELL, 1002, 50, 0, cancel_requested=True)]
    p = plan(QuoteDecision.withdraw(), working, 0, 999, 1001)
    assert p.cancels == (1,) and p.orders == ()


def test_reduce_crosses_the_spread_and_pulls_the_opposite_quote():
    working = [WorkingOrder(1, BUY, 998, 50, 0)]
    p = plan(quotes(reduce=60), working, 80, 999, 1001)
    assert p.cancels == (1,)
    assert OrderRequest(SELL, 60, 994, "reduce") in p.orders
    assert not any(o.side == BUY for o in p.orders)
    short = plan(quotes(reduce=60), [], -80, 999, 1001)
    assert OrderRequest(BUY, 60, 1006, "reduce") in short.orders


def test_from_offsets_rounds_outwards_and_never_crosses():
    d = QuoteDecision.from_offsets(1000.5, 2.0, 2.0, 50, 50)
    assert (d.bid_price, d.ask_price) == (998, 1003)
    d = QuoteDecision.from_offsets(1000.0, -3.0, 1.0, 50, 50)
    assert d.bid_price < d.ask_price
    assert QuoteDecision.from_offsets(1000.0, None, 2.0, 50, 50).bid_size == 0


def test_max_drawdown():
    assert max_drawdown(np.array([0, 5, 3, 8, 1, 4.0])) == 7.0
    assert max_drawdown(np.array([1, 2, 3.0])) == 0.0


def test_session_sharpe():
    changes = np.array([1.0, 3.0, 2.0, 2.0])
    equity = np.concatenate([[0], np.cumsum(changes)])
    assert session_sharpe(equity, 1) == pytest.approx(2 / np.std(changes, ddof=1) * 2)
    assert math.isnan(session_sharpe(np.zeros(10), 1))
