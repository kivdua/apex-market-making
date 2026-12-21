"""The risk engine must stop unsafe actions no matter which controller asks."""

import math

import pytest

from apex.config import RiskConfig
from apex.risk import ApprovedOrder, RiskBypassError, RiskEngine, RiskState
from apex.types import BUY, NS, SELL, OrderRequest, WorkingOrder

LIMITS = RiskConfig(max_inventory=300, max_order_size=100, max_open_exposure=1e9, max_drawdown=1000,
                    price_collar_ticks=50, max_data_age_s=2, disconnect_after_s=5,
                    reconnect_cooldown_s=3)  # fmt: skip


@pytest.fixture
def engine():
    return RiskEngine(LIMITS)


def review(engine, request, inventory=0, working=(), mid=1000.0):
    return engine.review(0, request, inventory=inventory, mid=mid, working=working)


def supervise(engine, t, equity=0.0, inventory=0, age=0.1, contact=None):
    return engine.supervise(int(t * NS), equity, inventory, age, int((t if contact is None else contact) * NS))


def test_ordinary_order_is_approved(engine):
    approved = review(engine, OrderRequest(BUY, 50, 998))
    assert approved.request == OrderRequest(BUY, 50, 998)
    assert not engine.events


def test_oversized_order_is_rejected(engine):
    assert review(engine, OrderRequest(BUY, 101, 998)) is None
    assert engine.violations["max_order_size"] == 1


@pytest.mark.parametrize(
    "request_",
    [OrderRequest(BUY, 0, 998), OrderRequest(BUY, -5, 998), OrderRequest(BUY, 10, -1),
     OrderRequest(BUY, math.nan, 998), OrderRequest(BUY, 10, math.nan), OrderRequest(BUY, 10.5, 998),
     OrderRequest(BUY, True, 998), OrderRequest(7, 10, 998), OrderRequest(BUY, 10, 998, "yolo")],
)  # fmt: skip
def test_malformed_orders_are_rejected(engine, request_):
    assert review(engine, request_) is None
    assert engine.violations["malformed_order"] == 1


def test_price_collar(engine):
    assert review(engine, OrderRequest(BUY, 10, 1051)) is None
    assert review(engine, OrderRequest(BUY, 10, 1050)) is not None


def test_inventory_limit_counts_open_orders_and_clips(engine):
    working = [WorkingOrder(1, BUY, 990, 60, 0)]
    approved = review(engine, OrderRequest(BUY, 100, 998), inventory=200, working=working)
    assert approved.request.quantity == 40
    assert engine.violations["max_inventory"] == 1
    assert review(engine, OrderRequest(BUY, 50, 998), inventory=300) is None
    assert review(engine, OrderRequest(SELL, 50, 1002), inventory=300).request.quantity == 50


def test_cancel_in_flight_limits_the_order_but_is_not_blamed_on_the_controller(engine):
    working = [WorkingOrder(1, BUY, 990, 50, 0, cancel_requested=True)]
    approved = review(engine, OrderRequest(BUY, 50, 998), inventory=225, working=working)
    assert approved.request.quantity == 25
    assert engine.counts["max_inventory_in_flight"] == 1
    assert not engine.violations


def test_exposure_limit():
    engine = RiskEngine(LIMITS.model_copy(update={"max_open_exposure": 100_000.0}))
    approved = review(engine, OrderRequest(BUY, 80, 998), inventory=50)
    assert approved.request.quantity == 50  # 100 shares * 1000 in total
    assert engine.violations["max_exposure"] == 1


def test_reduce_orders_can_only_reduce(engine):
    assert review(engine, OrderRequest(BUY, 50, 1003, "reduce"), inventory=10) is None
    assert review(engine, OrderRequest(SELL, 50, 997, "reduce"), inventory=10).request.quantity == 10


def test_drawdown_suspends_trading_permanently(engine):
    supervise(engine, 0, equity=500)
    assert supervise(engine, 1, equity=-499) is RiskState.NORMAL
    assert supervise(engine, 2, equity=-500) is RiskState.SUSPENDED
    assert supervise(engine, 3, equity=10_000) is RiskState.SUSPENDED
    assert review(engine, OrderRequest(BUY, 10, 998)) is None
    assert review(engine, OrderRequest(SELL, 10, 998, "reduce"), inventory=50) is None
    assert review(engine, OrderRequest(SELL, 10, 998, "liquidate"), inventory=50) is not None


def test_controller_cannot_use_the_liquidation_lane_to_add_risk(engine):
    supervise(engine, 0, equity=0)
    supervise(engine, 1, equity=-2000)
    assert review(engine, OrderRequest(BUY, 10, 998, "liquidate"), inventory=50) is None


def test_stale_data_blocks_quoting_until_fresh(engine):
    assert supervise(engine, 10, age=2.5) is RiskState.STALE_DATA
    assert review(engine, OrderRequest(BUY, 10, 998)) is None
    assert supervise(engine, 11, age=0.1) is RiskState.NORMAL


def test_disconnection_then_cooldown_then_recovery(engine):
    supervise(engine, 10)
    assert supervise(engine, 16, age=6, contact=10) is RiskState.DISCONNECTED
    assert supervise(engine, 20) is RiskState.COOLDOWN
    assert review(engine, OrderRequest(BUY, 10, 998)) is None
    assert supervise(engine, 22) is RiskState.COOLDOWN
    assert supervise(engine, 23) is RiskState.NORMAL


def test_inventory_breach_is_logged_once_per_episode(engine):
    for t, inventory in enumerate((310, 320, 100, 305)):
        supervise(engine, t, inventory=inventory)
    assert engine.counts["inventory_breach"] == 2


def test_tokens_cannot_be_forged_replayed_or_altered(engine):
    with pytest.raises(RiskBypassError):
        engine.redeem(ApprovedOrder(1, OrderRequest(BUY, 10_000, 998)))
    approved = review(engine, OrderRequest(BUY, 50, 998))
    engine.redeem(approved)
    with pytest.raises(RiskBypassError):
        engine.redeem(approved)
    approved = review(engine, OrderRequest(BUY, 50, 998))
    with pytest.raises(RiskBypassError):
        engine.redeem(ApprovedOrder(approved.token, OrderRequest(BUY, 100, 998)))
