import math

import numpy as np
import pytest

from apex.config import ApexConfig, CostConfig
from apex.perception import FEATURE_NAMES, MarketPerception
from apex.perception import features as f
from apex.portfolio import Portfolio
from apex.types import NS, BookSnapshot, Fill

BIDS = ((99, 30), (98, 50))
ASKS = ((103, 10), (104, 10))


def test_mid_price():
    assert f.mid_price(99, 103) == 101.0


def test_imbalance_uses_requested_depth():
    assert f.book_imbalance(BIDS, ASKS, depth=1) == pytest.approx((30 - 10) / 40)
    assert f.book_imbalance(BIDS, ASKS, depth=5) == pytest.approx((80 - 20) / 100)


@pytest.mark.parametrize("bids,asks,expected", [((), (), 0.0), (BIDS, (), 1.0), ((), ASKS, -1.0)])
def test_imbalance_with_missing_sides(bids, asks, expected):
    assert f.book_imbalance(bids, asks) == expected


def test_microprice_leans_towards_the_thin_side():
    # (99*10 + 103*30) / 40 = 102: heavy bids push the estimate up towards the ask.
    assert f.microprice(BIDS[0], ASKS[0]) == pytest.approx(102.0)


def test_realised_volatility_by_hand():
    # Changes 1, -2, 2 give mean square 3; over 1 s steps that is sqrt(3) per sqrt(s).
    assert f.realised_volatility([100, 101, 99, 101], 1.0) == pytest.approx(math.sqrt(3))
    assert f.realised_volatility([100, 101, 99, 101], 4.0) == pytest.approx(math.sqrt(3) / 2)
    assert f.realised_volatility([100], 1.0) == 0.0


def test_volatility_estimator_recovers_a_known_process():
    path = np.cumsum(np.random.default_rng(0).normal(scale=2.5, size=50_000))
    assert f.realised_volatility(path, 1.0) == pytest.approx(2.5, rel=0.02)


def test_signed_flow():
    assert f.signed_flow(30, 10) == pytest.approx(0.5)
    assert f.signed_flow(0, 0) == 0.0


def test_price_change_needs_history():
    assert f.price_change([1, 2, 4], 2) == 3.0
    assert f.price_change([1, 2, 4], 3) == 0.0


def make_observation(snapshot, **portfolio_kwargs):
    config = ApexConfig()
    perception = MarketPerception(config)
    perception.update(snapshot, (300, 100))
    portfolio = Portfolio(1_000_000.0, CostConfig(maker_fee=0, taker_fee=0))
    for fill in portfolio_kwargs.get("fills", ()):
        portfolio.apply(fill)
    return perception, perception.observe(2 * NS, 0.25, portfolio, 12.0, True, False)


def test_observation_fields():
    snapshot = BookSnapshot(1 * NS, BIDS, ASKS, 100)
    _, obs = make_observation(snapshot, fills=[Fill(0, 1, 1, 50, 100, True)])
    assert (obs.bid, obs.ask, obs.mid, obs.spread) == (99, 103, 101.0, 4.0)
    assert obs.flow_imbalance == pytest.approx(0.5)
    assert obs.trade_intensity == pytest.approx(40.0)  # 400 shares in a 10 s window
    assert obs.data_age_s == pytest.approx(1.0)
    assert obs.inventory == 50
    assert obs.unrealised == pytest.approx(50.0)
    assert obs.equity == pytest.approx(1_000_050.0)
    assert obs.available_capital == pytest.approx(1_000_050.0 - 50 * 101)


def test_mid_is_carried_forward_when_one_side_empties():
    perception = MarketPerception(ApexConfig())
    perception.update(BookSnapshot(1, BIDS, ASKS), (0, 0))
    perception.update(BookSnapshot(2, BIDS, ()), (0, 0))
    assert perception.mid == 101.0


def test_vector_is_bounded_finite_and_named():
    perception, obs = make_observation(BookSnapshot(1 * NS, BIDS, ASKS))
    vector = perception.vector(obs)
    assert vector.shape == (len(FEATURE_NAMES),) and vector.dtype == np.float32
    assert np.all(np.isfinite(vector)) and np.all(np.abs(vector) <= 5)
    named = dict(zip(FEATURE_NAMES, vector, strict=True))
    assert named["time_remaining"] == pytest.approx(0.75)
    assert (named["has_bid"], named["has_ask"]) == (1.0, 0.0)


def test_vector_is_finite_before_any_market_data():
    perception, obs = make_observation(None)
    assert math.isinf(obs.data_age_s)
    assert np.all(np.isfinite(perception.vector(obs)))
