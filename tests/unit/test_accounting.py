import numpy as np
import pytest

from apex.config import CostConfig
from apex.portfolio import Portfolio
from apex.types import Fill


def fill(side, quantity, price, maker=True):
    return Fill(0, 1, side, quantity, price, maker)


def test_round_trip_profit_and_fees():
    p = Portfolio(10_000.0, CostConfig(maker_fee=0.1, taker_fee=0.5))
    p.apply(fill(+1, 10, 100))
    assert (p.inventory, p.average_cost) == (10, 100.0)
    p.apply(fill(-1, 10, 103, maker=False))
    assert p.inventory == 0 and p.average_cost == 0.0
    assert p.realised == pytest.approx(30.0)
    assert p.fees == pytest.approx(10 * 0.1 + 10 * 0.5)
    assert p.cash == pytest.approx(10_000 + 30 - 6)


def test_average_cost_and_partial_close():
    p = Portfolio(0.0, CostConfig(maker_fee=0, taker_fee=0))
    p.apply(fill(+1, 10, 100))
    p.apply(fill(+1, 30, 104))
    assert p.average_cost == pytest.approx(103.0)
    p.apply(fill(-1, 20, 105))
    assert p.realised == pytest.approx(40.0)
    assert p.average_cost == pytest.approx(103.0)
    assert p.unrealised(100.0) == pytest.approx(20 * -3.0)


def test_flip_through_zero_resets_cost():
    p = Portfolio(0.0, CostConfig(maker_fee=0, taker_fee=0))
    p.apply(fill(+1, 10, 100))
    p.apply(fill(-1, 25, 110))
    assert (p.inventory, p.average_cost) == (-15, 110.0)
    assert p.realised == pytest.approx(100.0)
    assert p.unrealised(108.0) == pytest.approx(30.0)


def test_equity_identity_over_random_fills():
    rng = np.random.default_rng(3)
    p = Portfolio(5_000.0, CostConfig())
    for _ in range(2_000):
        p.apply(fill(int(rng.choice([-1, 1])), int(rng.integers(1, 100)),
                     int(rng.integers(900, 1100)), bool(rng.integers(2))))  # fmt: skip
        assert p.equity(1000.0) == pytest.approx(
            p.initial_cash + p.realised + p.unrealised(1000.0) - p.fees, abs=1e-4
        )


@pytest.mark.parametrize("bad", [fill(0, 10, 100), fill(1, 0, 100), fill(1, -5, 100)])
def test_invalid_fills_are_rejected(bad):
    with pytest.raises(ValueError):
        Portfolio(0.0, CostConfig()).apply(bad)
