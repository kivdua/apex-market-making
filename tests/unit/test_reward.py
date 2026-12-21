from types import SimpleNamespace

import pytest

from apex.config import RewardConfig, RiskConfig
from apex.environments.reward import RewardModel
from apex.risk import RiskState
from apex.types import Fill

CONFIG = RewardConfig(inventory_penalty=0.1, speculation_damping=0.5, adverse_selection_penalty=0.25,
                      adverse_selection_horizon=2, cancel_penalty=0.01, free_cancels_per_step=1,
                      suspension_penalty=10, scale=100)  # fmt: skip


def step(equity=0.0, move=0.0, before=0, after=0, mid=1000.0, fills=(), cancels=0, state=RiskState.NORMAL):
    return SimpleNamespace(
        observation=SimpleNamespace(mid=mid, inventory=after), fills=fills, equity_change=equity,
        mid_change=move, inventory_before=before, cancels=cancels, risk_state=state, done=False,
    )  # fmt: skip


@pytest.fixture
def model():
    return RewardModel(CONFIG, RiskConfig(max_inventory=300))


def test_flat_and_idle_earns_nothing(model):
    assert model(step()).total == 0.0


def test_spread_income_is_rewarded_in_full(model):
    assert model(step(equity=50)).total == pytest.approx(0.5)


def test_speculative_gains_are_damped_but_losses_are_not(model):
    gain = model(step(equity=200, move=2, before=100))
    loss = model(step(equity=-200, move=-2, before=100))
    assert gain.total == pytest.approx(1.0)  # half of the 2.0 inventory gain removed
    assert loss.total == pytest.approx(-2.0)


def test_holding_a_position_has_negative_expected_reward(model):
    """With a fair price, carrying inventory must not pay.  This blocks reward by gambling."""
    total = sum(model(step(equity=s * 200, move=s * 2, before=100, after=100)).total for s in (1, -1))
    assert total < 0


def test_inventory_penalty_is_quadratic(model):
    assert model(step(after=300)).inventory == pytest.approx(-0.1)
    assert model(step(after=-150)).inventory == pytest.approx(-0.025)


def test_adverse_selection_is_settled_after_the_horizon(model):
    bought = Fill(0, 1, +1, 50, 999, True)
    assert model(step(mid=1000, fills=(bought,))).adverse_selection == 0
    assert model(step(mid=990)).adverse_selection == 0
    settled = model(step(mid=996))  # the mid fell 4 ticks after we bought 50 shares
    assert settled.adverse_selection == pytest.approx(-0.25 * 4 * 50 / 100)
    assert model(step(mid=900)).adverse_selection == 0  # charged once only


def test_favourable_markouts_are_not_a_bonus(model):
    model(step(mid=1000, fills=(Fill(0, 1, +1, 50, 999, True),)))
    model(step(mid=1000))
    assert model(step(mid=1010)).adverse_selection == 0


def test_excess_cancellation(model):
    assert model(step(cancels=1)).cancellation == 0
    assert model(step(cancels=3)).cancellation == pytest.approx(-0.02)


def test_crash_losses_are_felt_in_full(model):
    result = model(step(equity=-120_000, state=RiskState.SUSPENDED))
    assert result.total == pytest.approx(-1200 - 10)
