import math

import numpy as np
import pytest

from apex.config import ApexConfig, MPCConfig, RiskConfig
from apex.controllers.mpc import MarketMakingMPC, MPCController, Reference
from apex.types import QuoteDecision

CONFIG = MPCConfig(fill_intensity=36.7, fill_decay=0.38, adverse_selection=0.5, horizon=10)


@pytest.fixture(scope="module")
def mpc():
    return MarketMakingMPC(CONFIG, RiskConfig(max_inventory=300), 0.05, 0.3)


def first_offsets(mpc, solution):
    return mpc.offset(solution.bid_intensity[0]), mpc.offset(solution.ask_intensity[0])


def test_offset_and_intensity_are_inverse(mpc):
    for offset in (1.0, 3.3, 12.0):
        assert mpc.offset(mpc.intensity(offset)) == pytest.approx(offset)


def test_flat_inventory_gives_symmetric_quotes(mpc):
    bid, ask = first_offsets(mpc, mpc.solve(0, 2.0, 3.0))
    assert bid == pytest.approx(ask, abs=1e-3)


def test_risk_neutral_solution_matches_the_closed_form():
    """Without risk terms each quote maximises u(d(u) - c), so d* = 1/k + c."""
    config = CONFIG.model_copy(
        update={"risk_aversion": 0.0, "terminal_penalty": 0.0, "smoothing": 0.0, "min_half_spread": 0.1}
    )
    mpc = MarketMakingMPC(config, RiskConfig(max_inventory=300), 0.05, 0.3)
    bid, ask = first_offsets(mpc, mpc.solve(0, 2.0, 3.0))
    expected = 1 / 0.38 + 0.05 + 0.5
    assert bid == pytest.approx(expected, abs=1e-2)
    assert ask == pytest.approx(expected, abs=1e-2)


def test_quotes_lean_against_inventory(mpc):
    bid, ask = first_offsets(mpc, mpc.solve(150, 2.0, 3.0))
    assert ask < bid
    mirrored = first_offsets(mpc, mpc.solve(-150, 2.0, 3.0))
    assert mirrored == pytest.approx((ask, bid), abs=1e-2)


def test_volatility_makes_it_shed_inventory_faster(mpc):
    calm, wild = mpc.solve(150, 1.0, 3.0), mpc.solve(150, 8.0, 3.0)
    assert wild.inventory[2] < calm.inventory[2]


def test_positive_drift_raises_the_inventory_target(mpc):
    assert mpc.solve(0, 2.0, 3.0, drift=1.0).inventory[2] > mpc.solve(0, 2.0, 3.0).inventory[2] + 1


@pytest.mark.parametrize("inventory", [-300, -120, 0, 80, 250, 300])
@pytest.mark.parametrize("sigma", [0.5, 3.0, 15.0])
def test_solution_is_feasible(mpc, inventory, sigma):
    s = mpc.solve(inventory, sigma, 3.0)
    assert s.success
    tolerance = 1e-4
    for u in (s.bid_intensity, s.ask_intensity):
        assert np.all(u >= mpc.u_min - tolerance) and np.all(u <= mpc.u_max + tolerance)
    assert np.all(s.buy_rate <= CONFIG.max_reduce_rate + tolerance)
    dynamics = s.inventory[:-1] + CONFIG.dt_s * (s.bid_intensity - s.ask_intensity + s.buy_rate - s.sell_rate)
    np.testing.assert_allclose(s.inventory[1:], dynamics, atol=1e-3)
    assert np.all(np.abs(s.inventory[1:]) <= mpc.soft_limit + s.slack + 1e-2)


def test_aggressive_orders_never_add_inventory(mpc):
    assert np.all(mpc.solve(200, 10.0, 3.0).buy_rate < 1e-6)
    assert np.all(mpc.solve(-200, 10.0, 3.0).sell_rate < 1e-6)


def test_accumulating_side_closes_at_the_limit(mpc):
    assert mpc.solve(280, 2.0, 3.0).bid_intensity[0] == pytest.approx(mpc.u_min, rel=1e-3)
    assert mpc.solve(-280, 2.0, 3.0).ask_intensity[0] == pytest.approx(mpc.u_min, rel=1e-3)


def test_problem_stays_feasible_beyond_the_hard_limit(mpc):
    s = mpc.solve(600, 5.0, 3.0)
    assert s.success and s.inventory[-1] < 600


def test_optimum_beats_random_feasible_controls(mpc):
    """Independent re-implementation of the objective: no random plan may score higher."""
    c, inventory, sigma, spread = CONFIG, 100.0, 3.0, 3.0
    rng = np.random.default_rng(1)

    def value(ub, ua, ms):
        q, total = inventory, 0.0
        for k in range(c.horizon):
            income = sum(
                u * (math.log(c.fill_intensity / u) / c.fill_decay - 0.05 - c.adverse_selection)
                for u in (ub[k], ua[k])
            )
            q += c.dt_s * (ub[k] - ua[k] - ms[k])
            slack = max(0.0, abs(q) - mpc.soft_limit)
            total += c.dt_s * (income - (spread / 2 + 0.3) * ms[k]
                               - c.risk_aversion / 2 * sigma**2 * q**2 - c.slack_penalty * slack)  # fmt: skip
        rough = c.smoothing * (np.sum(np.diff(ub) ** 2) + np.sum(np.diff(ua) ** 2))
        return total - c.terminal_penalty * q**2 - rough

    best = mpc.solve(inventory, sigma, spread)
    achieved = value(best.bid_intensity, best.ask_intensity, best.sell_rate)
    assert achieved == pytest.approx(best.objective, rel=1e-3)
    for _ in range(3_000):
        scale = rng.choice([0.02, 0.2, 2.0])
        ub = np.clip(best.bid_intensity + rng.normal(size=c.horizon) * scale, mpc.u_min, mpc.u_max)
        ua = np.clip(best.ask_intensity + rng.normal(size=c.horizon) * scale, mpc.u_min, mpc.u_max)
        ms = np.clip(best.sell_rate + rng.normal(size=c.horizon) * scale, 0, c.max_reduce_rate)
        assert value(ub, ua, ms) <= achieved + 1e-3


def test_reference_pulls_the_first_stage(mpc):
    free = mpc.solve(0, 2.0, 3.0)
    target = Reference(mpc.intensity(2.0), mpc.intensity(8.0), 0.0, 1e4)
    bid, ask = first_offsets(mpc, mpc.solve(0, 2.0, 3.0, reference=target))
    assert bid == pytest.approx(2.0, abs=0.1) and ask > 6.0
    ignored = mpc.solve(0, 2.0, 3.0, reference=Reference(1, 1, 0, 0.0))
    np.testing.assert_allclose(ignored.bid_intensity, free.bid_intensity, rtol=1e-3)


def test_constraints_outrank_the_reference(mpc):
    eager = Reference(mpc.u_max, mpc.u_min, 0.0, 1e4)
    assert mpc.solve(290, 2.0, 3.0, reference=eager).bid_intensity[0] == pytest.approx(mpc.u_min, rel=1e-3)


def test_solver_failure_withdraws_quotes(monkeypatch):
    c = ApexConfig()
    controller = MPCController(c.mpc, c.risk, c.session, 0.05, 0.3)
    failed = controller.mpc.solve(0, 2.0, 3.0)
    failed = type(failed)(**{**failed.__dict__, "success": False})
    decision = controller.to_decision(None, failed, "x")
    assert decision == QuoteDecision.withdraw("solver_failure")
