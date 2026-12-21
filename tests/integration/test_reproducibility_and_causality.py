import numpy as np

from apex.config import PriceShock, ScenarioConfig, VolatilityRegime
from apex.controllers.rule_based import RuleBasedController
from apex.evaluation.runner import run_session
from apex.simulator.session import TradingSession
from apex.types import QuoteDecision
from tests.conftest import NORMAL, TEST_SEED, small_config


def run(scenario=NORMAL, seed=TEST_SEED, idle=False):
    config = small_config()
    session = TradingSession(config, scenario, seed)
    if idle:
        while not session.done:
            session.step(QuoteDecision.withdraw())
        return session
    return run_session(RuleBasedController(config.rule, config.risk), session)


def tape(session):
    return [(t.time_ns, t.price, t.quantity, t.passive_agent, t.aggressive_agent)
            for t in session.market.exchange.trades]  # fmt: skip


def test_same_seed_same_market_even_if_global_randomness_changes():
    np.random.seed(1)
    first = run()
    np.random.seed(999)
    np.random.random(1000)
    second = run()
    assert tape(first) == tape(second)
    assert first.records == second.records


def test_different_seeds_differ():
    assert tape(run()) != tape(run(seed=TEST_SEED + 1))


def test_reset_is_clean():
    """A session after an unrelated one is the same as a session on its own."""
    expected = run().records
    run(seed=TEST_SEED + 5)
    assert run().records == expected


def test_strategies_face_the_same_fundamental_path():
    active, idle = run(), run(idle=True)
    np.testing.assert_array_equal(active.market.oracle.path, idle.market.oracle.path)
    assert tape(active) != tape(idle)  # yet APEX's orders do change the market


def test_observations_do_not_depend_on_the_future():
    """Change the market after t=60 s: everything observed up to then must be identical."""
    shocked = ScenarioConfig(
        name="future",
        shocks=(PriceShock(start_s=60, duration_s=1, size=-400),),
        volatility=(VolatilityRegime(start_s=60, duration_s=60, multiplier=5),),
    )
    truth = {"fundamental", "true_mid"}  # simulator internals, recorded but never shown to agents

    def visible(session):
        return [{k: v for k, v in r.items() if k not in truth} for r in session.records]

    base, changed = visible(run()), visible(run(shocked))
    assert base[:61] == changed[:61]
    assert base[61:] != changed[61:]


def test_book_snapshot_is_never_from_the_future():
    session = TradingSession(small_config(), NORMAL, TEST_SEED)
    while not session.done:
        assert session.market.gateway.snapshot.as_of_ns < session.now_ns
        assert session.observation.data_age_s > 0
        session.step(QuoteDecision.withdraw())
