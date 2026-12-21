import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from apex.config import load_scenario
from apex.environments import MarketMakingEnv
from apex.environments.actions import ACTIONS, to_decision
from apex.simulator.session import TradingSession
from apex.twin.seeds import split_of
from tests.conftest import NORMAL, TEST_SEED, small_config


@pytest.fixture
def env():
    return MarketMakingEnv(small_config(session={"horizon_s": 40}), NORMAL)


def test_passes_the_gymnasium_checker(env):
    check_env(env, skip_render_check=True)


def test_episode_length_and_info(env):
    _, info = env.reset(seed=3)
    assert split_of(info["market_seed"]) == "train"
    steps, done = 0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(2)
        assert env.observation_space.contains(obs) and np.isfinite(reward)
        steps, done = steps + 1, terminated or truncated
    assert steps == 40 and truncated and "session_pnl" in info


def test_seeded_episodes_repeat(env):
    def rollout():
        env.reset(seed=8)
        return [env.step(i % len(ACTIONS))[1] for i in range(30)]

    assert rollout() == rollout()


def test_every_action_is_valid_at_the_exchange():
    session = TradingSession(small_config(), NORMAL, TEST_SEED)
    for step in range(3 * len(ACTIONS)):
        session.step(to_decision(step % len(ACTIONS), session.observation))
    assert not session.risk.violations["malformed_order"]
    assert not session.risk.violations["price_collar"]
    assert session.fills


def test_profit_terms_sum_to_the_equity_change(env):
    env.reset(seed=5)
    start = env.session.observation.equity
    total = 0.0
    for _ in range(40):
        *_, info = env.step(1)
        total += info["reward_terms"]["profit"]
    assert total * 100 == pytest.approx(env.session.observation.equity - start, abs=1e-6)


def test_named_scenarios_run():
    config = small_config()
    for name in ("price_crash", "exchange_outage"):
        assert TradingSession(config, load_scenario(name), TEST_SEED).observation.mid > 0
