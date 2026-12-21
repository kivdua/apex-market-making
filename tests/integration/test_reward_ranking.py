"""The reward must rank policies as profit minus drawdown does, or PPO learns the wrong thing."""

import numpy as np

from apex.config import load_config, load_scenario
from apex.environments import MarketMakingEnv


def episode_rewards(policy, episodes=5):
    # Same seeds and scenario for every policy: a paired comparison without rare crashes, whose
    # size would swamp a handful of episodes.
    config = load_config().with_updates(session={"horizon_s": 400})
    env = MarketMakingEnv(config, load_scenario("normal"), split="calibration")
    totals = []
    for seed in range(episodes):
        env.reset(seed=seed)
        total, done = 0.0, False
        while not done:
            _, reward, terminated, truncated, _ = env.step(policy(env.session.portfolio.inventory))
            total += reward
            done = terminated or truncated
        totals.append(total)
    return float(np.mean(totals))


def test_careful_market_making_beats_idling_and_ignoring_inventory():
    def careful(q):
        if abs(q) > 40:
            return (7 if q > 120 else 5) if q > 0 else (6 if q < -120 else 4)
        return 2

    assert episode_rewards(lambda q: 0, 1) == 0.0
    score = episode_rewards(careful)
    assert score > 0
    assert score > episode_rewards(lambda q: 2)
