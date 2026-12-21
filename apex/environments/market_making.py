from __future__ import annotations

from dataclasses import asdict
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from apex.config import ApexConfig, ScenarioConfig
from apex.environments.actions import ACTIONS, to_decision
from apex.environments.reward import RewardModel
from apex.perception.engine import FEATURE_NAMES
from apex.risk.engine import RiskState
from apex.simulator.session import TradingSession
from apex.twin.sampling import sample_training_scenario
from apex.twin.seeds import RANGES, Split


class MarketMakingEnv(gym.Env[np.ndarray, int]):
    """ABIDES market making as a Gymnasium task.

    Every reset draws a new market seed from ``split`` and, unless ``scenario`` is fixed, a
    new random training scenario.  An episode ends early only if the risk engine suspends
    trading, and is truncated at the trading horizon.
    """

    metadata = {"render_modes": []}  # noqa: RUF012 - declared this way by gym.Env

    def __init__(
        self, config: ApexConfig, scenario: ScenarioConfig | None = None, split: Split = "train"
    ) -> None:
        super().__init__()
        if split == "test":
            raise ValueError("the training environment must never see test seeds")
        self._config = config
        self._fixed_scenario = scenario
        self._block = RANGES[split]
        self._reward = RewardModel(config.reward, config.risk)
        self.session: TradingSession | None = None
        self.action_space = spaces.Discrete(len(ACTIONS))  # type: ignore[assignment]
        self.observation_space = spaces.Box(-5.0, 5.0, (len(FEATURE_NAMES),), np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        market_seed = int(self.np_random.integers(self._block.start, self._block.stop))
        scenario = self._fixed_scenario or sample_training_scenario(
            self.np_random, self._config.session.horizon_s
        )
        self._reward.reset()
        self.session = TradingSession(self._config, scenario, market_seed)
        return self._vector(), {"market_seed": market_seed, "scenario": scenario.name}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.session is None:
            raise RuntimeError("call reset() first")
        result = self.session.step(to_decision(int(action), self.session.observation))
        reward = self._reward(result)
        terminated = result.risk_state is RiskState.SUSPENDED
        truncated = result.done and not terminated
        info: dict[str, Any] = {"reward_terms": asdict(reward)}
        if terminated or truncated:
            info["session_pnl"] = result.observation.equity / 100 - self._config.session.initial_cash / 100
            info["suspended"] = terminated
        return self._vector(), float(reward.total), terminated, truncated, info

    def _vector(self) -> np.ndarray:
        assert self.session is not None
        return self.session.perception.vector(self.session.observation)
