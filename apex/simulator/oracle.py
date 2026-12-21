"""Fundamental value process shared by value agents.

ABIDES' ``SparseMeanRevertingOracle`` samples the path lazily, at whatever times agents
happen to look, and draws shock times from the *global* NumPy generator.  Two strategies
run on the same seed would then see different fundamentals.  APEX needs paired
comparisons, so this oracle draws the whole path up front on a fixed grid from its own
generator.  Lookups return the latest grid value at or before the query time, never a
later one.
"""

from __future__ import annotations

import numpy as np
from abides_markets.oracles import Oracle

from apex.config import MarketConfig, ScenarioConfig

NS = 1_000_000_000


class GridOracle(Oracle):
    def __init__(
        self,
        market: MarketConfig,
        scenario: ScenarioConfig,
        mkt_open: int,
        trading_start: int,
        mkt_close: int,
        random_state: np.random.RandomState,
    ) -> None:
        self.mkt_open = mkt_open
        self.initial_price = market.initial_price
        self.step_ns = market.fundamental_grid_ms * 1_000_000
        dt = self.step_ns / NS
        n = int((mkt_close - mkt_open) // self.step_ns) + 2
        seconds = np.arange(n) * dt - (trading_start - mkt_open) / NS  # trading time

        vol = np.full(n, market.fundamental_vol)
        for regime in scenario.volatility:
            vol[(seconds >= regime.start_s) & (seconds < regime.end_s)] *= regime.multiplier
        shift = np.zeros(n)
        for shock in scenario.shocks:
            ramp = np.clip((seconds - shock.start_s) / shock.duration_s, 0.0, 1.0)
            shift += shock.size * ramp

        decay = np.exp(-market.fundamental_reversion * dt)
        noise = random_state.normal(size=n) * vol * np.sqrt(dt)
        deviation = np.zeros(n)
        for i in range(1, n):
            deviation[i] = deviation[i - 1] * decay + noise[i]
        # A shock is a permanent repricing, so it is added outside the mean-reverting part.
        self.path = np.maximum(1, np.rint(self.initial_price + deviation + shift)).astype(np.int64)

    def value_at(self, time_ns: int) -> int:
        index = int((time_ns - self.mkt_open) // self.step_ns)
        return int(self.path[min(max(index, 0), len(self.path) - 1)])

    # -- ABIDES interface -------------------------------------------------------------
    def get_daily_open_price(self, symbol: str, mkt_open: int, cents: bool = True) -> int:
        return self.initial_price

    def observe_price(
        self,
        symbol: str,
        current_time: int,
        random_state: np.random.RandomState,
        sigma_n: float = 1000,
    ) -> int:
        """Noisy observation; ``sigma_n`` is a variance, following ABIDES."""
        value = self.value_at(current_time)
        if sigma_n == 0:
            return value
        return round(random_state.normal(loc=value, scale=np.sqrt(sigma_n)))
