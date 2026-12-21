"""Randomised training scenarios.

Training covers the same *kinds* of event as the evaluation scenarios, at random times
and strictly milder sizes.  The named evaluation scenarios therefore lie outside the
training distribution, and ``tests/unit/test_twin.py`` asserts it.
"""

from __future__ import annotations

import numpy as np

from apex.config import (
    ExchangeOutage,
    LatencySpike,
    LiquidityWithdrawal,
    PriceShock,
    ScenarioConfig,
    VolatilityRegime,
)

MAX_SHOCK = 300.0
MAX_VOL_MULTIPLIER = 2.5
MAX_LATENCY_MS = 200.0
MAX_OUTAGE_S = 20.0
MIN_ZI_PARTICIPATION = 0.4


def sample_training_scenario(rng: np.random.Generator, horizon_s: float) -> ScenarioConfig:
    kind = rng.choice(
        ["normal", "shock", "volatility", "liquidity", "latency", "outage"],
        p=[0.4, 0.15, 0.15, 0.1, 0.1, 0.1],
    )
    start = float(rng.uniform(0.1, 0.6) * horizon_s)
    length = float(rng.uniform(0.15, 0.35) * horizon_s)
    overrides = {"fundamental_vol": float(rng.uniform(2.0, 6.0))}
    events: dict = {}
    if kind == "shock":
        size = float(rng.uniform(100, MAX_SHOCK) * rng.choice([-1, 1]))
        events["shocks"] = (
            PriceShock(start_s=start, duration_s=float(rng.uniform(5, 30)), size=size,
                       liquidation_shares=int(rng.integers(0, 2000))),
        )  # fmt: skip
    elif kind == "volatility":
        multiplier = float(rng.uniform(1.5, MAX_VOL_MULTIPLIER))
        events["volatility"] = (
            VolatilityRegime(start_s=start, duration_s=length, multiplier=multiplier),
        )
    elif kind == "liquidity":
        share = float(rng.uniform(MIN_ZI_PARTICIPATION, 0.8))
        events["liquidity"] = (
            LiquidityWithdrawal(start_s=start, duration_s=length, zi_participation=share),
        )
    elif kind == "latency":
        extra = float(rng.uniform(20, MAX_LATENCY_MS))
        events["latency"] = (
            LatencySpike(start_s=start, duration_s=length, agent_extra_ms=extra),
        )
    elif kind == "outage":
        duration = float(rng.uniform(5, MAX_OUTAGE_S))
        events["outages"] = (ExchangeOutage(start_s=start, duration_s=duration),)
    return ScenarioConfig(name=f"train_{kind}", split="train", market_overrides=overrides, **events)
