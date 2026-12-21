"""Pure market-microstructure calculations.  Each has a unit test with a hand-worked value."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from apex.types import Level


def mid_price(bid: float, ask: float) -> float:
    return (bid + ask) / 2


def book_imbalance(bids: Sequence[Level], asks: Sequence[Level], depth: int = 5) -> float:
    """(V_bid - V_ask) / (V_bid + V_ask) over the best ``depth`` levels, in [-1, 1]."""
    bid_volume = sum(q for _, q in bids[:depth])
    ask_volume = sum(q for _, q in asks[:depth])
    total = bid_volume + ask_volume
    return (bid_volume - ask_volume) / total if total else 0.0


def microprice(bid: Level, ask: Level) -> float:
    """Best quotes weighted by the *opposite* size, so it leans towards the thinner side."""
    total = bid[1] + ask[1]
    if total == 0:
        return mid_price(bid[0], ask[0])
    return (bid[0] * ask[1] + ask[0] * bid[1]) / total


def realised_volatility(mids: Sequence[float], dt_s: float) -> float:
    """Root mean squared mid-price change per square-root second (cents)."""
    if len(mids) < 2:
        return 0.0
    changes = np.diff(np.asarray(mids, dtype=float))
    return float(np.sqrt(np.mean(changes**2) / dt_s))


def signed_flow(buy_volume: float, sell_volume: float) -> float:
    """Net aggressor imbalance in [-1, 1]; positive when buyers initiate more volume."""
    total = buy_volume + sell_volume
    return (buy_volume - sell_volume) / total if total else 0.0


def price_change(mids: Sequence[float], lag: int) -> float:
    """Mid-price change over ``lag`` samples; zero until enough history exists."""
    return float(mids[-1] - mids[-1 - lag]) if len(mids) > lag else 0.0
