"""Stateful perception: turns gateway snapshots into an :class:`Observation`.

The only inputs are messages already delivered to the gateway, so an observation cannot
contain information from after the decision time.  ``tests/integration/test_causality.py``
checks this by changing the future of a simulation and comparing earlier observations.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from apex.config import ApexConfig
from apex.perception import features as f
from apex.portfolio.accounting import Portfolio
from apex.types import NS, BookSnapshot

VOL_WINDOW = 60
FLOW_WINDOW_S = 10


@dataclass(frozen=True, slots=True)
class Observation:
    time_ns: int
    elapsed: float  # fraction of the trading horizon used
    bid: int | None
    ask: int | None
    mid: float
    spread: float
    imbalance: float
    microprice: float
    volatility: float  # cents per sqrt(second)
    change_1: float
    change_5: float
    change_30: float
    flow_imbalance: float
    trade_intensity: float  # shares per second
    data_age_s: float
    inventory: int
    inventory_fraction: float
    average_cost: float
    cash: float
    equity: float
    unrealised: float
    available_capital: float
    drawdown: float
    has_bid: bool
    has_ask: bool

    def to_dict(self) -> dict[str, float | int | bool | None]:
        return asdict(self)


FEATURE_NAMES = (
    "spread", "imbalance", "microprice_offset", "volatility", "return_1", "return_5",
    "return_30", "flow_imbalance", "trade_intensity", "data_age", "inventory",
    "unrealised_pnl", "drawdown", "available_capital", "time_remaining", "has_bid", "has_ask",
)  # fmt: skip


class MarketPerception:
    def __init__(self, config: ApexConfig) -> None:
        self._config = config
        self._dt = config.session.decision_interval_s
        self._mids: deque[float] = deque(maxlen=max(VOL_WINDOW, 30) + 1)
        self._mid = float(config.market.initial_price)
        self._spread = 1.0
        self._snapshot: BookSnapshot | None = None
        self._flow = (0, 0)

    @property
    def mid(self) -> float:
        """Latest known mid-price; keeps its last value while one side is empty."""
        return self._mid

    @property
    def snapshot(self) -> BookSnapshot | None:
        return self._snapshot

    def update(self, snapshot: BookSnapshot | None, flow: tuple[int, int]) -> None:
        """Ingest the state known at one tick.  Call exactly once per decision interval."""
        self._snapshot = snapshot
        self._flow = flow
        if snapshot is not None and snapshot.bids and snapshot.asks:
            self._mid = f.mid_price(snapshot.bids[0][0], snapshot.asks[0][0])
            self._spread = float(snapshot.asks[0][0] - snapshot.bids[0][0])
        self._mids.append(self._mid)

    def data_age_s(self, now_ns: int) -> float:
        return math.inf if self._snapshot is None else (now_ns - self._snapshot.as_of_ns) / NS

    def observe(
        self, now_ns: int, elapsed: float, portfolio: Portfolio, drawdown: float,
        has_bid: bool, has_ask: bool,
    ) -> Observation:  # fmt: skip
        snapshot = self._snapshot
        bids = snapshot.bids if snapshot else ()
        asks = snapshot.asks if snapshot else ()
        two_sided = bool(bids and asks)
        equity = portfolio.equity(self._mid)
        mids = list(self._mids)
        return Observation(
            time_ns=now_ns,
            elapsed=elapsed,
            bid=bids[0][0] if bids else None,
            ask=asks[0][0] if asks else None,
            mid=self._mid,
            spread=self._spread,
            imbalance=f.book_imbalance(bids, asks),
            microprice=f.microprice(bids[0], asks[0]) if two_sided else self._mid,
            volatility=f.realised_volatility(mids, self._dt),
            change_1=f.price_change(mids, 1),
            change_5=f.price_change(mids, 5),
            change_30=f.price_change(mids, 30),
            flow_imbalance=f.signed_flow(*self._flow),
            trade_intensity=sum(self._flow) / FLOW_WINDOW_S,
            data_age_s=self.data_age_s(now_ns),
            inventory=portfolio.inventory,
            inventory_fraction=portfolio.inventory / self._config.risk.max_inventory,
            average_cost=portfolio.average_cost,
            cash=portfolio.cash,
            equity=equity,
            unrealised=portfolio.unrealised(self._mid),
            available_capital=equity - abs(portfolio.inventory) * self._mid,
            drawdown=drawdown,
            has_bid=has_bid,
            has_ask=has_ask,
        )

    def vector(self, obs: Observation) -> np.ndarray:
        """Dimensionless features for the neural policy, clipped to [-5, 5]."""
        risk = self._config.risk
        scale = max(obs.volatility, 0.5) * math.sqrt(self._dt)
        half_spread = max(obs.spread / 2, 0.5)
        values = (
            obs.spread / 10.0,
            obs.imbalance,
            (obs.microprice - obs.mid) / half_spread,
            obs.volatility / 3.0,
            obs.change_1 / scale,
            obs.change_5 / (scale * math.sqrt(5)),
            obs.change_30 / (scale * math.sqrt(30)),
            obs.flow_imbalance,
            math.log1p(obs.trade_intensity) / 5.0,
            min(obs.data_age_s, 1e6) / risk.max_data_age_s,
            obs.inventory_fraction,
            obs.unrealised / risk.max_drawdown,
            obs.drawdown / risk.max_drawdown,
            obs.available_capital / self._config.session.initial_cash,
            1.0 - obs.elapsed,
            float(obs.has_bid),
            float(obs.has_ask),
        )
        return np.clip(np.asarray(values, dtype=np.float32), -5.0, 5.0)
