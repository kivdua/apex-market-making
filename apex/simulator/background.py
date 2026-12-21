"""Background participants that ABIDES-JPMC does not provide.

Reused from ABIDES unchanged: NoiseAgent, MomentumAgent.
Extended: ValueAgent (order size and price respond to mispricing) and
AdaptiveMarketMakerAgent (it can leave the market in a stress window).
New: zero-intelligence, mean-reversion and forced-liquidation agents.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from abides_core import Message
from abides_markets.agents import AdaptiveMarketMakerAgent, TradingAgent, ValueAgent
from abides_markets.messages.query import QuerySpreadResponseMsg
from abides_markets.orders import Side

NS = 1_000_000_000


class OrderSizeModel:
    """The ABIDES order-size mixture, sampled with NumPy.

    Upstream uses ``pomegranate==0.14.5``, which has no wheels for Python 3.10 or later.
    The weights and parameters below are copied from
    ``abides_markets/models/order_size_model.py``: a log-normal(2.9, 1.2) component and
    near-point masses at 100, 200, ..., 1000 shares.
    """

    WEIGHTS = np.array(
        [0.2, 0.7, 0.06, 0.004, 0.0329, 0.001, 0.0006, 0.0004, 0.0005, 0.0003, 0.0003]
    )

    def __init__(self, scale: float = 1.0) -> None:
        self._scale = scale
        self._cumulative = np.cumsum(self.WEIGHTS / self.WEIGHTS.sum())

    def sample(self, random_state: np.random.RandomState) -> int:
        component = int(np.searchsorted(self._cumulative, random_state.random_sample(), "right"))
        component = min(component, len(self.WEIGHTS) - 1)
        if component == 0:
            raw = random_state.lognormal(2.9, 1.2)
        else:
            raw = random_state.normal(100.0 * component, 0.15)
        return max(1, round(raw * self._scale))


class _PollingAgent(TradingAgent):
    """Wakes as a Poisson process, asks for the spread, then acts on the reply."""

    def __init__(
        self, *, id: int, symbol: str, mean_period_s: float,
        random_state: np.random.RandomState, name: str, type: str,
    ) -> None:  # fmt: skip
        super().__init__(id, name, type, random_state, starting_cash=10_000_000)
        self.symbol = symbol
        self._mean_period_ns = mean_period_s * NS
        self._awaiting = False

    def get_wake_frequency(self) -> int:
        return 1 + int(self.random_state.exponential(self._mean_period_ns))

    def wakeup(self, current_time: int) -> None:
        if not super().wakeup(current_time):
            return
        self.set_wakeup(current_time + self.get_wake_frequency())
        self.get_current_spread(self.symbol)
        self._awaiting = True

    def receive_message(self, current_time: int, sender_id: int, message: Message) -> None:
        super().receive_message(current_time, sender_id, message)
        if self._awaiting and isinstance(message, QuerySpreadResponseMsg) and not self.mkt_closed:
            self._awaiting = False
            bid, _, ask, _ = self.get_known_bid_ask(self.symbol)
            self.act(current_time, bid, ask)

    def act(self, now: int, bid: int | None, ask: int | None) -> None:
        raise NotImplementedError


class ZeroIntelligenceAgent(_PollingAgent):
    """Budget-free zero-intelligence trader (after Farmer, Patelli and Zovko, 2005).

    Side is a coin flip.  With probability ``market_prob`` the order crosses the spread,
    otherwise it rests behind the opposite quote at a minimum distance plus an exponential draw.
    It uses no view on value, which is what makes it "zero intelligence".
    """

    def __init__(
        self, *, sizes: OrderSizeModel, min_offset: int, offset_mean: float, market_prob: float,
        reference_price: int, withdrawals: Sequence[tuple[int, int, float]] = (), **kwargs,
    ) -> None:  # fmt: skip
        super().__init__(type="ZeroIntelligenceAgent", **kwargs)
        self._sizes = sizes
        self._min_offset = min_offset
        self._offset_mean = offset_mean
        self._market_prob = market_prob
        self._last_mid = float(reference_price)
        self._withdrawals = tuple(withdrawals)

    def act(self, now: int, bid: int | None, ask: int | None) -> None:
        # Draw everything first so the stream of random numbers does not depend on state.
        buy = self.random_state.random_sample() < 0.5
        cross = self.random_state.random_sample() < self._market_prob
        offset = max(1, self._min_offset) + int(self.random_state.exponential(self._offset_mean))
        participate = self.random_state.random_sample()
        size = self._sizes.sample(self.random_state)

        self.cancel_all_orders()
        if bid and ask:
            self._last_mid = (bid + ask) / 2
        for start, end, share in self._withdrawals:
            if start <= now < end and participate > share:
                return
        if buy:
            reference = ask if ask else int(np.ceil(self._last_mid)) + 1
            price = reference if cross else reference - offset
        else:
            reference = bid if bid else int(np.floor(self._last_mid)) - 1
            price = reference if cross else reference + offset
        self.place_limit_order(self.symbol, size, Side.BID if buy else Side.ASK, max(1, price))


class InformedValueAgent(ValueAgent):
    """ABIDES' value agent, made to trade harder when the price is further from value.

    Upstream sends one ordinary-sized order at the touch whatever the mispricing.  Prices
    then take many minutes to absorb news: a 500-tick drop in value moved the mid by only
    13 ticks in 15 s, so "crash" and "volatility" scenarios stressed nothing.  Here the
    belief update is still ABIDES' own.  Only the order changes:

    * mispricing within ``urgency_ticks``: one ordinary order at the touch, as upstream;
    * beyond it: size grows in proportion (capped), and the order may walk the book to
      within ``urgency_ticks`` of the agent's own valuation.
    """

    MAX_SCALE = 20.0

    def __init__(self, *args, urgency_ticks: float, **kwargs) -> None:
        self.state: str = "AWAITING_WAKEUP"
        super().__init__(*args, **kwargs)
        self._urgency = urgency_ticks

    def wakeup(self, current_time: int) -> None:
        super().wakeup(current_time)
        # Upstream asks for the spread only when `type(self) == ValueAgent`.
        if self.state == "ACTIVE":
            self.get_current_spread(self.symbol)
            self.state = "AWAITING_SPREAD"

    def placeOrder(self) -> None:
        value = self.updateEstimates()
        size = self.order_size_model.sample(random_state=self.random_state)
        bid, _, ask, _ = self.get_known_bid_ask(self.symbol)
        if not bid or not ask:
            buy = bool(self.random_state.randint(0, 2))
            self.place_limit_order(self.symbol, size, Side.BID if buy else Side.ASK, value)
            return
        gap = value - (bid + ask) / 2
        excess = max(0.0, abs(gap) - self._urgency)
        size = round(size * min(self.MAX_SCALE, 1.0 + excess / self._urgency))
        if gap >= 0:
            price = max(ask, int(value - self._urgency))
            self.place_limit_order(self.symbol, size, Side.BID, price)
        else:
            price = min(bid, int(value + self._urgency))
            self.place_limit_order(self.symbol, size, Side.ASK, max(1, price))


class MeanReversionAgent(_PollingAgent):
    """Trades against deviations of the mid-price from its own slow moving average."""

    def __init__(
        self, *, sizes: OrderSizeModel, threshold: float, smoothing: float = 0.1, **kwargs
    ) -> None:
        super().__init__(type="MeanReversionAgent", **kwargs)
        self._sizes = sizes
        self._threshold = threshold
        self._smoothing = smoothing
        self._average: float | None = None

    def act(self, now: int, bid: int | None, ask: int | None) -> None:
        size = self._sizes.sample(self.random_state)
        if not bid or not ask:
            return
        mid = (bid + ask) / 2
        if self._average is None:
            self._average = mid
        deviation = mid - self._average
        self._average += self._smoothing * deviation
        self.cancel_all_orders()
        if deviation > self._threshold:
            self.place_limit_order(self.symbol, size, Side.ASK, bid)
        elif deviation < -self._threshold:
            self.place_limit_order(self.symbol, size, Side.BID, ask)


class CompetingMarketMaker(AdaptiveMarketMakerAgent):
    """ABIDES' adaptive market maker, able to pull its quotes during a withdrawal window."""

    def __init__(self, *args, withdrawals: Sequence[tuple[int, int]] = (), **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._withdrawals = tuple(withdrawals)

    def place_orders(self, mid: int) -> None:
        # The base class has already cancelled resting quotes at the start of this cycle.
        if any(start <= self.current_time < end for start, end in self._withdrawals):
            return
        super().place_orders(mid)


class LiquidationAgent(TradingAgent):
    """Executes a fixed quantity with evenly spaced marketable orders (a forced seller)."""

    def __init__(
        self, *, id: int, symbol: str, shares: int, sell: bool, start_ns: int, end_ns: int,
        random_state: np.random.RandomState, child_period_s: float = 1.0,
    ) -> None:  # fmt: skip
        super().__init__(id, f"Liquidation_{id}", "LiquidationAgent", random_state, 10_000_000)
        self.symbol = symbol
        self._sell = sell
        self._start_ns = start_ns
        self._period_ns = int(child_period_s * NS)
        children = max(1, int((end_ns - start_ns) // self._period_ns))
        self._schedule = [shares // children] * children
        self._schedule[-1] += shares - sum(self._schedule)

    def get_wake_frequency(self) -> int:
        return max(1, self._start_ns - int(self.mkt_open))

    def wakeup(self, current_time: int) -> None:
        if not super().wakeup(current_time) or not self._schedule:
            return
        quantity = self._schedule.pop(0)
        if quantity > 0:
            self.place_market_order(self.symbol, quantity, Side.ASK if self._sell else Side.BID)
        if self._schedule:
            self.set_wakeup(current_time + self._period_ns)
