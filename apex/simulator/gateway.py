"""APEX's only connection to the exchange: an ABIDES trading agent without a strategy."""

from __future__ import annotations

import warnings
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np
from abides_core import Message
from abides_markets.agents import TradingAgent
from abides_markets.messages.marketdata import L2DataMsg, L2SubReqMsg
from abides_markets.messages.orderbook import (
    OrderAcceptedMsg,
    OrderCancelledMsg,
    OrderExecutedMsg,
)
from abides_markets.messages.query import (
    QuerySpreadResponseMsg,
    QueryTransactedVolResponseMsg,
)
from abides_markets.orders import LimitOrder, Side

from apex.risk.engine import ApprovedOrder, RiskEngine
from apex.types import BUY, SELL, BookSnapshot, Fill, WorkingOrder


class ApexGatewayAgent(TradingAgent):
    """Translates between APEX and ABIDES messages, and pauses the kernel at decisions.

    ``Kernel.runner`` returns control when a ``wakeup`` returns something other than
    ``None``.  That is the hook ABIDES-Gym uses.  Using it directly avoids that package's
    pins on the retired ``gym==0.18`` and ``ray==1.7``.

    Market data arrives two ways: an unthrottled L2 subscription, and a depth query sent
    every interval.  The query doubles as a heartbeat, so a quiet market can be told apart
    from a dead connection.  The subscription must be unthrottled (``freq=0``) because
    ABIDES only refreshes ``last_update_ts`` on cancellations, so throttled subscriptions
    can miss trades.
    """

    def __init__(
        self,
        *,
        id: int,
        symbol: str,
        risk: RiskEngine,
        trading_start_ns: int,
        interval_ns: int,
        depth: int,
        flow_window_s: int,
        random_state: np.random.RandomState,
        on_tick: Callable[[int], None],
    ) -> None:
        super().__init__(id, "APEX", "ApexGatewayAgent", random_state, starting_cash=0)
        self.symbol = symbol
        self._risk = risk
        self._trading_start_ns = trading_start_ns
        self._interval_ns = interval_ns
        self._depth = depth
        self._flow_window = f"{flow_window_s}s"
        self._on_tick = on_tick
        self._query_times: deque[int] = deque()
        self._subscribed = False

        self.snapshot: BookSnapshot | None = None
        self.flow: tuple[int, int] = (0, 0)  # (buyer, seller) initiated shares in the window
        self.last_contact_ns: int | None = None
        self.working: dict[int, WorkingOrder] = {}
        self.fills: list[Fill] = []
        self.cancel_acks = 0
        self.round_trips_ns: list[int] = []

    # -- outbound -----------------------------------------------------------------------
    def submit(self, approved: ApprovedOrder) -> int:
        """Send an order.  Raises ``RiskBypassError`` unless the risk engine issued it."""
        self._risk.redeem(approved)
        request = approved.request
        order = self.create_limit_order(
            self.symbol, request.quantity,
            Side.BID if request.side == BUY else Side.ASK, request.price,
        )  # fmt: skip
        self.working[order.order_id] = WorkingOrder(
            order.order_id, request.side, request.price, request.quantity,
            int(self.kernel.current_time), request.purpose,
        )  # fmt: skip
        self.place_multiple_orders([order])
        return order.order_id

    def cancel(self, order_id: int) -> bool:
        working = self.working.get(order_id)
        order = self.orders.get(order_id)
        if working is None or working.cancel_requested or not isinstance(order, LimitOrder):
            return False
        working.cancel_requested = True
        self.cancel_order(order)
        return True

    # -- kernel callbacks ---------------------------------------------------------------
    def get_wake_frequency(self) -> int:
        return 1

    def wakeup(self, current_time: int) -> dict[str, Any] | None:
        if not super().wakeup(current_time):
            return None
        if not self._subscribed:
            self._subscribed = True
            self.request_data_subscription(
                L2SubReqMsg(symbol=self.symbol, freq=0, depth=self._depth)
            )
        self._query_times.append(current_time)
        self.get_current_spread(self.symbol, depth=self._depth)
        self.get_transacted_volume(self.symbol, lookback_period=self._flow_window)

        # Ticks sit on a fixed grid that includes the trading start exactly.
        steps = (current_time - self._trading_start_ns) // self._interval_ns + 1
        self.set_wakeup(self._trading_start_ns + steps * self._interval_ns)
        on_grid = (current_time - self._trading_start_ns) % self._interval_ns == 0
        if on_grid:
            self._on_tick(current_time)
        return {"time_ns": current_time} if on_grid and current_time >= self._trading_start_ns else None

    def receive_message(self, current_time: int, sender_id: int, message: Message) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            super().receive_message(current_time, sender_id, message)
        self.last_contact_ns = current_time
        if isinstance(message, L2DataMsg):
            self._update_snapshot(message.exchange_ts, message.bids, message.asks, message.last_transaction)
        elif isinstance(message, QuerySpreadResponseMsg):
            # The reply carries no timestamp.  The book it shows is at least as recent as
            # the request, so the request time is a safe (conservative) as-of time.
            asked = self._query_times.popleft()
            self._update_snapshot(asked, message.bids, message.asks, message.last_trade)
        elif isinstance(message, QueryTransactedVolResponseMsg):
            self.flow = (int(message.bid_volume), int(message.ask_volume))
        elif isinstance(message, OrderAcceptedMsg):
            self._acknowledge(message.order.order_id, current_time)
        elif isinstance(message, OrderExecutedMsg):
            self._record_fill(message.order, current_time)
        elif isinstance(message, OrderCancelledMsg):
            self.cancel_acks += 1
            self.working.pop(message.order.order_id, None)

    # -- helpers ------------------------------------------------------------------------
    def _update_snapshot(self, as_of: int, bids: list, asks: list, last_trade: int | None) -> None:
        if self.snapshot is not None and as_of < self.snapshot.as_of_ns:
            return
        self.snapshot = BookSnapshot(
            int(as_of),
            tuple((int(p), int(q)) for p, q in bids),
            tuple((int(p), int(q)) for p, q in asks),
            last_trade,
        )

    def _acknowledge(self, order_id: int, now: int) -> None:
        working = self.working.get(order_id)
        if working is not None and not working.accepted:
            working.accepted = True
            self.round_trips_ns.append(now - working.placed_ns)

    def _record_fill(self, order: LimitOrder, now: int) -> None:
        working = self.working.get(order.order_id)
        # Per-connection FIFO delivery means an execution seen before the acceptance can
        # only come from the order matching on arrival, i.e. taking liquidity.
        maker = working is not None and working.accepted
        if working is not None:
            if not working.accepted and working.remaining == order.quantity:
                self.round_trips_ns.append(now - working.placed_ns)
            working.remaining -= order.quantity
            if working.remaining <= 0:
                del self.working[order.order_id]
        self.fills.append(
            Fill(
                now, order.order_id, BUY if order.side.is_bid() else SELL,
                int(order.quantity), int(order.fill_price), maker,
            )
        )  # fmt: skip
