"""ABIDES exchange with outages and a clean public trade tape."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from abides_core import Message
from abides_markets.agents import ExchangeAgent
from abides_markets.messages.orderbook import OrderExecutedMsg


@dataclass(frozen=True, slots=True)
class Trade:
    time_ns: int
    price: int
    quantity: int
    aggressor_side: int  # +1 buyer initiated, -1 seller initiated
    passive_agent: int
    aggressive_agent: int
    passive_order: int
    aggressive_order: int
    mid_before: float | None  # mid-price just before the incoming order was matched


class ApexExchangeAgent(ExchangeAgent):
    """Adds two things to the ABIDES exchange, leaving matching untouched.

    * **Outages.** During an outage every inbound message is held, and nothing is sent.
      On recovery the backlog is processed in arrival order.  Resting orders, including
      APEX's, stay in the book throughout.  Dropping messages instead would permanently
      stall ABIDES agents that wait for a reply before scheduling their next action.
    * **Trade tape.** ABIDES stores ``price=None`` for executions in ``OrderBook.history``,
      so prices are captured from the execution reports instead.
    """

    def __init__(self, *args, outages: Sequence[tuple[int, int]] = (), **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._outages = tuple(outages)
        self._held: list[tuple[int, Message]] = []
        self._pending_passive: OrderExecutedMsg | None = None
        self._mid_before: float | None = None
        self.trades: list[Trade] = []

    def outage_end(self, now: int) -> int | None:
        for start, end in self._outages:
            if start <= now < end:
                return end
        return None

    def mid(self) -> float | None:
        book = self.order_books[self.symbols[0]]
        if not book.bids or not book.asks:
            return None
        return (book.bids[0].price + book.asks[0].price) / 2

    def wakeup(self, current_time: int) -> None:
        if self._held and self.outage_end(current_time) is None:
            held, self._held = self._held, []
            for sender, message in held:
                self.receive_message(current_time, sender, message)
        super().wakeup(current_time)

    def receive_message(self, current_time: int, sender_id: int, message: Message) -> None:
        end = self.outage_end(current_time)
        if end is not None:
            if not self._held:
                self.set_wakeup(end)
            self._held.append((sender_id, message))
            return
        self._mid_before = self.mid()
        super().receive_message(current_time, sender_id, message)

    def send_message(self, recipient_id: int, message: Message) -> None:
        # OrderBook.execute_order always reports the passive order first, then the aggressor.
        if isinstance(message, OrderExecutedMsg):
            if self._pending_passive is None:
                self._pending_passive = message
            else:
                passive, aggressor = self._pending_passive.order, message.order
                self._pending_passive = None
                self.trades.append(
                    Trade(
                        time_ns=self.current_time,
                        price=int(aggressor.fill_price),
                        quantity=int(aggressor.quantity),
                        aggressor_side=1 if aggressor.side.is_bid() else -1,
                        passive_agent=passive.agent_id,
                        aggressive_agent=aggressor.agent_id,
                        passive_order=passive.order_id,
                        aggressive_order=aggressor.order_id,
                        mid_before=self._mid_before,
                    )
                )
        super().send_message(recipient_id, message)
