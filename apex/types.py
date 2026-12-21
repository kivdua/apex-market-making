"""Plain data exchanged between components.  Side is +1 for buy and -1 for sell."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

BUY, SELL = 1, -1
NS = 1_000_000_000

Level = tuple[int, int]  # (price, quantity)


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    """Order book as known to the agent.  ``as_of_ns`` is exchange time, not receipt time."""

    as_of_ns: int
    bids: tuple[Level, ...]
    asks: tuple[Level, ...]
    last_trade: int | None = None


@dataclass(frozen=True, slots=True)
class Fill:
    time_ns: int
    order_id: int
    side: int
    quantity: int
    price: int
    maker: bool


@dataclass(slots=True)
class WorkingOrder:
    order_id: int
    side: int
    price: int
    remaining: int
    placed_ns: int
    purpose: str = "quote"
    accepted: bool = False
    cancel_requested: bool = False


@dataclass(frozen=True, slots=True)
class OrderRequest:
    """An order somebody would like to send.  Only the risk engine can turn it into one."""

    side: int
    quantity: int
    price: int
    purpose: str = "quote"  # "quote", "reduce" (controller) or "liquidate" (risk engine)


@dataclass(frozen=True, slots=True)
class QuoteDecision:
    """Desired state of the agent's quotes for the next interval.

    ``None`` prices mean no quote on that side.  ``reduce`` is a non-negative number of
    shares to trade aggressively towards zero inventory.
    """

    bid_price: int | None = None
    ask_price: int | None = None
    bid_size: int = 0
    ask_size: int = 0
    reduce: int = 0
    label: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def withdraw(label: str = "withdraw") -> QuoteDecision:
        return QuoteDecision(label=label)

    @staticmethod
    def from_offsets(
        mid: float, bid_offset: float | None, ask_offset: float | None,
        bid_size: int, ask_size: int, reduce: int = 0, label: str = "",
        diagnostics: dict[str, Any] | None = None,
    ) -> QuoteDecision:  # fmt: skip
        """Round outwards, so a quote is never more aggressive than requested."""
        bid = None if bid_offset is None or bid_size <= 0 else math.floor(mid - bid_offset + 1e-9)
        ask = None if ask_offset is None or ask_size <= 0 else math.ceil(mid + ask_offset - 1e-9)
        if bid is not None and ask is not None and bid >= ask:
            ask = bid + 1
        return QuoteDecision(
            bid_price=bid, ask_price=ask, bid_size=bid_size if bid is not None else 0,
            ask_size=ask_size if ask is not None else 0, reduce=reduce, label=label,
            diagnostics=diagnostics or {},
        )  # fmt: skip
