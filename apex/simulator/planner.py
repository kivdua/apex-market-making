"""Turns a desired quote state into the smallest set of cancels and new orders."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from apex.types import BUY, SELL, OrderRequest, QuoteDecision, WorkingOrder

AGGRESSION_TICKS = 5  # how far a "reduce" order may walk through the touch


@dataclass(frozen=True)
class ExecutionPlan:
    cancels: tuple[int, ...]
    orders: tuple[OrderRequest, ...]


def plan(
    decision: QuoteDecision, working: Iterable[WorkingOrder], inventory: int,
    bid: int | None, ask: int | None,
) -> ExecutionPlan:  # fmt: skip
    """Keep an order that is already right, because replacing it would lose queue priority.

    An order is right when its price matches and at least half the wanted size remains.
    Cancels are sent before new orders and connections are first-in first-out, so APEX
    can never trade with itself.
    """
    live = [o for o in working if not o.cancel_requested]
    targets: dict[int, tuple[int, int]] = {}
    if decision.bid_price is not None and decision.bid_size:
        targets[BUY] = (decision.bid_price, decision.bid_size)
    if decision.ask_price is not None and decision.ask_size:
        targets[SELL] = (decision.ask_price, decision.ask_size)

    aggressive: OrderRequest | None = None
    if decision.reduce and inventory:
        side = SELL if inventory > 0 else BUY
        touch = bid if side == SELL else ask
        if touch is not None:
            price = max(1, touch + side * AGGRESSION_TICKS)
            aggressive = OrderRequest(side, decision.reduce, price, "reduce")
            targets.pop(-side, None)  # never rest a quote our own order could hit

    cancels: list[int] = []
    kept: set[int] = set()
    for order in live:
        target = targets.get(order.side)
        right = (
            order.purpose == "quote"
            and target is not None
            and order.side not in kept
            and order.price == target[0]
            and target[1] / 2 <= order.remaining <= target[1]
        )
        if right:
            kept.add(order.side)
        else:
            cancels.append(order.order_id)

    orders = [] if aggressive is None else [aggressive]
    orders += [
        OrderRequest(side, size, price, "quote")
        for side, (price, size) in targets.items()
        if side not in kept
    ]
    return ExecutionPlan(tuple(cancels), tuple(orders))
