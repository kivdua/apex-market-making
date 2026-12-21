"""Average-cost portfolio accounting in cents."""

from __future__ import annotations

from dataclasses import dataclass

from apex.config import CostConfig
from apex.types import Fill


@dataclass
class Portfolio:
    """Identity maintained at all times: equity = initial cash + realised + unrealised - fees."""

    initial_cash: float
    costs: CostConfig
    cash: float = 0.0
    inventory: int = 0
    average_cost: float = 0.0
    realised: float = 0.0
    fees: float = 0.0
    volume: int = 0

    def __post_init__(self) -> None:
        self.cash = self.initial_cash

    def fee(self, fill: Fill) -> float:
        rate = self.costs.maker_fee if fill.maker else self.costs.taker_fee
        return rate * fill.quantity

    def apply(self, fill: Fill) -> None:
        if fill.quantity <= 0 or fill.side not in (1, -1):
            raise ValueError(f"invalid fill {fill}")
        signed = fill.side * fill.quantity
        if self.inventory * signed < 0:
            closed = min(abs(self.inventory), fill.quantity)
            direction = 1 if self.inventory > 0 else -1
            self.realised += direction * closed * (fill.price - self.average_cost)
            opened = fill.quantity - closed
            if opened > 0:
                self.average_cost = float(fill.price)
        else:
            total = abs(self.inventory) + fill.quantity
            self.average_cost = (
                abs(self.inventory) * self.average_cost + fill.quantity * fill.price
            ) / total
        self.inventory += signed
        if self.inventory == 0:
            self.average_cost = 0.0
        fee = self.fee(fill)
        self.fees += fee
        self.cash -= signed * fill.price + fee
        self.volume += fill.quantity

    def equity(self, mark: float) -> float:
        return self.cash + self.inventory * mark

    def unrealised(self, mark: float) -> float:
        return self.inventory * (mark - self.average_cost) if self.inventory else 0.0

    def pnl(self, mark: float) -> float:
        return self.equity(mark) - self.initial_cash
