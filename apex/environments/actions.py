"""The discrete action space shared by the PPO policy and the hybrid controller."""

from __future__ import annotations

from dataclasses import dataclass

from apex.perception.engine import Observation
from apex.types import QuoteDecision

BASE_SIZE = 50
REDUCE_SIZE = 100


@dataclass(frozen=True)
class QuoteAction:
    name: str
    bid_offset: float | None = None  # ticks below the mid; None means no bid
    ask_offset: float | None = None
    size: int = BASE_SIZE
    reduce: int = 0


ACTIONS: tuple[QuoteAction, ...] = (
    QuoteAction("withdraw"),
    QuoteAction("tight", 2.0, 2.0),
    QuoteAction("medium", 3.0, 3.0),
    QuoteAction("wide", 5.0, 5.0),
    QuoteAction("lean_buy", 2.0, 4.0),
    QuoteAction("lean_sell", 4.0, 2.0),
    QuoteAction("lean_buy_strong", 1.5, 7.0),
    QuoteAction("lean_sell_strong", 7.0, 1.5),
    QuoteAction("bid_only", 2.0, None),
    QuoteAction("ask_only", None, 2.0),
    QuoteAction("medium_half_size", 3.0, 3.0, size=BASE_SIZE // 2),
    QuoteAction("reduce_inventory", reduce=REDUCE_SIZE),
)


def to_decision(action: int, obs: Observation) -> QuoteDecision:
    chosen = ACTIONS[int(action)]
    return QuoteDecision.from_offsets(
        obs.mid, chosen.bid_offset, chosen.ask_offset, chosen.size, chosen.size,
        reduce=min(chosen.reduce, abs(obs.inventory)), label=chosen.name,
        diagnostics={"action": int(action)},
    )  # fmt: skip
