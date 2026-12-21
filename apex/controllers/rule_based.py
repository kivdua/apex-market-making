"""Conventional baseline: symmetric quotes with linear inventory skew."""

from __future__ import annotations

from apex.config import RiskConfig, RuleConfig
from apex.controllers.base import Controller
from apex.perception.engine import MarketPerception, Observation
from apex.types import QuoteDecision


class RuleBasedController(Controller):
    """Quote ``mid - skew * q/q_max +/- h``, where ``h`` widens with volatility.

    A side is dropped once another fill there could pass the inventory limit.  This is the
    textbook inventory-skew market maker, tuned on training seeds like the other agents.
    """

    name = "rule"

    def __init__(self, config: RuleConfig, risk: RiskConfig) -> None:
        self._c = config
        self._risk = risk

    def decide(self, obs: Observation, perception: MarketPerception) -> QuoteDecision:
        c = self._c
        half = c.half_spread + c.vol_multiplier * max(0.0, obs.volatility - 2.0)
        shift = c.skew_ticks * obs.inventory_fraction
        room_long = self._risk.max_inventory - obs.inventory
        room_short = self._risk.max_inventory + obs.inventory
        return QuoteDecision.from_offsets(
            obs.mid,
            half + shift,
            half - shift,
            c.quote_size if room_long >= 2 * c.quote_size else 0,
            c.quote_size if room_short >= 2 * c.quote_size else 0,
            label="quote",
            diagnostics={"half_spread": half, "skew": shift},
        )
