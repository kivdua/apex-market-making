from __future__ import annotations

from abc import ABC, abstractmethod

from apex.perception.engine import MarketPerception, Observation
from apex.types import QuoteDecision


class Controller(ABC):
    """A strategy.  It sees observations only: no gateway, exchange or risk engine handle."""

    name: str = "controller"
    version: str = "1"

    def reset(self) -> None:  # noqa: B027 - optional hook, stateless controllers skip it
        """Clear per-session state."""

    @abstractmethod
    def decide(self, obs: Observation, perception: MarketPerception) -> QuoteDecision: ...
