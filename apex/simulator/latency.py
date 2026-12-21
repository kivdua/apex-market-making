"""Per-agent network latency with jitter and scheduled spikes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from abides_core import LatencyModel


@dataclass(frozen=True)
class Spike:
    start_ns: int
    end_ns: int
    agent_extra_ns: int
    background_extra_ns: int


class ApexLatencyModel(LatencyModel):
    """Latency = distance of both endpoints to the exchange, plus jitter, plus any spike.

    * Each sender has its own jitter generator, so extra traffic from APEX does not change
      the random numbers other agents receive.
    * Delivery is first-in first-out per connection, like TCP: jitter can never let a
      cancel overtake the order it refers to.
    """

    def __init__(
        self,
        one_way_ns: np.ndarray,
        jitter: float,
        seeds: np.ndarray,
        apex_id: int,
        spikes: Sequence[Spike],
        clock: Callable[[], int],
    ) -> None:
        super().__init__(
            random_state=np.random.RandomState(0),
            min_latency=np.zeros(1),
            latency_model="deterministic",
        )
        self._one_way = one_way_ns
        self._jitter = jitter
        self._generators = [np.random.RandomState(int(s)) for s in seeds]
        self._apex_id = apex_id
        self._spikes = tuple(spikes)
        self._clock = clock
        self._last_delivery: dict[tuple[int, int], int] = {}

    def get_latency(self, sender_id: int, recipient_id: int) -> float:
        now = self._clock()
        base = float(self._one_way[sender_id] + self._one_way[recipient_id])
        involves_apex = self._apex_id in (sender_id, recipient_id)
        for spike in self._spikes:
            if spike.start_ns <= now < spike.end_ns:
                base += spike.agent_extra_ns if involves_apex else spike.background_extra_ns
        if self._jitter > 0:
            base += base * self._jitter * self._generators[sender_id].exponential()
        key = (sender_id, recipient_id)
        delivery = max(now + int(base), self._last_delivery.get(key, 0))
        self._last_delivery[key] = delivery
        return delivery - now
