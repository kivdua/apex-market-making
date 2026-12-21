"""Builds a complete ABIDES simulation from an APEX configuration."""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from abides_core import Kernel
from abides_core.agent import Agent
from abides_markets.agents import MomentumAgent, NoiseAgent
from abides_markets.agents.market_makers.adaptive_market_maker_agent import INITIAL_SPREAD_VALUE

from apex.config import ApexConfig, ScenarioConfig
from apex.perception.engine import FLOW_WINDOW_S
from apex.risk.engine import RiskEngine
from apex.simulator.background import (
    CompetingMarketMaker,
    InformedValueAgent,
    LiquidationAgent,
    MeanReversionAgent,
    OrderSizeModel,
    ZeroIntelligenceAgent,
)
from apex.simulator.exchange import ApexExchangeAgent
from apex.simulator.gateway import ApexGatewayAgent
from apex.simulator.latency import ApexLatencyModel, Spike
from apex.simulator.oracle import GridOracle
from apex.types import NS

MIDNIGHT_NS = 1_612_483_200 * NS  # 2021-02-05, the ABIDES reference date.  Arbitrary.
OPEN_NS = MIDNIGHT_NS + int(9.5 * 3600) * NS
CLOSE_MARGIN_S = 5


@dataclass
class Market:
    kernel: Kernel
    exchange: ApexExchangeAgent
    gateway: ApexGatewayAgent
    oracle: GridOracle
    trading_start_ns: int
    trading_end_ns: int
    agent_types: dict[int, str]


class SeedTree:
    """Independent, named seed streams, so adding one agent never reseeds another."""

    def __init__(self, seed: int) -> None:
        self._seed = seed

    def states(self, role: str, n: int) -> np.ndarray:
        entropy = [self._seed, zlib.crc32(role.encode())]
        return np.random.SeedSequence(entropy).generate_state(max(n, 1))

    def generator(self, role: str) -> np.random.RandomState:
        return np.random.RandomState(int(self.states(role, 1)[0]))


def build_market(
    config: ApexConfig, scenario: ScenarioConfig, seed: int, risk: RiskEngine,
    on_tick: Callable[[int], None],
) -> Market:  # fmt: skip
    market = scenario.apply(config.market)
    session = config.session
    start = OPEN_NS + session.warmup_s * NS
    end = start + session.horizon_s * NS
    close = end + CLOSE_MARGIN_S * NS
    open_seconds = (close - OPEN_NS) / NS
    seeds = SeedTree(seed)
    symbol = market.symbol

    def at(seconds: float) -> int:
        return start + int(seconds * NS)

    oracle = GridOracle(market, scenario, OPEN_NS, start, close, seeds.generator("oracle"))
    sizes = OrderSizeModel(market.order_size_scale)
    agents: list[Agent] = []

    exchange = ApexExchangeAgent(
        id=0, name="EXCHANGE", type="ExchangeAgent", mkt_open=OPEN_NS, mkt_close=close,
        symbols=[symbol], book_logging=False, pipeline_delay=0, computation_delay=0,
        stream_history=0, log_orders=None, use_metric_tracker=False,
        random_state=seeds.generator("exchange"),
        outages=[(at(o.start_s), at(o.end_s)) for o in scenario.outages],
    )  # fmt: skip
    agents.append(exchange)

    # The gateway comes second: its id, and every other id, is the same for all strategies.
    gateway = ApexGatewayAgent(
        id=1, symbol=symbol, risk=risk, trading_start_ns=start,
        interval_ns=int(session.decision_interval_s * NS), depth=session.book_depth,
        flow_window_s=FLOW_WINDOW_S, random_state=seeds.generator("gateway"), on_tick=on_tick,
    )  # fmt: skip
    agents.append(gateway)

    def group(role: str, n: int) -> list[tuple[int, np.random.RandomState]]:
        first = len(agents)
        return [
            (first + i, np.random.RandomState(int(s)))
            for i, s in enumerate(seeds.states(role, n)[:n])
        ]

    arrivals = seeds.generator("noise_arrivals")
    n_noise = int(arrivals.poisson(market.noise_rate * open_seconds))
    times = np.sort(arrivals.uniform(OPEN_NS + 1000, close, size=n_noise)).astype(np.int64)
    agents += [
        NoiseAgent(
            id=i, name=f"Noise_{i}", type="NoiseAgent", symbol=symbol, random_state=rs,
            starting_cash=10_000_000, wakeup_time=int(t), order_size_model=sizes,
        )
        for (i, rs), t in zip(group("noise", n_noise), times, strict=True)
    ]  # fmt: skip
    if market.value_rate > 0:
        agents += [
            InformedValueAgent(
                id=i, name=f"Value_{i}", type="ValueAgent", symbol=symbol, random_state=rs,
                starting_cash=10_000_000, sigma_n=market.value_obs_variance,
                r_bar=market.initial_price, kappa=1.67e-15,
                lambda_a=market.value_rate / market.n_value / NS, order_size_model=sizes,
                urgency_ticks=market.value_urgency_ticks,
            )
            for i, rs in group("value", market.n_value)
        ]  # fmt: skip
    if market.zi_rate > 0:
        withdrawals = [(at(w.start_s), at(w.end_s), w.zi_participation) for w in scenario.liquidity]
        agents += [
            ZeroIntelligenceAgent(
                id=i, name=f"ZI_{i}", symbol=symbol, random_state=rs, sizes=sizes,
                mean_period_s=market.n_zero_intelligence / market.zi_rate,
                min_offset=market.zi_min_offset, offset_mean=market.zi_offset_mean,
                market_prob=market.zi_market_prob,
                reference_price=market.initial_price, withdrawals=withdrawals,
            )
            for i, rs in group("zi", market.n_zero_intelligence)
        ]  # fmt: skip
    agents += [
        MomentumAgent(
            id=i, name=f"Momentum_{i}", type="MomentumAgent", symbol=symbol, random_state=rs,
            starting_cash=10_000_000, wake_up_freq=int(market.momentum_period * NS),
            poisson_arrival=True, order_size_model=sizes,
        )
        for i, rs in group("momentum", market.n_momentum)
    ]  # fmt: skip
    agents += [
        MeanReversionAgent(
            id=i, name=f"MeanReversion_{i}", symbol=symbol, random_state=rs, sizes=sizes,
            mean_period_s=market.mean_reversion_period, threshold=market.mean_reversion_threshold,
        )
        for i, rs in group("mean_reversion", market.n_mean_reversion)
    ]  # fmt: skip
    agents += [
        CompetingMarketMaker(
            id=i, name=f"MarketMaker_{i}", type="CompetingMarketMaker", symbol=symbol,
            random_state=rs, starting_cash=10_000_000, pov=market.mm_pov,
            min_order_size=market.mm_min_size, window_size=market.mm_window, anchor="middle",
            num_ticks=market.mm_levels, wake_up_freq=int(market.mm_period * NS),
            poisson_arrival=True, level_spacing=market.mm_level_ticks / INITIAL_SPREAD_VALUE,
            withdrawals=[(at(w.start_s), at(w.end_s)) for w in scenario.liquidity],
        )
        for i, rs in group("market_maker", market.n_market_makers)
    ]  # fmt: skip
    for shock in scenario.shocks:
        if shock.liquidation_shares:
            (i, rs), = group("liquidation", 1)
            agents.append(
                LiquidationAgent(
                    id=i, symbol=symbol, shares=shock.liquidation_shares, sell=shock.size < 0,
                    start_ns=at(shock.start_s), end_ns=at(shock.end_s), random_state=rs,
                )
            )  # fmt: skip

    for agent in agents:  # ABIDES' per-event logs are large and APEX keeps its own records.
        agent.log_events = agent.log_to_file = False
        agent.log = []

    n = len(agents)
    low, high = market.background_latency_ms
    one_way = seeds.generator("latency").uniform(low, high, size=n) * 1e6
    one_way[0] = 0.0
    one_way[1] = session.agent_latency_ms * 1e6
    spikes = [
        Spike(at(s.start_s), at(s.end_s), int(s.agent_extra_ms * 1e6), int(s.background_extra_ms * 1e6))
        for s in scenario.latency
    ]
    latency = ApexLatencyModel(
        one_way, market.latency_jitter, seeds.states("jitter", n), 1, spikes,
        clock=lambda: int(kernel.current_time),
    )  # fmt: skip
    # Agents ask for the market hours at start-up and must hear back before the open, so slow
    # connections need a longer lead.  One second is enough at ordinary latencies.
    lead = max(NS, int(20 * one_way.max()))
    kernel = Kernel(
        agents=agents, start_time=OPEN_NS - lead, stop_time=close, default_computation_delay=50,
        agent_latency_model=latency, custom_properties={"oracle": oracle}, skip_log=True,
        random_state=seeds.generator("kernel"), log_dir="unused",
    )  # fmt: skip
    return Market(kernel, exchange, gateway, oracle, start, end, {a.id: a.type for a in agents})
