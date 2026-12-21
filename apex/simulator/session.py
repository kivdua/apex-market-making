"""One trading session: the single execution path used by every strategy.

    observe -> supervise risk -> controller decides -> plan orders -> risk review -> exchange

Evaluation, training and the dashboard all drive this class, so no strategy can be
favoured by a different fill model, cost model or data feed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from apex.config import ApexConfig, ScenarioConfig
from apex.perception.engine import MarketPerception, Observation
from apex.portfolio.accounting import Portfolio
from apex.risk.engine import RiskEngine, RiskState
from apex.simulator.market import build_market
from apex.simulator.planner import plan
from apex.types import BUY, NS, SELL, Fill, OrderRequest, QuoteDecision


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    fills: tuple[Fill, ...]
    equity_change: float  # net of fees, marked at the known mid
    mid_change: float
    inventory_before: int
    cancels: int
    risk_state: RiskState
    done: bool


class TradingSession:
    def __init__(self, config: ApexConfig, scenario: ScenarioConfig, seed: int) -> None:
        self.config = config
        self.scenario = scenario
        self.seed = seed
        self.risk = RiskEngine(config.risk)
        self.portfolio = Portfolio(config.session.initial_cash, config.costs)
        self.perception = MarketPerception(config)
        self.market = build_market(config, scenario, seed, self.risk, self._on_tick)
        self.records: list[dict[str, Any]] = []
        self.fills: list[Fill] = []
        self.orders_sent = 0
        self.cancels_sent = 0
        self.quoted_shares = 0
        self.done = False
        self._fill_cursor = 0
        self.market.kernel.initialize()
        self._advance()
        self.observation = self._observe()

    # -- public --------------------------------------------------------------------------
    @property
    def now_ns(self) -> int:
        return int(self.market.kernel.current_time)

    @property
    def elapsed_s(self) -> float:
        return (self.now_ns - self.market.trading_start_ns) / NS

    def step(self, decision: QuoteDecision) -> StepResult:
        """Apply a decision, run the market for one interval, and return what happened."""
        if self.done:
            raise RuntimeError("session has ended")
        before = self.observation
        if not isinstance(decision, QuoteDecision):
            self.risk.report_fault(self.now_ns, f"not a QuoteDecision: {type(decision).__name__}")
            decision = QuoteDecision.withdraw("fault")
        cancels = self._execute(decision)
        self._record(before, decision, cancels)
        first_new = len(self.fills)
        self._advance()
        self.observation = after = self._observe()
        return StepResult(
            observation=after,
            fills=tuple(self.fills[first_new:]),
            equity_change=after.equity - before.equity,
            mid_change=after.mid - before.mid,
            inventory_before=before.inventory,
            cancels=cancels,
            risk_state=self.risk.state,
            done=self.done,
        )

    # -- internals -----------------------------------------------------------------------
    def _on_tick(self, _now: int) -> None:
        self.perception.update(self.market.gateway.snapshot, self.market.gateway.flow)

    def _advance(self) -> None:
        result = self.market.kernel.runner()
        self.done = bool(result["done"]) or self.now_ns >= self.market.trading_end_ns
        gateway = self.market.gateway
        for fill in gateway.fills[self._fill_cursor :]:
            self.portfolio.apply(fill)
            self.fills.append(fill)
        self._fill_cursor = len(gateway.fills)
        self.risk.supervise(
            self.now_ns, self.portfolio.equity(self.perception.mid), self.portfolio.inventory,
            self.perception.data_age_s(self.now_ns), gateway.last_contact_ns,
        )  # fmt: skip

    def _observe(self) -> Observation:
        live = [o for o in self.market.gateway.working.values() if not o.cancel_requested]
        return self.perception.observe(
            self.now_ns,
            min(1.0, self.elapsed_s / self.config.session.horizon_s),
            self.portfolio,
            self.risk.drawdown,
            any(o.side == BUY for o in live),
            any(o.side == SELL for o in live),
        )

    def _execute(self, decision: QuoteDecision) -> int:
        gateway, obs = self.market.gateway, self.observation
        if not self.risk.can_quote:
            # The risk engine is in charge: pull everything, and if suspended, go flat.
            decision = QuoteDecision.withdraw()
        try:
            steps = plan(decision, gateway.working.values(), obs.inventory, obs.bid, obs.ask)
        except (TypeError, ValueError) as error:
            self.risk.report_fault(self.now_ns, f"unusable decision: {error}")
            steps = plan(
                QuoteDecision.withdraw(), gateway.working.values(), obs.inventory, obs.bid, obs.ask
            )
        cancels = sum(gateway.cancel(order_id) for order_id in steps.cancels)
        self.cancels_sent += cancels
        for request in steps.orders:
            self._send(request)
        if self.risk.state is RiskState.SUSPENDED and obs.inventory:
            self._liquidate()
        return cancels

    def _liquidate(self) -> None:
        obs = self.observation
        side = SELL if obs.inventory > 0 else BUY
        touch = obs.bid if side == SELL else obs.ask
        in_flight = any(o.purpose == "liquidate" for o in self.market.gateway.working.values())
        if touch is None or in_flight:
            return
        size = min(abs(obs.inventory), self.config.risk.max_order_size)
        self._send(OrderRequest(side, size, max(1, touch + 10 * side), "liquidate"))

    def _send(self, request: OrderRequest) -> None:
        gateway, obs = self.market.gateway, self.observation
        approved = self.risk.review(
            self.now_ns, request, inventory=obs.inventory, mid=obs.mid,
            working=gateway.working.values(),
        )  # fmt: skip
        if approved is not None:
            gateway.submit(approved)
            self.orders_sent += 1
            if approved.request.purpose == "quote":
                self.quoted_shares += approved.request.quantity

    def _record(self, obs: Observation, decision: QuoteDecision, cancels: int) -> None:
        true_mid = self.market.exchange.mid()  # simulator truth: for metrics, never for agents
        self.records.append(
            {
                "t": round(self.elapsed_s, 6), "mid": obs.mid,
                "true_mid": obs.mid if true_mid is None else true_mid,
                "bid": obs.bid, "ask": obs.ask, "spread": obs.spread,
                "imbalance": obs.imbalance, "volatility": obs.volatility,
                "flow_imbalance": obs.flow_imbalance, "trade_intensity": obs.trade_intensity,
                "quote_bid": decision.bid_price, "quote_ask": decision.ask_price,
                "reduce": decision.reduce, "label": decision.label, "cancels": cancels,
                "inventory": obs.inventory, "cash": obs.cash, "equity": obs.equity,
                "drawdown": obs.drawdown, "data_age_s": obs.data_age_s,
                "risk_state": self.risk.state.value,
                "fundamental": self.market.oracle.value_at(self.now_ns),
            }
        )  # fmt: skip
