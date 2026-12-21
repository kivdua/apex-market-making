"""Simulation process.  Keeps the CPU-bound market out of the web server's event loop."""

from __future__ import annotations

import queue
import time
import traceback
from typing import Any

from apex.backend.storage import clean
from apex.config import ApexConfig, ScenarioConfig
from apex.types import NS

MAX_SPEED = 1000.0


def tick_payload(
    session: Any, decision: Any, trade_cursor: int, event_cursor: int, worst_drawdown: float
) -> dict[str, Any]:
    """Everything the dashboard shows for one decision, taken from the running session."""
    obs, record = session.observation, session.records[-1]
    start = session.market.trading_start_ns
    book = session.perception.snapshot
    initial = session.config.session.initial_cash
    quoting = session.risk.can_quote  # in any other state the engine has cancelled the quotes
    return {
        "type": "tick", "step": len(session.records), "t": session.elapsed_s,
        "bid": obs.bid, "ask": obs.ask, "mid": obs.mid, "spread": obs.spread,
        "microprice": obs.microprice, "imbalance": obs.imbalance, "volatility": obs.volatility,
        "flow_imbalance": obs.flow_imbalance, "trade_intensity": obs.trade_intensity,
        "bids": book.bids if book else [], "asks": book.asks if book else [],
        "quote_bid": decision.bid_price if quoting else None,
        "quote_ask": decision.ask_price if quoting else None,
        "decision": {"label": decision.label, "bid_size": decision.bid_size, "ask_size": decision.ask_size,
                     "reduce": decision.reduce, **decision.diagnostics},
        "inventory": obs.inventory, "cash": obs.cash / 100, "equity": obs.equity / 100,
        "pnl": (obs.equity - initial) / 100, "unrealised": obs.unrealised / 100,
        "drawdown": session.risk.drawdown / 100, "max_drawdown": worst_drawdown / 100,
        "risk_state": session.risk.state.value,
        "data_age_s": obs.data_age_s, "cancels": record["cancels"],
        "orders_sent": session.orders_sent, "fills": len(session.fills),
        "violations": sum(session.risk.violations.values()),
        "trades": [
            {"t": (x.time_ns - start) / NS, "price": x.price, "quantity": x.quantity,
             "side": x.aggressor_side, "apex": 1 in (x.passive_agent, x.aggressive_agent)}
            for x in session.market.exchange.trades[trade_cursor:]
        ],
        "risk_events": [
            {**e.to_dict(), "t": (e.time_ns - start) / NS} for e in session.risk.events[event_cursor:]
        ],
    }  # fmt: skip


def run_simulation(request: dict[str, Any], commands: Any, events: Any) -> None:
    from apex.controllers.factory import make_controller
    from apex.evaluation.metrics import compute_metrics
    from apex.evaluation.runner import safe_decide
    from apex.simulator.session import TradingSession

    try:
        config = ApexConfig(**request["config"])
        scenario = ScenarioConfig(**request["scenario"])
        controller = make_controller(request["strategy"], config, request["checkpoint"])
        controller.reset()
        session = TradingSession(config, scenario, request["seed"])
        # Warm-up trades happened before the session clock starts and are not streamed.
        trades = len(session.market.exchange.trades)
        risk_events, worst = 0, 0.0
        speed, paused, stopped = float(request["speed"]), False, False
        events.put({"type": "status", "status": "running", "agent_version": controller.version})
        due = time.perf_counter()
        while not session.done and not stopped:
            while True:
                try:
                    name, value = commands.get(block=paused, timeout=0.5 if paused else None)
                except queue.Empty:
                    if paused:
                        continue
                    break
                if name == "stop":
                    stopped, paused = True, False
                elif name == "speed":
                    speed = float(value)
                elif name in ("pause", "resume") and paused != (name == "pause"):
                    paused = name == "pause"
                    events.put({"type": "status", "status": "paused" if paused else "running"})
                    due = time.perf_counter()
            if stopped:
                break
            decision = safe_decide(controller, session)
            session.step(decision)
            worst = max(worst, session.risk.drawdown)
            events.put(clean(tick_payload(session, decision, trades, risk_events, worst)))
            trades, risk_events = len(session.market.exchange.trades), len(session.risk.events)
            due = max(due + 1.0 / min(speed, MAX_SPEED), time.perf_counter() - 0.25)
            time.sleep(max(0.0, due - time.perf_counter()))
        records = session.records
        initial = config.session.initial_cash
        stride = max(1, len(records) // 600)
        start = session.market.trading_start_ns
        events.put(
            clean(
                {
                    "type": "result",
                    "status": "stopped" if stopped else "completed",
                    "agent_version": controller.version,
                    "metrics": compute_metrics(session) if records else {},
                    "series": {
                        "t": [r["t"] for r in records[::stride]],
                        "pnl": [(r["cash"] + r["inventory"] * r["true_mid"] - initial) / 100
                                for r in records[::stride]],
                        "inventory": [r["inventory"] for r in records[::stride]],
                        "mid": [r["true_mid"] for r in records[::stride]],
                        "drawdown": [r["drawdown"] / 100 for r in records[::stride]],
                    },
                    "log": [{**e.to_dict(), "t": (e.time_ns - start) / NS} for e in session.risk.events],
                }
            )
        )  # fmt: skip
    except Exception as error:
        events.put({"type": "error", "message": f"{type(error).__name__}: {error}",
                    "detail": traceback.format_exc()})  # fmt: skip
