"""Performance metrics, computed from a finished session's fills, trades and records.

Definitions are in docs/methodology.md.  Money is reported in dollars, prices in ticks
(cents).  Nothing here is estimated or simulated separately from the exchange.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from apex.simulator.session import TradingSession

MARKOUT_S = 5.0
SHARPE_BUCKET_S = 30.0


def max_drawdown(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    return float(np.max(np.maximum.accumulate(equity) - equity))


def session_sharpe(equity: np.ndarray, steps_per_bucket: int) -> float:
    """Mean over standard deviation of bucketed profit, scaled to the whole session.

    It is deliberately *not* annualised: multiplying a 30-minute simulated session by the
    square root of thousands of sessions would only produce an impressive-looking number.
    """
    changes = np.diff(equity[::steps_per_bucket])
    if len(changes) < 2:
        return math.nan
    deviation = float(np.std(changes, ddof=1))
    if deviation < 1e-9:
        return math.nan
    return float(np.mean(changes) / deviation * math.sqrt(len(changes)))


def compute_metrics(session: TradingSession) -> dict[str, Any]:
    records = session.records
    config = session.config
    dt = config.session.decision_interval_s
    limit = config.risk.max_inventory
    t = np.array([r["t"] for r in records])
    mid = np.array([r["true_mid"] for r in records])
    inventory = np.array([r["inventory"] for r in records])
    cash = np.array([r["cash"] for r in records])
    spread = np.array([r["spread"] for r in records])

    portfolio = session.portfolio
    final_mid = session.market.exchange.mid() or float(mid[-1])
    equity = np.append(cash + inventory * mid, portfolio.equity(final_mid))
    pnl_marked = portfolio.pnl(final_mid)
    # Closing the final position is charged at half the average spread plus the taker fee.
    exit_cost = abs(portfolio.inventory) * (float(np.mean(spread)) / 2 + config.costs.taker_fee)

    tape: dict[int, list[Any]] = {}
    for trade in session.market.exchange.trades:
        if trade.passive_agent == 1:
            tape.setdefault(trade.passive_order, []).append(trade)
        if trade.aggressive_agent == 1:
            tape.setdefault(trade.aggressive_order, []).append(trade)
    captured = markout = maker_shares = 0.0
    start = session.market.trading_start_ns
    for fill in session.fills:
        # Executions of one order arrive in order, so the first unused print is this fill.
        trade = tape[fill.order_id].pop(0)
        if not fill.maker or trade.mid_before is None:
            continue
        maker_shares += fill.quantity
        captured += fill.side * (trade.mid_before - trade.price) * fill.quantity
        when = (trade.time_ns - start) / 1e9 + MARKOUT_S
        later = min(int(np.searchsorted(t, when)), len(mid) - 1)
        markout += fill.side * (mid[later] - trade.mid_before) * fill.quantity

    trips = np.array(session.market.gateway.round_trips_ns, dtype=float) / 1e6
    states = [r["risk_state"] for r in records]
    risk = session.risk
    return {
        "pnl": (pnl_marked - exit_cost) / 100,
        "pnl_marked": pnl_marked / 100,
        "fees": portfolio.fees / 100,
        "max_drawdown": max_drawdown(equity) / 100,
        "sharpe": session_sharpe(equity, max(1, round(SHARPE_BUCKET_S / dt))),
        "inventory_rms": float(np.sqrt(np.mean(inventory.astype(float) ** 2))),
        "inventory_mean_abs": float(np.mean(np.abs(inventory))),
        "inventory_max_abs": int(np.max(np.abs(np.append(inventory, portfolio.inventory)))),
        "time_near_limit": float(np.mean(np.abs(inventory) >= 0.8 * limit)),
        "final_inventory": portfolio.inventory,
        "fills": len(session.fills),
        "volume": portfolio.volume,
        "maker_share": maker_shares / portfolio.volume if portfolio.volume else math.nan,
        "fill_rate": maker_shares / session.quoted_shares if session.quoted_shares else math.nan,
        "spread_captured": captured / maker_shares if maker_shares else math.nan,
        "adverse_selection": -markout / maker_shares if maker_shares else math.nan,
        "orders": session.orders_sent,
        "cancel_rate": session.cancels_sent / session.orders_sent if session.orders_sent else math.nan,
        "latency_ms_mean": float(np.mean(trips)) if len(trips) else math.nan,
        "latency_ms_p95": float(np.percentile(trips, 95)) if len(trips) else math.nan,
        "risk_violations": int(sum(risk.violations.values())),
        "risk_interventions": int(sum(risk.counts.values())),
        "inventory_breaches": int(risk.counts["inventory_breach"]),
        "suspended": bool(states[-1] == "suspended") if states else False,
        "halted_fraction": float(np.mean([s != "normal" for s in states])),
        "violations_by_rule": dict(risk.violations),
    }
