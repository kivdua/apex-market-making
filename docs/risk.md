# Risk engine

Code: [`apex/risk/engine.py`](../apex/risk/engine.py), [`apex/simulator/gateway.py`](../apex/simulator/gateway.py). Tests: [`tests/unit/test_risk.py`](../tests/unit/test_risk.py), [`tests/integration/test_risk_end_to_end.py`](../tests/integration/test_risk_end_to_end.py)

The risk engine is independent of every controller and applies the same limits to all of them.

## Why a controller cannot bypass it

1. Controllers receive observations and return a `QuoteDecision`. They are never given the gateway, the exchange or the risk engine.
2. The gateway sends an order only with an `ApprovedOrder` token issued by `review()`. A token works once, and only for the exact order approved. Anything else raises `RiskBypassError`.
3. Exceptions, `None`, NaN prices and wrong types from a controller are caught, logged as violations and treated as "withdraw".

This protects against malfunction. It is not a sandbox against deliberately malicious Python running in the same process.

## Order checks, in sequence

| Check | Default | Action |
|---|---|---|
| Well-formed (side, whole positive price and size) | | reject |
| Trading allowed in the current state | | reject |
| Order size | 100 shares | reject |
| Distance from the mid | 200 ticks | reject |
| "Reduce" orders must actually reduce | | reject |
| Inventory if *every* live same-side order fills | ±300 shares | shrink, or reject |
| Exposure: (inventory + open orders) × mid | $500,000 | shrink, or reject |

The inventory check is a worst case. It includes orders whose cancellation has been sent but not confirmed, because those can still fill. This is what keeps the limit intact under 400 ms of latency.

## Portfolio states

```mermaid
stateDiagram-v2
  [*] --> Normal
  Normal --> StaleData: book older than 2.5 s
  StaleData --> Normal: fresh book
  StaleData --> Disconnected: silent for 5 s
  Disconnected --> Cooldown: first message
  Cooldown --> Normal: after 3 s
  Normal --> Suspended: drawdown at limit
  StaleData --> Suspended: drawdown at limit
  Disconnected --> Suspended: drawdown at limit
```

Every state except Normal cancels all orders and blocks new quotes. Suspension is permanent for the session: remaining inventory is sold off with reduce-only orders, and only a reset starts trading again.

The drawdown limit is $400 on a $1,000,000 account. It looks tiny, but positions are capped at 300 shares ($300,000), and it equals a 133-tick adverse move on a full position.

## What counts as a violation

A *violation* is something the controller asked for that the limits forbid, plus actual breaches of the inventory limit and the drawdown limit. An order cut only because an earlier cancellation is still in flight is logged as an intervention, but not blamed on the controller.

This matters when reading results. PPO chooses among fixed quotes and learns limits only through reward, while the rule, MPC and hybrid are *designed* to stop quoting near the limit. Fewer order-level violations for the hybrid is therefore partly true by construction.
