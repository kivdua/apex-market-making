# Market simulation

Code: [`apex/simulator`](../apex/simulator), scenarios in [`configs/scenarios`](../configs/scenarios)

## Choice of simulator

| | ABIDES (original) | **ABIDES-JPMC** (chosen) | FinRL |
|---|---|---|---|
| Limit order book with price-time priority | yes | yes | no, trades fill against bar prices |
| Message-level latency | yes | yes | no |
| Pause for an external decision | no | yes, the kernel can stop and resume | step based |
| Agents to extend | yes | yes, plus an adaptive market maker | not agent based |
| Installs on Python 3.12 | no packaging | yes, with the pins below | heavy dependency set |
| Licence | BSD-3 | BSD-3 | MIT |
| Maintained | no | archived, so pinned to its last commit | yes |

Market making is about queues, spreads and latency, so a bar-based environment cannot answer the research question. That rules FinRL out as the market; its use of Stable-Baselines3 is the part APEX shares. ABIDES-JPMC is archived, which means no fixes but also no surprises: the commit is pinned.

**Compatibility problems found and handled**

| Problem | Handling |
|---|---|
| pandas 3 makes `str_to_ns` silently wrong by 1,000× (caught by ABIDES' own test) | `pandas<3` |
| `pomegranate==0.14.5` has no wheels for Python 3.10+ | order-size mixture re-implemented in NumPy with the same weights |
| The built-in oracle draws from the *global* random generator, so strategies on the same seed see different values | `GridOracle` draws the whole path up front |
| Throttled book subscriptions deliver stale books after new orders | subscribe unthrottled |
| Execution history stores `price=None` | APEX records its own trade tape |
| `ABM` is hard-coded in the exchange | used as the symbol |

## The market

One stock near $1,000, one-cent ticks. Prices and cash are integers of cents inside the simulator.

| Participant | Default | Behaviour |
|---|---|---|
| Noise traders (ABIDES) | 0.6 arrivals/s | one order in a random direction |
| Informed value traders (extended) | 40 agents, 1.2 orders/s | noisy view of fundamental value, trade larger and deeper as mispricing grows |
| Zero-intelligence traders (new) | 40 agents, 3 orders/s | mostly passive orders 8+ ticks from the opposite quote |
| Momentum (ABIDES) | 2 | moving-average crossover |
| Mean reversion (new) | 5 | trade against moves of more than 6 ticks from a slow average |
| Competing market maker (extended ABIDES) | 1 | five price levels a side around a 10-tick spread |

Fundamental value is an Ornstein-Uhlenbeck process with volatility 4¢/√s. APEX has 1 ms one-way latency and other agents 0.5 to 13 ms, all with jitter. Messages on one connection never overtake each other. APEX pays 0.05¢ a share for passive fills and 0.30¢ for aggressive ones.

## Stress scenarios

| Scenario | Event (session is 1,800 s) |
|---|---|
| Price crash | value falls 500 ticks in 10 s while a forced seller unloads 3,000 shares |
| Extreme volatility | four times normal for ten minutes |
| Liquidity withdrawal | the competing maker and 75% of zero-intelligence flow leave for ten minutes |
| Latency spike | APEX's one-way latency rises to 401 ms for ten minutes |
| Exchange outage | no messages processed for 60 s, then the backlog is replayed |

"Digital twin" here means a controllable replica of a *market structure*. It is not calibrated to a particular exchange or stock.

## Assumptions and limits

- **Parameters are plausible, not estimated from real data.** Dollar results have no meaning outside this market.
- **The difficulty was chosen.** The first version was too easy, with a baseline session Sharpe near 8, and its "crash" moved the price by 13 ticks. Value traders and volatility were made harsher. Only the rule-based baseline was looked at while doing this, never PPO or the hybrid.
- Other agents do not learn or react strategically to APEX beyond what the book shows them.
- One stock, one venue, no hidden orders, no auctions, no overnight risk.
- Within a pair of runs on the same seed the outside world is identical, but the book diverges as soon as strategies trade differently. That is intended: it is market impact.
