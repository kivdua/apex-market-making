# Results of the first evaluation (hybrid version 1)

> A later version fixes the crash failure described here. See [the follow-up on new seeds](results_v2.md). This page is unchanged apart from this note and the update below. To reproduce it, check out commit `64a6cc0`.

Thirty unseen seeds, six scenarios, four strategies: 720 sessions, plus 240 with policies from two other training seeds. The configuration was committed before the test seeds were run. Raw data: [`results/evaluation/runs.csv`](../results/evaluation/runs.csv). All money is simulated.

## Answer to the research question

**Not in general.** The hybrid is the best strategy in ordinary and thin markets, and carries less inventory than pure RL everywhere. But it does badly in a price crash, where pure RL does well, so its performance is *less* consistent across conditions, not more.

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: less inventory risk than PPO | **Supported** in all six scenarios | RMS inventory 11% to 24% lower, adjusted p ≤ 0.001 |
| H2: fewer risk violations than PPO in volatile markets | **Supported**, with a caveat | 0.7 against 59 per session in extreme volatility, 0.7 against 20 in a crash |
| H3: more consistent across scenarios | **Contradicted** | SD of session Sharpe 2.50, against 1.88 for PPO and 2.01 for MPC (adjusted p < 0.001). Against the rule-based baseline (2.60): inconclusive |

![Hypothesis tests](images/hypotheses.png)

**The caveat on H2.** PPO's violations are mostly orders it requested near the inventory limit, which the risk engine then cut or refused. The other three strategies are designed never to ask. Actual breaches of the inventory limit were zero for every strategy, because the risk engine is what enforces it. So H2 shows that the hybrid asks for safer things, not that PPO's account was less safe. The two were suspended for drawdown about equally often (67% and 77% of sessions in extreme volatility).

## Performance

Mean per session, 95% interval in brackets.

| P&L ($) | Rule | PPO | MPC | Hybrid |
|---|---|---|---|---|
| Normal | 281 [251, 311] | 757 [671, 847] | 469 [410, 530] | 781 [716, 845] |
| Price crash | −446 [−540, −349] | 410 [90, 740] | −278 [−449, −93] | −180 [−438, 106] |
| Extreme volatility | −126 [−216, −32] | 644 [416, 891] | 43 [−93, 185] | 410 [183, 648] |
| Liquidity withdrawal | 472 [427, 522] | 397 [291, 502] | 422 [361, 480] | 673 [599, 751] |
| Latency spike | 244 [213, 275] | 756 [671, 843] | 431 [372, 489] | 791 [727, 862] |
| Exchange outage | 270 [243, 295] | 765 [685, 848] | 473 [417, 530] | 753 [683, 829] |

| Session Sharpe | Rule | PPO | MPC | Hybrid |
|---|---|---|---|---|
| Normal | 4.61 | 4.53 | 3.71 | **5.29** |
| Price crash | −0.71 | **1.17** | −0.07 | 0.21 |
| Extreme volatility | −0.32 | **1.35** | 0.21 | 1.04 |
| Liquidity withdrawal | **3.86** | 1.92 | 2.63 | 3.80 |
| Latency spike | 3.75 | 4.38 | 3.52 | **5.41** |
| Exchange outage | 4.49 | 4.41 | 3.70 | **5.13** |

![P&L by scenario](images/pnl_by_scenario.png)

- **Against PPO**, the hybrid earns about the same money in normal, latency and outage sessions (differences are within noise) with a higher Sharpe. It earns $276 more when liquidity withdraws. It earns $590 less in a crash.
- **Against MPC**, it earns more in every scenario. In the crash that difference is within noise.
- **The simple baseline is not a pushover.** It has by far the smallest inventory (32 against 100 shares) and matches the hybrid's Sharpe when liquidity withdraws.
- **The drawdown limit is not a cap on losses.** Average crash drawdowns were $450 to $730 against a $400 limit. The engine suspends trading at the limit, but the price is still falling while it sells.

These comparisons are descriptive. Only the eleven tests behind H1 to H3 were planned and corrected for multiple testing.

## Why the hybrid fails in the crash

PPO *profiting* from a crash looked like information leaking from the future, so I checked (`scripts/analyse_crash.py`, exploratory, same seeds).

| Price crash | Rule | PPO | MPC | Hybrid |
|---|---|---|---|---|
| Inventory just before | −4 | 26 | 0 | 3 |
| Inventory 10 s later | 128 | 29 | 104 | 136 |
| P&L during the event ($) | −536 | −134 | −501 | −555 |

It is not foresight. PPO holds roughly nothing beforehand, and its 95% interval includes zero. A mirrored upward jump gives the same picture. PPO also loses during the crash, just far less, and its profit comes from the rest of the session. The difference is that the other strategies *buy into the fall*.

The hybrid contains that same PPO policy, so why does it buy too? Because the MPC overrules it (`scripts/analyse_overrides.py`). In the first ten seconds of the crash:

- the policy proposed **no bid** in 59% of decisions;
- in **75%** of those, the hybrid bid anyway, typically 11 ticks below the mid.

The cause is a design flaw. The MPC's controls are fill intensities with a positive minimum, so "do not quote" cannot be expressed as a target. It turns into "quote very wide". In calm markets a bid 11 ticks away is harmless. In a crash the price falls through it at once, while the MPC's fill model, fitted to calm data, still rates it as safe.

The likely fix is to treat a withdrawn side as a hard constraint, not a target. **I have not applied it**, because changing the design after seeing test results and re-running on the same seeds would be fitting to the test set. It needs a new version and new seeds.

**Update:** that has now been done. [Version 2](results_v2.md) fixes the failure, at a cost.

## Does the PPO training seed matter?

Ten test seeds each, with policies from two other training runs.

| | PPO P&L, crash | Hybrid P&L, crash | PPO RMS inventory, normal | Hybrid RMS inventory, normal |
|---|---|---|---|---|
| Training seed 11 | 804 | −85 | 139 | 122 |
| Training seed 33 | 868 | 49 | 131 | 117 |

The pattern repeats: the hybrid carries less inventory and does worse in the crash. P&L levels in the normal scenario vary between training runs ($594 to $757 for PPO).

![Learning curves](images/learning_curves.png)

## How the market itself behaves

One ingredient changed at a time, 16 seeds of 600 s each (`python -m apex.evaluation.market_study`). The top three rows describe the market with APEX idle, and the last shows the rule-based baseline trading in it.

![Market study](images/market_study.png)

| Change | Effect |
|---|---|
| Fundamental volatility 4 → 16 | price volatility 4.6 → 19.4¢/√s, spread 4.8 → 8.4 ticks, baseline P&L $97 → −$229 |
| Passive orders 3 → 0.75 per second | spread 4.8 → 8.3 ticks, volatility nearly doubles, and the baseline earns *more* ($167) because spreads are wider |
| Noise and value arrivals ×4 | trades 3.3 → 8.8 per second, pricing error halves (17 → 8 ticks), baseline P&L $252 |
| APEX latency 1 → 900 ms | market unchanged, baseline P&L $97 → $31, drawdown triples |
| Price drop of 0 → 500 ticks | baseline P&L $97 → −$358 |
| Competing makers 0 → 4 | volatility 5.6 → 3.0¢/√s, and prices follow fundamental value *less* closely |

One result is counter-intuitive: more competing makers did not hurt the baseline. They calmed the price, which was worth more than the fills they took.
