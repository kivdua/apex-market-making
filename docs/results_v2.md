# Follow-up: fixing the crash failure

The [first evaluation](results.md) found that the hybrid kept bidding into a crash after its policy wanted to stop. Version 2 fixes that. This page reports one test of it on 30 seeds that had never been run (9,001,000 to 9,001,029).

## What changed

1. **A quote the policy withdraws is now a hard constraint.** The optimiser cannot turn "no bid" into "a very low bid".
2. **The hybrid was re-tuned**, with the same 20 calibration sessions, score and budget of 18 candidates. The tracking weight went from 2400 to 600.

I also considered letting the policy veto only quotes that would *grow* the position. The stricter rule scored best in tuning and in a check with milder shocks (`results/withdrawal_check.json`), both on calibration seeds.

The design, seeds and four tests were [committed](https://github.com/kivdua/apex-market-making/commit/2cd33dd) before the run. The jump mirrors the crash upwards, to expose a fix that only helps when prices fall.

## Did it work? Yes

| Planned test, version 2 against version 1 | Version 1 | Version 2 | Difference [95% interval] | Adjusted p |
|---|---|---|---|---|
| F1: higher P&L in the crash | −$376 | $251 | +627 [359, 895] | 0.0004 |
| F2: lower drawdown in the crash | $785 | $433 | −353 [−519, −195] | 0.0004 |
| F3: higher P&L in the mirrored jump | −$376 | $727 | +1103 [822, 1391] | < 0.0001 |
| F4: steadier Sharpe across scenarios (SD) | 2.48 | 1.94 | −0.54 [−0.78, −0.31] | 0.0004 |

All four are supported. Version 2's crash P&L is still uncertain in absolute terms: its interval, −$9 to $512, just includes zero.

![Both versions and PPO](images/hybrid_versions.png)

## What it cost

- **Thin markets.** When liquidity withdraws, version 2 earns $165 less than version 1 [106, 226], and its Sharpe falls from 3.63 to 2.47. There, overruling the policy had been useful.
- **Inventory.** Version 2 holds 7% to 46% more than version 1.

## The original hypotheses, repeated with version 2

| | Version 1, first seeds | Version 2, new seeds |
|---|---|---|
| H1: less inventory risk than PPO | supported in 6 of 6 scenarios (11% to 24% less) | supported in 1 of 6 (3% to 8% less; the other five are inconclusive) |
| H2: fewer risk violations than PPO | supported | supported (0.4 against 67 in extreme volatility, 0.5 against 18 in the crash) |
| H3: more consistent than PPO | contradicted | inconclusive (SD 1.94 against 1.95) |
| H3: more consistent than MPC | contradicted | inconclusive (1.94 against 2.21) |
| H3: more consistent than the rule-based baseline | inconclusive | supported (1.94 against 2.74) |

Mean P&L per session ($):

| | Rule | PPO | MPC | Hybrid v2 |
|---|---|---|---|---|
| Normal | 292 | 793 | 512 | 810 |
| Price crash | −525 | 192 | −224 | 251 |
| Extreme volatility | −94 | 990 | 21 | 1174 |
| Liquidity withdrawal | 517 | 399 | 481 | 493 |
| Latency spike | 254 | 759 | 499 | 789 |
| Exchange outage | 268 | 745 | 497 | 775 |

## What this means

**Version 2 is no longer worse than PPO, but it is not clearly better either.** Its mean P&L is higher in all six scenarios, yet every one of those differences is within noise. What it reliably adds is that it almost never asks for an unsafe order.

The two versions show a trade-off. The more the optimiser overrules the policy, the less inventory the hybrid carries and the better it does in thin markets, but the worse it does in shocks. Version 2 sits close to the policy, so it inherits both PPO's strength in a crash and most of its inventory. A controller that knows *when* its model can be trusted might get both. That has not been tested.

## Limits of this test

- Two things changed at once, so the improvement belongs to version 2 as a whole. The milder-shock check, which changed only the withdrawal rule, suggests that rule is the main cause.
- With policies from two other training runs (10 seeds each), version 2 made money on average in the crash ($352 and $133), but less than PPO alone ($803 and $447).
- Only the four tests above and H1 to H3 were planned. Other comparisons are descriptive.

Data: [`results/evaluation_v2`](../results/evaluation_v2). Reproduce with `python -m apex.evaluation.followup`.
