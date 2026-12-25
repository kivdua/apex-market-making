# Experimental methodology

Code: [`apex/evaluation`](../apex/evaluation), [`apex/twin/seeds.py`](../apex/twin/seeds.py)

## Question

Can a reinforcement learning policy combined with model predictive control produce more stable risk-adjusted performance than either alone under changing market conditions?

| | Hypothesis | Measure | Comparison |
|---|---|---|---|
| H1 | The hybrid carries less inventory risk than pure RL | RMS inventory | hybrid − PPO, six scenarios |
| H2 | It commits fewer risk violations in volatile markets | violations per session | hybrid − PPO, extreme volatility and price crash |
| H3 | Its performance is more consistent across scenarios | standard deviation of session Sharpe over the six scenarios, per seed | hybrid − each other strategy |

These measures and tests were written into `experiment.py` before any test-set result existed. A hypothesis can come out *supported*, *contradicted* or *inconclusive*, and unit tests confirm the code can return each.

## Separation of data

| Seeds | Used for |
|---|---|
| 1.0M to 2.0M | PPO training |
| 2.0M to 2.1M | fill-model fit, tuning, market study, software tests |
| 3.0M to 3.1M | PPO checkpoint selection |
| 9.0M to 9.1M | reported results only: the first 30 for version 1, 30 from 9,001,000 for version 2 |

The dashboard refuses test seeds. Training scenarios are always milder than the evaluation ones (for example, shocks up to 300 ticks against 500), so the stress tests are out of distribution as well as out of sample.

## Fairness

- All strategies face the same seeds, scenarios, fees, latency, limits and risk engine.
- Rule, MPC and hybrid are tuned on the same 20 calibration sessions, scored by P&L minus maximum drawdown. Each got two passes of 18 candidates. The first pass put all three at the edge of their grid, so a second, shifted grid followed (`results/tuning_first_pass.json`, `results/tuning.json`). PPO checkpoints are selected by the same score.
- PPO still receives far more compute. That is inherent in the method.

## The follow-up test

Version 2 of the hybrid was designed after seeing version 1's test results, so it was judged on new seeds. It was tuned with 18 more candidates on the same calibration sessions, which gives the hybrid three passes against two for the others. Its tests (F1 to F4, `apex/evaluation/followup.py`) are Holm-adjusted together, separately from H1 to H3.

## Statistics

Each strategy plays every scenario on the same seeds, and differences are taken **within** a seed. The market itself varies a lot between seeds, so pairing removes most of the noise.

- 95% intervals: percentile bootstrap of the mean, 10,000 resamples.
- Tests: two-sided Wilcoxon signed-rank on paired differences, Holm-adjusted over all eleven hypothesis tests.
- The seed is the unit of replication, not the trade or the second.
- One policy is one sample of a noisy training process, so PPO and the hybrid are repeated with policies from two other training seeds.

## Metrics

| Metric | Definition |
|---|---|
| P&L | final marked equity minus start, less the cost of closing the final position (half the mean spread plus taker fee) |
| Maximum drawdown | largest fall from a running equity peak |
| Session Sharpe | mean / standard deviation of 30 s P&L changes × √(number of changes). **Not annualised**, and not comparable with published Sharpe ratios |
| RMS inventory | root mean squared position, one sample per second |
| Fill rate | passive shares filled / shares quoted |
| Spread captured | distance from the mid at the moment of a passive fill, ¢/share |
| Adverse selection | mid move against the position 5 s after a passive fill, ¢/share |
| Cancel rate | cancellations / orders |
| Execution latency | order sent to acknowledgement received, simulated ms |
| Risk violations | see [risk.md](risk.md) |

## Reproducing

```bash
python scripts/calibrate_fill_model.py
python scripts/tune.py rule mpc
for s in 11 22 33; do python -m apex.training.train --run-id ppo_seed$s --seed $s; done
python scripts/tune.py hybrid
python -m apex.evaluation.followup
```

These commands reproduce version 2. For version 1, check out commit `64a6cc0` and run `python -m apex.evaluation.experiment`.

`manifest.json` in each results folder records the full configuration, seeds, package versions and a hash of the checkpoint. The same seed gives the same simulation bit for bit on one machine. Neural-network training can differ slightly between processors.
