# Reinforcement learning formulation

Code: [`apex/environments`](../apex/environments), [`apex/training/train.py`](../apex/training/train.py), [`apex/controllers/rl.py`](../apex/controllers/rl.py)

The policy is trained with Proximal Policy Optimization (Stable-Baselines3) on a Gymnasium environment that wraps the full ABIDES market. One step is one simulated second. A training episode lasts 600 s, after a 330 s warm-up in which the market runs without APEX.

## Observation

Seventeen dimensionless features, each clipped to [−5, 5]. `apex/perception/engine.py` computes them from messages that have already *arrived* at APEX, so network latency applies to everything the policy sees.

| Group | Features |
|---|---|
| Book | spread, depth imbalance over 5 levels, microprice minus mid, own bid live, own ask live |
| Price | realised volatility, returns over 1, 5 and 30 s (scaled by volatility) |
| Flow | signed trade-flow imbalance, trade intensity |
| Portfolio | inventory, unrealised P&L, drawdown, available capital (all relative to limits) |
| Status | data age, fraction of the session remaining |

Dimensionless inputs mean the policy does not have to relearn its behaviour when volatility changes, and need no running normaliser whose statistics would have to be shipped with the model.

`tests/integration/test_reproducibility_and_causality.py` checks for look-ahead directly: it runs two markets that are identical until a future shock and requires identical observations before it.

## Action

Twelve discrete quoting modes (`apex/environments/actions.py`): withdraw, three symmetric widths, mild and strong leans to either side, one-sided quotes, half size, and an aggressive inventory reduction. Offsets are in ticks from the mid.

A discrete set was chosen over continuous offsets because prices are discrete anyway, every action is interpretable in the dashboard, and exploration never spends time on absurd quotes. The cost is resolution: PPO cannot quote 3.6 ticks, while the MPC effectively can choose any whole tick.

## Reward

$$
r_t=\frac{\Delta W_t-\eta\max(0,\,q_{t-1}\Delta m_t)-\lambda_a A_t}{S}
-\lambda_q\left(\frac{q_t}{q_{\max}}\right)^2-\lambda_c\max(0,c_t-c_0)-P\,\mathbf 1[\text{suspended}]
$$

| Symbol | Meaning | Value |
|---|---|---|
| $\Delta W_t$ | change in marked equity, already net of fees | cents |
| $q_t,\ m_t$ | inventory, mid price | shares, cents |
| $A_t$ | loss on fills whose price moved against us within 5 s | cents |
| $c_t$ | cancellations this step, $c_0=1$ are free | |
| $S$ | cents per unit of reward | 100 |
| $\eta$ | share of *gains* from holding inventory that is removed | 0.05 |
| $\lambda_a$ | extra weight on adverse selection | 0.05 |
| $\lambda_q$ | inventory penalty | 0.2 |
| $\lambda_c$ | cancellation penalty | 0.005 |
| $P$ | penalty per step while suspended by the risk engine | 10 |

Every term except $\Delta W_t$ can only subtract, so reward cannot be earned from anything but profit. The damping term follows Spooner et al. (2018): it is asymmetric, so losses from inventory are felt in full while lucky gains are slightly discounted.

### Two mistakes worth recording

The first two versions of this reward were wrong, and PPO found both flaws faster than reading the code did.

1. **Damping of 0.5 made "never quote" optimal.** For zero-mean moves with volatility $\sigma$ the damping term costs $\eta\,|q|\,\sigma/\sqrt{2\pi}$ per step in expectation, which exceeded the spread a market maker can earn. The coefficients were cut tenfold.
2. **Clipping each step to ±10 hid crashes.** A crash loses far more than 10 units in one step, so clipping forgave most of it, and carrying a large position looked profitable. The clip was removed; `VecNormalize` scales rewards for optimisation instead.

Both were found by scoring fixed hand-written policies and comparing reward with P&L minus drawdown. `tests/integration/test_reward_ranking.py` now guards the ordering.

## Training

| Setting | Value |
|---|---|
| Steps | 1.2 million per run, three runs (seeds 11, 22, 33) |
| Network | separate 64×64 tanh actor and critic |
| Rollout, batch, epochs | 3 environments × 1,024 steps, 512, 8 |
| Learning rate, $\gamma$, GAE $\lambda$ | 3e-4, 0.99, 0.95 |
| Clip range, entropy bonus | 0.2, 0.01 |

Each episode draws a fresh seed and a random scenario: 40% normal, the rest a milder version of one stress type ([`apex/twin/sampling.py`](../apex/twin/sampling.py)).

Every 150,000 steps the policy plays 20 validation sessions deterministically. The checkpoint with the best mean **P&L minus maximum drawdown** is kept as `best.zip`. That criterion was fixed in advance and is the same one used to tune the other strategies. Validation seeds are separate from both training and test seeds.

At evaluation the policy takes its most likely action, so results are reproducible.
