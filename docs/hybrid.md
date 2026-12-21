# Hybrid RL-MPC architecture

Code: `HybridController` in [`apex/controllers/mpc.py`](../apex/controllers/mpc.py). Tests: [`tests/unit/test_hybrid.py`](../tests/unit/test_hybrid.py)

```mermaid
flowchart LR
  O[Observation] --> P[PPO policy]
  O --> M[MPC]
  P -- "proposed quotes" --> R[Reference intensities]
  R -- "tracking term, stage 0 only" --> M
  M -- "optimised quotes" --> K[Risk engine]
  K -- "approved orders" --> X[Exchange]
```

**The policy proposes, the optimiser decides, the risk engine has the last word.**

The proposal is converted to fill intensities $\hat u^b,\hat u^a$ and an aggressive rate $\hat m$ with the same curve the MPC uses. The MPC objective gains one term at the first stage:

$$-w(q)\,\Delta\left[\Big(\frac{u^b_0-\hat u^b}{u_{\max}}\Big)^2+\Big(\frac{u^a_0-\hat u^a}{u_{\max}}\Big)^2+\Big(\frac{(m^+_0-m^-_0)-\hat m}{m_{\max}}\Big)^2\right],\qquad w(q)=w_0\Big(1-\beta\frac{|q|}{q_{\max}}\Big)$$

- $w_0$ is in cents per second: what the solver will sacrifice rather than depart completely from the policy.
- $\beta$ makes the policy's influence fade as inventory approaches its limit.
- Constraints are unaffected by $w_0$. However strongly the policy insists, the inventory band and quote closure still apply.
- If the policy withdraws a side, that side is closed at the first stage. This is a hard constraint, whatever the weight.
- $w_0=0$ is the pure MPC, apart from withdrawn sides. As $w_0\to\infty$ it follows the policy wherever the constraints allow.

## Why this structure

| Alternative | Why not |
|---|---|
| Switch between the two by regime | needs a regime detector, and jumps at each switch |
| Policy chooses MPC parameters | elegant, but the policy must be trained through the solver, which makes training far slower and stops the PPO baseline being the same network |
| Average the two quotes | averaging can violate constraints that each input satisfies |
| **Track the proposal inside the MPC** | one convex solve, constraints always hold, and the *same* policy serves as the PPO baseline |

The last point matters for the research question. The hybrid uses precisely the network evaluated as "PPO", so any difference between them is due to the control layer and not to a different training run.

## What it cannot do

The policy was not trained with the MPC in the loop, so it does not know its proposals will be altered. The hybrid also inherits the MPC's modelling errors: if the fitted fill curve is wrong in some regime, it will overrule the policy for a bad reason.

This happened in version 1. "Do not quote" has no exact equivalent as a target intensity, so the optimiser turned it into a wide quote, and in a price crash that quote was filled at once. See [the failure analysis](results.md#why-the-hybrid-fails-in-the-crash). Version 2 makes withdrawal a hard constraint, [tested on new seeds](results_v2.md).

The tuned weights are $w_0=600$ and $\beta=0.75$ (version 1: 2400 and 0.75): the best hybrid follows the policy closely when flat, and gives the MPC more say as inventory builds.
