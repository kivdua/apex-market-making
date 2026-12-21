# Model predictive control formulation

Code: [`apex/controllers/mpc.py`](../apex/controllers/mpc.py). Tests: [`tests/unit/test_mpc.py`](../tests/unit/test_mpc.py)

At each second the controller solves a 30 s inventory-control problem with CasADi and IPOPT, applies the first stage only, and solves again with fresh data one second later (receding horizon).

## Variables

Horizon $N=15$ stages of $\Delta=2$ s.

| Type | Symbol | Meaning |
|---|---|---|
| State | $q_k$ | inventory, shares |
| Control | $u^b_k,u^a_k$ | expected bid and ask fill intensity, shares/s |
| Control | $m^+_k,m^-_k$ | rate of aggressive buying and selling, shares/s |
| Slack | $s_k\ge0$ | excursion beyond the soft inventory band |

The controls are *intensities*, not prices. That is the key modelling decision. Fills are assumed to arrive at rate

$$u(\delta)=A e^{-k\delta}\quad\Longleftrightarrow\quad \delta(u)=\tfrac1k\ln\tfrac{A}{u}$$

for a quote $\delta$ ticks from the mid (Avellaneda and Stoikov, 2008). Spread income $u\,\delta(u)=\frac uk\ln\frac Au$ is concave in $u$, although it is not concave in $\delta$. With intensities as controls the whole problem is a **convex program**, so a converged solution is the global optimum.

## Problem

$$
\max\ \sum_{k=0}^{N-1}\Delta\Big[\sum_{i\in\{a,b\}}u^i_k\big(\delta(u^i_k)-f-\xi\big)-c_T(m^+_k+m^-_k)+\mu\rho^k q_k-\frac\gamma2\sigma^2q_{k+1}^2-\kappa s_k\Big]-\phi q_N^2-\nu\sum_k\|u_{k+1}-u_k\|^2
$$

subject to

$$q_{k+1}=q_k+\Delta(u^b_k-u^a_k+m^+_k-m^-_k),\qquad |q_{k+1}|\le \bar q+s_k,$$
$$u_{\min}\le u^i_k\le u_{\max},\qquad 0\le m^\pm_k\le m_{\max}.$$

| Term | Purpose |
|---|---|
| $u(\delta-f-\xi)$ | spread income net of maker fee $f$ and expected adverse selection $\xi$ |
| $c_T$ | half the current spread plus the taker fee |
| $\mu\rho^kq_k$ | short-term drift forecast $\mu=\alpha_1(\text{microprice}-m)+\alpha_2\,\text{flow}$, decaying at $\rho=0.7$ per stage |
| $\frac\gamma2\sigma^2q^2$ | inventory risk at the current realised volatility $\sigma$ |
| $\bar q$ | hard limit less a 50-share buffer |
| $\kappa s_k$ | makes the band soft, so the problem is always feasible |

Two further rules handle what the continuous model cannot see. Aggressive orders may only *reduce* inventory. And because real fills come in whole orders, a side is closed at stage 0 whenever one more complete fill could cross the hard limit.

## Parameters

$A$, $k$, $\alpha_1$, $\alpha_2$ and an initial $\xi$ are fitted by `scripts/calibrate_fill_model.py` on calibration seeds. $\gamma$, $\phi$ and $\xi$ are then tuned by `scripts/tune.py`, again on calibration seeds, with the same criterion as PPO.

The exponential curve fits the fill data well (observed 21.2 to 1.09 shares/s across distances, fitted 22.3 to 1.25). The drift signal is weak, with $R^2\approx0.04$, which is plausible: a strong one-second forecast would mean the simulated market was broken.

## Solver behaviour

IPOPT is warm-started from the previous solution. The problem is built once and re-solved with new parameters. A solve takes about 2 to 3 ms, against a decision interval of 1,000 ms. If the solver ever fails, the controller withdraws its quotes; it does not reuse an old plan.

## Verification

- With all risk terms off, the optimum has a closed form, $\delta^*=1/k+f+\xi$. The solver reproduces it.
- The objective is re-implemented independently in the tests, and 3,000 random feasible plans fail to beat the solver's.
- The problem stays feasible starting far outside the inventory limit.

## Simplifying assumptions

1. **Fills are deterministic flows.** Inventory is planned in expectation, so the variance of fills is ignored inside the horizon. Re-planning every second is what corrects for it.
2. **Volatility and spread stay at their current values** over the 30 s horizon. The MPC cannot anticipate a crash; it can only react.
3. **Fill intensity depends only on distance from the mid.** Queue position and book depth are ignored.
4. **$A$ and $k$ are fixed.** In thin or frantic markets the fitted curve is wrong.
5. **Bid and ask fills are independent.**
