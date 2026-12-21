# APEX: project summary

**Question.** Does combining a learned policy (PPO) with model predictive control give a steadier trading agent than either alone?

**What I built.** A simulated stock exchange with dozens of competing agents, built on ABIDES. Four market makers: rule-based, PPO, MPC and a hybrid in which PPO proposes quotes and a convex optimiser adjusts them. A risk engine that no agent can bypass. A stress-test suite covering crashes, volatility, thin liquidity, latency and outages. A live web dashboard.

**How I tested it.** Training, tuning and testing used separate random seeds. Hypotheses and statistics were fixed in code, and the configuration was committed, before the test seeds were run. 720 paired sessions, bootstrap intervals and corrected significance tests, repeated with policies from three training runs.

**What I found.** The hybrid held 11% to 24% less inventory than PPO and asked for almost no unsafe orders. My main hypothesis failed: it was *less* consistent across market conditions, because it lost money in crashes where PPO alone made money. I traced the cause to how the optimiser represents "stop quoting": in the first ten seconds of a crash it kept bidding in 75% of the moments when the policy wanted no bid.

**What I learned.**
- A safety layer is only as good as its model. Mine overruled the learned policy at exactly the moment its model was most wrong.
- Reward functions need tests. My first two rewarded doing nothing and hid crash losses.
- Surprising results deserve suspicion. PPO's crash profit looked like a data leak, so I ruled that out before reporting it.

**Limits.** The market is synthetic and not calibrated to real data. Nothing here suggests real-world profit.

**Stack.** Python, PyTorch, Stable-Baselines3, CasADi/IPOPT, ABIDES, FastAPI, WebSockets, SQLite, React, TypeScript.
