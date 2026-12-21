# APEX: project summary

**Question.** Does combining a learned policy (PPO) with model predictive control give a steadier trading agent than either alone?

**What I built.** A simulated stock exchange with dozens of competing agents, built on ABIDES. Four market makers: rule-based, PPO, MPC and a hybrid in which PPO proposes quotes and a convex optimiser adjusts them. A risk engine that no agent can bypass. A stress-test suite covering crashes, volatility, thin liquidity, latency and outages. A live web dashboard.

**How I tested it.** Training, tuning and testing used separate random seeds. Hypotheses and statistics were fixed in code, and the configuration was committed, before the test seeds were run. Paired sessions, bootstrap intervals and corrected significance tests, repeated with policies from three training runs.

**What I found.** My main hypothesis failed. The first hybrid held 11% to 24% less inventory than PPO, but was *less* consistent, because it lost money in crashes. I traced this to how the optimiser represented "stop quoting", made it a hard constraint, and tested the new version on unseen seeds. Average crash P&L went from −$376 to $251 per session and drawdown fell by 45%. The fix cost most of the inventory advantage. The final hybrid performs about as well as PPO, with almost no unsafe order requests, but is not clearly better.

**What I learned.**
- A safety layer is only as good as its model. Mine overruled the learned policy at exactly the moment its model was most wrong.
- Reward functions need tests. My first two rewarded doing nothing and hid crash losses.
- Fixing one weakness can remove a strength. The optimiser's overruling caused the crash losses and also kept inventory low.
- Surprising results deserve suspicion. PPO's crash profit looked like a data leak, so I ruled that out before reporting it.

**Limits.** The market is synthetic and not calibrated to real data. Nothing here suggests real-world profit.

**Stack.** Python, PyTorch, Stable-Baselines3, CasADi/IPOPT, ABIDES, FastAPI, WebSockets, SQLite, React, TypeScript.
