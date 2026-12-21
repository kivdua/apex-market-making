# APEX: Autonomous Predictive Exchange Agent

A research platform that asks whether **reinforcement learning combined with model predictive control** makes a steadier market maker than either method alone. Agents trade in a simulated limit order book against dozens of other agents, through crashes, volatility spikes, liquidity droughts, latency and exchange outages.

**Simulation only.** APEX has no brokerage connection and cannot place a real order. Nothing here is evidence that a strategy would make money in a real market.

![Dashboard](docs/images/dashboard.jpg)

## What I found

Four strategies, six scenarios, 30 random seeds never used for training or tuning.

| Hypothesis | Result |
|---|---|
| The hybrid carries less inventory risk than pure RL | **Supported** in all six scenarios (11% to 24% less) |
| The hybrid breaks fewer risk rules in volatile markets | **Supported**, though partly by design |
| The hybrid performs more consistently across market conditions | **Contradicted** |

In normal and thin markets the hybrid had the best or near-best risk-adjusted return. In a price crash it lost money while pure RL made money. I traced this to a design flaw: when the learned policy wants to stop buying, the optimiser can only express that as "bid very low", and a falling price runs straight through the bid. [Full results and analysis](docs/results.md)

![P&L by scenario](docs/images/pnl_by_scenario.png)

## Why this problem

A market maker quotes a price to buy and a price to sell and earns the difference. Two things go wrong: it accumulates inventory whose value can fall, and better-informed traders pick off its stale quotes. It is a control problem with delayed information, hard safety limits and an opponent, which is much like robotics.

Reinforcement learning can find behaviour nobody wrote down, but gives no guarantee about limits. Model predictive control respects limits and explains itself, but only as well as its model. The hybrid lets a learned policy propose and an optimiser decide.

## Architecture

```mermaid
flowchart TB
  subgraph SIM[ABIDES market simulation]
    BG[Noise, value, zero-intelligence, momentum,<br/>mean-reversion and market-making agents] <--> EX[Exchange and limit order book]
    TW[Digital twin: scenarios and seeds] --> BG
    TW --> EX
  end
  EX -- delayed messages --> PE[Perception]
  PE --> C{Strategy}
  C --> R1[Rule-based]
  C --> R2[PPO]
  C --> R3[MPC]
  C --> R4[Hybrid RL-MPC]
  R1 & R2 & R3 & R4 -- quotes --> RISK[Risk engine]
  RISK -- approved orders only --> GW[Gateway]
  GW --> EX
  SIM --> EV[Evaluation: metrics and statistics]
  EV --> API[FastAPI, WebSocket, SQLite]
  API --> UI[React dashboard]
```

| Folder | Contents |
|---|---|
| `apex/simulator` | ABIDES market, latency, outages, order gateway |
| `apex/perception`, `apex/portfolio` | features from the order book, accounting |
| `apex/controllers` | rule-based, PPO, MPC and hybrid strategies |
| `apex/risk` | independent risk engine |
| `apex/environments`, `apex/training` | Gymnasium environment, reward, PPO training |
| `apex/twin`, `apex/evaluation` | scenarios, seeds, experiments, statistics, figures |
| `apex/backend`, `frontend` | API and dashboard |

## Install

Needs Python 3.11 to 3.13, Node 22 or newer, and git. Tested on macOS (Apple silicon) with Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" -c constraints.txt
npm --prefix frontend ci && npm --prefix frontend run build
```

## Quick start

```bash
python -m apex.backend
```

Open <http://localhost:8000>, go to **Agent control**, choose an agent and a scenario, and press **Start session**. A trained policy is included, so all four strategies work immediately.

## Run a simulation from Python

```python
from apex.config import load_config, load_scenario
from apex.evaluation.runner import Job, run_job

result = run_job(Job("hybrid", load_scenario("price_crash"), seed=4_000_000, config=load_config()))
print(result["pnl"], result["max_drawdown"], result["risk_violations"])
```

## Train

```bash
python -m apex.training.train --run-id my_run --seed 7
```

Settings are in `configs/training.yaml`. Progress, checkpoints and the best model are written to `results/training/my_run`. The dashboard's training lab can launch, watch and stop runs too.

## Evaluate

```bash
python -m apex.evaluation.experiment      # four strategies, six scenarios, 30 unseen seeds
python -m apex.evaluation.market_study    # how the market reacts to one change at a time
python -m apex.evaluation.plots           # redraw every figure from the saved results
```

## Dashboard

| Page | What it does |
|---|---|
| Dashboard | portfolio, P&L, inventory, fills and risk events of the running session |
| Live market | price with the agent's quotes, order-book depth, spread, imbalance, volatility, trades |
| Agent control | choose agent, scenario and risk limits; start, pause, stop, reset; inspect each decision |
| Training lab | launch PPO runs, watch rewards and validation scores, see hyperparameters and checkpoints |
| Strategy comparison | the published evaluation: statistics, equity, drawdown, hypothesis tests |
| Experiment history | every finished session with configuration, seed, log and CSV export |

![Live market](docs/images/live_market.jpg)

More screenshots: [agent control](docs/images/agent_control.jpg), [training lab](docs/images/training_lab.jpg), [strategy comparison](docs/images/strategy_comparison.jpg), [experiment history](docs/images/experiment_history.jpg).

The server listens on this computer only and refuses requests from other websites.

## Test

```bash
pytest tests/unit            # seconds
pytest tests/integration     # a few minutes, runs real simulations
npm --prefix frontend test
ruff check . && mypy
```

## Methodology in brief

Training, tuning, checkpoint selection and testing use separate ranges of random seeds, and the stress scenarios are harsher than anything seen in training. All strategies face the same markets, fees, latency and risk limits. Hypotheses, metrics and tests were fixed in code before the test seeds were run. Differences are paired by seed, with bootstrap intervals and Holm-corrected Wilcoxon tests.

More detail:

- [Results and failure analysis](docs/results.md)
- [Experimental methodology](docs/methodology.md)
- [Market simulation and choice of ABIDES](docs/market_simulation.md)
- [Reinforcement learning formulation](docs/reinforcement_learning.md)
- [MPC formulation](docs/mpc.md)
- [Hybrid architecture](docs/hybrid.md)
- [Risk engine](docs/risk.md)

## Limitations

- The market is synthetic. Its parameters are plausible but not fitted to real data, and I chose how hard it is.
- One stock, one exchange, and other agents that do not learn.
- The policy was trained alone and then placed inside the hybrid. It was not trained to work with the MPC.
- PPO is sensitive to its random seed, and only three training seeds were run.
- Thirty-minute sessions say nothing about longer horizons.

## Future work

- Let the policy withdraw a quote as a hard constraint inside the MPC, then test on new seeds. This targets the crash failure directly.
- Train the policy with the MPC in the loop, so it learns how its proposals are altered.
- Fit the fill model online, so the MPC notices when liquidity changes.
- Calibrate the market to real order-book data.
- Replace the fixed background agents with ones that adapt.

## Built on

[ABIDES-JPMC](https://github.com/jpmorganchase/abides-jpmc-public) (BSD-3), [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3), [CasADi](https://web.casadi.org) with IPOPT, [Gymnasium](https://gymnasium.farama.org), FastAPI, React and Recharts. The fill model follows Avellaneda and Stoikov (2008), and the asymmetric reward follows Spooner et al. (2018).

MIT licence.
