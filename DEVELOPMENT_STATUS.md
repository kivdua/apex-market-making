# Development status

**Complete.** All planned components are built and the planned experiments have been run, including a follow-up that fixes the hybrid's crash failure and tests it on new seeds.

## Verified on macOS (Apple silicon, Python 3.12, Node 26)

| Command | Result |
|---|---|
| `pytest tests/unit` | 121 passed |
| `pytest tests/integration` | 55 passed |
| `npm --prefix frontend test` | 12 passed |
| `ruff check .` and `mypy` | clean |
| Install into a new virtual environment with `constraints.txt` | works |
| All six dashboard pages against the live simulator | checked by hand |

GitHub Actions runs the same tests on Linux.

## Not verified

- **Docker image.** Docker was not available on the development machine.
- Windows.

## Known issues

- Version 2 of the hybrid earns less than version 1 when liquidity withdraws, and holds more inventory. See [docs/results_v2.md](docs/results_v2.md).
- Version 2 sometimes reduces a position with a run of 1-share market orders, because the optimiser has no minimum order size.
- The drawdown limit stops trading but cannot cap the loss when the price gaps.
- Tuning left the MPC's risk aversion and terminal penalty at the edge of their second search grid, and version 2's tracking weight at the low edge of its grid. Neighbouring settings scored within noise.

## Next

1. Let the optimiser overrule the policy only when its fill model matches recent fills, and evaluate on new seeds.
2. Train the policy with the MPC in the loop.
