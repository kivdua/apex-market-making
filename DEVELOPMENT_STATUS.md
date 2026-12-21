# Development status

**Version 0.1 is complete.** All planned components are built, and the planned experiments have been run.

## Verified on macOS (Apple silicon, Python 3.12, Node 26)

| Command | Result |
|---|---|
| `pytest tests/unit` | 114 passed |
| `pytest tests/integration` | 54 passed |
| `npm --prefix frontend test` | 12 passed |
| `ruff check .` and `mypy` | clean |
| Install into a new virtual environment with `constraints.txt` | works |
| All six dashboard pages against the live simulator | checked by hand |

GitHub Actions runs the same tests on Linux.

## Not verified

- **Docker image.** Docker was not available on the development machine.
- Windows.

## Known issues

- The hybrid cannot fully withdraw a quote its policy wants withdrawn, which costs it heavily in crashes. See [docs/results.md](docs/results.md).
- The drawdown limit stops trading but cannot cap the loss when the price gaps.
- Tuning left the MPC's risk aversion and terminal penalty, and the hybrid's tracking weight, at the edge of their second search grid. Neighbouring settings scored within noise.

## Next

1. Make a withdrawn quote a hard constraint in the hybrid, and evaluate on new seeds.
2. Train the policy with the MPC in the loop.
