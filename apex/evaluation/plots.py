"""Figures for the README and docs, drawn only from saved result files.

    python -m apex.evaluation.plots
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from apex.config import REPO_ROOT

RESULTS = REPO_ROOT / "results"
IMAGES = REPO_ROOT / "docs" / "images"
STRATEGY = {
    "rule": ("Rule", "#257de0"), "ppo": ("PPO", "#f47230"),
    "mpc": ("MPC", "#00b894"), "hybrid": ("Hybrid", "#f2a600"),
}  # fmt: skip
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.titlesize": 10,
    "axes.titlelocation": "left", "figure.dpi": 150, "xtick.major.size": 0, "ytick.major.size": 0,
})  # fmt: skip


def words(name: str) -> str:
    return name.replace("_", " ").capitalize()


def save(figure: Any, name: str) -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    figure.savefig(IMAGES / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def legend(figure: Any) -> None:
    handles = [plt.Line2D([], [], color=c, lw=3, label=n) for n, c in STRATEGY.values()]
    figure.legend(handles=handles, ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)


def scenario_bars(summary: dict[str, Any], metric: str, title: str, name: str) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(10, 5.2), sharey=True, layout="constrained")
    for axis, scenario in zip(axes.flat, summary["scenarios"], strict=True):
        for i, (key, (_, color)) in enumerate(STRATEGY.items()):
            cell = next(r for r in summary["table"] if r["scenario"] == scenario and r["strategy"] == key)
            e = cell["metrics"][metric]
            axis.bar(i, e["mean"], width=0.5, color=color)
            axis.errorbar(i, e["mean"], yerr=[[e["mean"] - e["ci_low"]], [e["ci_high"] - e["mean"]]],
                          color=INK, lw=1.2, capsize=3)  # fmt: skip
        axis.axhline(0, color=MUTED, lw=0.8)
        axis.set_xticks(range(4), [n for n, _ in STRATEGY.values()])
        axis.set_title(words(scenario))
    n = len(summary["seeds"])
    figure.suptitle(f"{title} (mean and 95% interval, {n} unseen seeds)", x=0.01, ha="left", fontsize=12)
    save(figure, name)


def equity(curves: list[dict[str, Any]], scenarios: list[str]) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(10, 5.2), layout="constrained")
    for axis, scenario in zip(axes.flat, scenarios, strict=True):
        for curve in (c for c in curves if c["scenario"] == scenario):
            axis.plot(np.array(curve["t"]) / 60, curve["pnl"], color=STRATEGY[curve["strategy"]][1], lw=1.8)
        axis.axhline(0, color=MUTED, lw=0.8)
        axis.set_title(words(scenario))
    for axis in axes[:, 0]:
        axis.set_ylabel("P&L ($)")
    for axis in axes[1]:
        axis.set_xlabel("Minutes")
    seed = curves[0]["seed"]
    figure.suptitle(f"Equity in one example session per scenario (seed {seed}, not an average)",
                    x=0.01, ha="left", fontsize=12, y=1.13)  # fmt: skip
    legend(figure)
    save(figure, "equity_curves")


def hypotheses(summary: dict[str, Any], name_: str = "hypotheses") -> None:
    """One panel per hypothesis: each has its own unit, so none share an axis."""
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    units = {"H1": "RMS inventory, shares", "H2": "Violations per session", "H3": "SD of session Sharpe"}
    for axis, (name, unit) in zip(axes, units.items(), strict=True):
        tests = [t for t in summary["hypotheses"] if t["hypothesis"] == name][::-1]
        for y, t in enumerate(tests):
            axis.errorbar(t["difference"], y, xerr=[[t["difference"] - t["ci_low"]], [t["ci_high"] - t["difference"]]],
                          fmt="o", ms=7, color="#257de0", lw=1.8, capsize=3)  # fmt: skip
        axis.axvline(0, color=MUTED, lw=1.2, ls=(0, (6, 4)))
        labels = [f"vs {STRATEGY[t['against']][0]}" if name == "H3" else words(t["scope"]) for t in tests]
        axis.set_yticks(range(len(tests)), labels)
        axis.set_ylim(-0.6, len(tests) - 0.4)
        axis.grid(axis="x")
        axis.grid(visible=False, axis="y")
        axis.set_title(f"{name}: {unit}")
    axes[0].set_xlabel("Hybrid minus PPO")
    axes[1].set_xlabel("Hybrid minus PPO")
    axes[2].set_xlabel("Hybrid minus other")
    figure.suptitle("Paired differences with 95% intervals. Left of zero favours the hybrid.",
                    x=0.01, ha="left", fontsize=12)  # fmt: skip
    save(figure, name_)


def versions(followup: dict[str, Any]) -> None:
    """PPO and both hybrid versions on the same new seeds."""
    arms = {"ppo": STRATEGY["ppo"], "hybrid_v1": ("Hybrid v1", "#9a9a9a"), "hybrid": ("Hybrid v2", "#f2a600")}
    scenarios = list(dict.fromkeys(r["scenario"] for r in followup["table"]))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    for axis, (metric, label) in zip(axes, (("pnl", "P&L per session ($)"),
                                            ("inventory_rms", "RMS inventory (shares)")), strict=True):  # fmt: skip
        for offset, (key, (_, color)) in zip((-0.24, 0, 0.24), arms.items(), strict=True):
            cells = [next(r for r in followup["table"] if r["scenario"] == s and r["strategy"] == key)
                     ["metrics"][metric] for s in scenarios]  # fmt: skip
            mean = np.array([c["mean"] for c in cells])
            error = [mean - [c["ci_low"] for c in cells], np.array([c["ci_high"] for c in cells]) - mean]
            axis.errorbar(mean, np.arange(len(scenarios)) + offset, xerr=error, fmt="o", ms=7, lw=1.8,
                          capsize=2, color=color)  # fmt: skip
        axis.set_xlabel(label)
        axis.grid(axis="x")
        axis.grid(visible=False, axis="y")
    axes[0].axvline(0, color=MUTED, lw=1.2, ls=(0, (6, 4)))
    axes[1].set_xlim(left=0)
    axes[0].set_yticks(range(len(scenarios)), [words(s) for s in scenarios])
    axes[0].invert_yaxis()
    figure.suptitle(f"Hybrid before and after the fix (mean and 95% interval, {len(followup['seeds'])} new seeds)",
                    x=0.01, ha="left", fontsize=12)  # fmt: skip
    handles = [plt.Line2D([], [], color=c, marker="o", lw=1.8, label=n) for n, c in arms.values()]
    figure.legend(handles=handles, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    save(figure, "hybrid_versions")


def learning_curves() -> None:
    figure, axis = plt.subplots(figsize=(7, 3.4), layout="constrained")
    colors = ["#257de0", "#f47230", "#00b894"]
    for color, path in zip(colors, sorted((RESULTS / "training").glob("ppo_seed*")), strict=False):
        log = [json.loads(line) for line in (path / "progress.jsonl").read_text().splitlines()]
        points = [p for p in log if p["kind"] == "evaluation"]
        x = np.array([p["timesteps"] for p in points]) / 1e6
        axis.errorbar(x, [p["score"] for p in points], yerr=[p["score_stderr"] for p in points],
                      color=color, marker="o", ms=5, lw=1.8, capsize=2, label=f"Seed {path.name[8:]}")  # fmt: skip
    axis.axhline(0, color=MUTED, lw=0.8)
    axis.set_xlabel("Environment steps (millions)")
    axis.set_ylabel("P&L minus drawdown ($)")
    axis.set_title("PPO validation score, mean ± standard error over 20 sessions")
    axis.legend(frameon=False)
    save(figure, "learning_curves")


def market_study(study: dict[str, Any]) -> None:
    measures = [("volatility", "Volatility (¢/√s)"), ("spread", "Spread (ticks)"),
                ("trades_per_s", "Trades per second"), ("agent_pnl", "Baseline P&L ($)")]  # fmt: skip
    factors = list(dict.fromkeys(r["factor"] for r in study["table"]))
    names = {"volatility": "Fundamental volatility", "passive_liquidity": "ZI orders per second",
             "arrival_rate": "Noise and value arrivals (multiple)", "latency_ms": "APEX latency (ms)",
             "shock_ticks": "Price drop (ticks)", "competing_makers": "Competing makers"}  # fmt: skip
    figure, axes = plt.subplots(
        len(measures), len(factors), figsize=(13, 8), sharey="row", layout="constrained"
    )
    for column, factor in enumerate(factors):
        rows = [r for r in study["table"] if r["factor"] == factor]
        for row, (measure, label) in enumerate(measures):
            axis = axes[row][column]
            e = [r[measure] for r in rows]
            mean = np.array([v["mean"] for v in e])
            spread = [mean - [v["ci_low"] for v in e], np.array([v["ci_high"] for v in e]) - mean]
            axis.errorbar(range(len(rows)), mean, yerr=spread, color="#257de0", marker="o", ms=5, lw=1.8, capsize=2)
            axis.set_xticks(range(len(rows)), [f"{r['level']:g}" for r in rows])
            if column == 0:
                axis.set_ylabel(label)
        axes[-1][column].set_xlabel(names[factor])
    figure.suptitle(f"One factor changed at a time (mean and 95% interval, {len(study['seeds'])} seeds)",
                    x=0.01, ha="left", fontsize=12)  # fmt: skip
    save(figure, "market_study")


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def main() -> None:
    summary = read(RESULTS / "evaluation" / "summary.json")
    scenario_bars(summary, "pnl", "P&L per session, $", "pnl_by_scenario")
    scenario_bars(summary, "inventory_rms", "RMS inventory, shares", "inventory_by_scenario")
    scenario_bars(summary, "max_drawdown", "Maximum drawdown, $", "drawdown_by_scenario")
    equity(read(RESULTS / "evaluation" / "curves.json"), summary["scenarios"])
    hypotheses(summary)
    second = RESULTS / "evaluation_v2"
    if (second / "followup.json").exists():
        scenario_bars(read(second / "summary.json"), "pnl", "P&L per session, $", "pnl_by_scenario_v2")
        hypotheses(read(second / "summary.json"), "hypotheses_v2")
        versions(read(second / "followup.json"))
    learning_curves()
    market_study(read(RESULTS / "market_study" / "summary.json"))


if __name__ == "__main__":
    main()
