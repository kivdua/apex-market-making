"""Runs strategies through sessions, serially or on a process pool."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from apex.config import ApexConfig, ScenarioConfig
from apex.controllers.base import Controller
from apex.controllers.factory import make_controller
from apex.evaluation.metrics import compute_metrics
from apex.simulator.session import TradingSession
from apex.types import QuoteDecision

log = logging.getLogger(__name__)


def safe_decide(controller: Controller, session: TradingSession) -> QuoteDecision:
    """A crashing controller must not take the risk engine down with it."""
    try:
        return controller.decide(session.observation, session.perception)
    except Exception as error:
        log.exception("controller %s failed", controller.name)
        session.risk.report_fault(session.now_ns, f"{type(error).__name__}: {error}")
        return QuoteDecision.withdraw("fault")


@dataclass(frozen=True)
class Job:
    strategy: str
    scenario: ScenarioConfig
    seed: int
    config: ApexConfig
    checkpoint: str | None = None
    keep_curve: bool = False
    tag: str = ""


def run_session(controller: Controller, session: TradingSession) -> TradingSession:
    controller.reset()
    while not session.done:
        session.step(safe_decide(controller, session))
    return session


def run_job(job: Job) -> dict[str, Any]:
    began = time.perf_counter()
    controller = make_controller(job.strategy, job.config, job.checkpoint)
    session = run_session(controller, TradingSession(job.config, job.scenario, job.seed))
    row: dict[str, Any] = {
        "strategy": job.strategy, "scenario": job.scenario.name, "seed": job.seed, "tag": job.tag,
        "config_digest": job.config.digest(), "agent_version": controller.version,
        **compute_metrics(session),
    }  # fmt: skip
    solves = getattr(controller, "solve_times_ms", None)
    row["decision_ms_p95"] = float(np.percentile(solves, 95)) if solves else float("nan")
    row["solver_failures"] = int(getattr(controller, "failures", 0))
    row["wall_s"] = time.perf_counter() - began
    if job.keep_curve:
        initial = job.config.session.initial_cash
        row["curve"] = {
            "t": [r["t"] for r in session.records],
            "pnl": [(r["cash"] + r["inventory"] * r["true_mid"] - initial) / 100 for r in session.records],
            "inventory": [r["inventory"] for r in session.records],
            "mid": [r["true_mid"] for r in session.records],
        }
    return row


def run_jobs(
    jobs: Sequence[Job], workers: int = 10, on_result: Callable[[int, int], None] | None = None
) -> list[dict[str, Any]]:
    """Results come back in job order, whatever order they finish in."""
    if workers <= 1:
        return [run_job(job) for job in jobs]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(workers) as pool:
        results: Iterable[dict[str, Any]] = pool.map(run_job, jobs)
        for done, row in enumerate(results, 1):
            rows.append(row)
            if on_result:
                on_result(done, len(jobs))
    return rows
