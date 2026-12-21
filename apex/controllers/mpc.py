r"""Model predictive control of quotes.  Full derivation: docs/mpc.md.

At every decision the controller solves, over ``N`` stages of length ``dt``,

.. math::
    \max_{u^b,u^a,m^b,m^s,s}\; \sum_{k=0}^{N-1} \Delta\Big[
        u^b_k(\delta(u^b_k)-c) + u^a_k(\delta(u^a_k)-c) - \kappa(m^b_k+m^s_k)
        + \mu_k q_{k} - \tfrac{\gamma\sigma^2}{2} q_{k+1}^2 - \rho_s s_k\Big]
        - \phi q_N^2 - R(\Delta u)

subject to ``q[k+1] = q[k] + dt (ub - ua + mb - ms)`` and ``|q[k]| <= Q + s[k]``.

The decision variable is the expected fill intensity ``u`` instead of the quote offset.
With ``lambda(d) = A exp(-k d)``, offset and intensity map one-to-one,
``d(u) = ln(A/u)/k``, and spread revenue ``u d(u)`` is concave in ``u``.  The dynamics are
then linear and the whole problem convex, so a local solution is the global one.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import casadi as ca
import numpy as np

from apex.config import HybridConfig, MPCConfig, RiskConfig, SessionConfig
from apex.controllers.base import Controller
from apex.perception.engine import MarketPerception, Observation
from apex.types import QuoteDecision

Q_SCALE = 100.0  # shares per internal inventory unit, for conditioning


@dataclass(frozen=True)
class Reference:
    """Stage-zero intensities proposed by a higher-level policy (hybrid mode)."""

    bid: float
    ask: float
    reduce_rate: float
    weight: float
    close_bid: bool = False  # hard constraint: no bid at the first stage
    close_ask: bool = False


@dataclass(frozen=True)
class Solution:
    success: bool
    status: str
    bid_intensity: np.ndarray
    ask_intensity: np.ndarray
    buy_rate: np.ndarray
    sell_rate: np.ndarray
    inventory: np.ndarray  # predicted path, N + 1 values
    slack: np.ndarray
    objective: float  # predicted value, cents
    solve_ms: float


class MarketMakingMPC:
    """The optimisation problem, built once and re-solved with new parameters."""

    PARAMETERS = ("q0", "sigma", "taker_cost", "drift", "ref_bid", "ref_ask", "ref_reduce",
                  "ref_weight", "reduce_sign")  # fmt: skip

    def __init__(self, config: MPCConfig, risk: RiskConfig, maker_fee: float, taker_fee: float) -> None:
        self.config = c = config
        self.risk = risk
        self.taker_fee = taker_fee
        self.soft_limit = max(1.0, risk.max_inventory - c.inventory_buffer)
        self.u_min = self.intensity(c.max_half_spread)
        self.u_max = self.intensity(c.min_half_spread)
        n = c.horizon

        ub, ua = ca.SX.sym("ub", n), ca.SX.sym("ua", n)
        mb, ms = ca.SX.sym("mb", n), ca.SX.sym("ms", n)
        q, s = ca.SX.sym("q", n + 1), ca.SX.sym("s", n)
        p = ca.SX.sym("p", len(self.PARAMETERS))
        q0, sigma, taker, drift, rb, ra, rm, rw, sign = ca.vertsplit(p)

        unit_cost = maker_fee + c.adverse_selection
        value: Any = 0
        constraints = [q[0] - q0 / Q_SCALE]
        for k in range(n):
            spread_income = sum(
                u * (ca.log(c.fill_intensity / u) / c.fill_decay - unit_cost) for u in (ub[k], ua[k])
            )
            carry = drift * c.alpha_decay**k * q[k] * Q_SCALE
            variance = c.risk_aversion / 2 * sigma**2 * (q[k + 1] * Q_SCALE) ** 2
            value += c.dt_s * (
                spread_income - taker * (mb[k] + ms[k]) + carry - variance
                - c.slack_penalty * s[k] * Q_SCALE
            )  # fmt: skip
            step = c.dt_s * (ub[k] - ua[k] + mb[k] - ms[k])
            constraints.append(q[k + 1] - q[k] - step / Q_SCALE)
        value -= c.terminal_penalty * (q[n] * Q_SCALE) ** 2
        value -= c.smoothing * (ca.sumsqr(ca.diff(ub)) + ca.sumsqr(ca.diff(ua)))
        # Hybrid mode: stay close to the policy's proposal at the first stage.  Departures
        # are measured as a fraction of the feasible range, so the weight has clear units.
        full_u, full_m = self.u_max, max(c.max_reduce_rate, 1e-9)
        value -= rw * c.dt_s * (
            ((ub[0] - rb) / full_u) ** 2 + ((ua[0] - ra) / full_u) ** 2
            + (((mb[0] - ms[0]) - sign * rm) / full_m) ** 2
        )  # fmt: skip
        limit = self.soft_limit / Q_SCALE
        upper = [q[k + 1] - s[k] - limit for k in range(n)]
        lower = [-q[k + 1] - s[k] - limit for k in range(n)]

        w = ca.vertcat(ub, ua, mb, ms, q, s)
        g = ca.vertcat(*constraints, *upper, *lower)
        self._n = n
        self._lbg = np.concatenate([np.zeros(n + 1), np.full(2 * n, -np.inf)])
        self._ubg = np.zeros(3 * n + 1)
        options: dict[str, Any] = {
            "print_time": False, "error_on_fail": False,
            "ipopt": {"print_level": 0, "sb": "yes", "max_iter": 60, "tol": 1e-6,
                      "warm_start_init_point": "yes", "mu_init": 1e-3},
        }  # fmt: skip
        self._solver = ca.nlpsol("mpc", "ipopt", {"x": w, "p": p, "f": -value, "g": g}, options)
        self._warm: np.ndarray | None = None

    # -- fill model ----------------------------------------------------------------------
    def intensity(self, offset: float) -> float:
        """Expected filled shares per second for a quote ``offset`` ticks from the mid."""
        return self.config.fill_intensity * math.exp(-self.config.fill_decay * offset)

    def offset(self, intensity: float) -> float:
        return math.log(self.config.fill_intensity / intensity) / self.config.fill_decay

    def reset(self) -> None:
        self._warm = None

    def solve(
        self, inventory: float, sigma: float, spread: float, drift: float = 0.0,
        reference: Reference | None = None,
    ) -> Solution:  # fmt: skip
        n, c = self._n, self.config
        taker = spread / 2 + self.taker_fee
        ref = reference or Reference(0.0, 0.0, 0.0, 0.0)
        sign = -1.0 if inventory > 0 else 1.0
        parameters = [inventory, sigma, taker, drift, ref.bid, ref.ask, ref.reduce_rate, ref.weight, sign]

        lbx = np.concatenate([np.full(2 * n, self.u_min), np.zeros(2 * n), np.full(n + 1, -np.inf), np.zeros(n)])
        ubx = np.concatenate([
            np.full(2 * n, self.u_max), np.full(2 * n, c.max_reduce_rate), np.full(n + 1, np.inf),
            np.full(n, np.inf),
        ])  # fmt: skip
        # Aggressive orders may only reduce inventory.
        ubx[(2 * n if inventory >= 0 else 3 * n) : (3 * n if inventory >= 0 else 4 * n)] = 0.0
        # Fills are lumpy although the model is continuous: close a side at the first stage
        # if one complete fill there would cross the hard limit.
        if ref.close_bid or inventory + c.quote_size > self.risk.max_inventory:
            ubx[0] = self.u_min
        if ref.close_ask or -inventory + c.quote_size > self.risk.max_inventory:
            ubx[n] = self.u_min

        start = self._initial_guess(inventory) if self._warm is None else self._warm.copy()
        start = np.clip(start, lbx, ubx)
        began = time.perf_counter()
        result = self._solver(x0=start, p=parameters, lbx=lbx, ubx=ubx, lbg=self._lbg, ubg=self._ubg)
        elapsed = (time.perf_counter() - began) * 1000
        stats = self._solver.stats()
        x = np.asarray(result["x"]).ravel()
        success = bool(stats["success"]) and bool(np.all(np.isfinite(x)))
        self._warm = x if success else None
        return Solution(
            success, str(stats["return_status"]), x[:n], x[n : 2 * n], x[2 * n : 3 * n],
            x[3 * n : 4 * n], x[4 * n : 5 * n + 1] * Q_SCALE, x[5 * n + 1 :] * Q_SCALE,
            -float(result["f"]), elapsed,
        )  # fmt: skip

    def _initial_guess(self, inventory: float) -> np.ndarray:
        n = self._n
        middle = np.full(2 * n, math.sqrt(self.u_min * self.u_max))
        path = np.full(n + 1, inventory / Q_SCALE)
        slack = np.full(n, max(0.0, abs(inventory) - self.soft_limit) / Q_SCALE + 1e-3)
        return np.concatenate([middle, np.zeros(2 * n), path, slack])


class MPCController(Controller):
    name = "mpc"

    def __init__(
        self, config: MPCConfig, risk: RiskConfig, session: SessionConfig, maker_fee: float,
        taker_fee: float,
    ) -> None:  # fmt: skip
        self.mpc = MarketMakingMPC(config, risk, maker_fee, taker_fee)
        self._interval = session.decision_interval_s
        self.solve_times_ms: list[float] = []
        self.failures = 0

    def reset(self) -> None:
        self.mpc.reset()
        self.solve_times_ms = []
        self.failures = 0

    def drift(self, obs: Observation) -> float:
        """Short-term drift forecast (ticks per second), linear in two book signals."""
        c = self.mpc.config
        return c.alpha_microprice * (obs.microprice - obs.mid) + c.alpha_flow * obs.flow_imbalance

    def optimise(self, obs: Observation, reference: Reference | None = None) -> Solution:
        solution = self.mpc.solve(
            obs.inventory, max(obs.volatility, 0.5), obs.spread, self.drift(obs), reference
        )
        self.solve_times_ms.append(solution.solve_ms)
        self.failures += not solution.success
        return solution

    def decide(self, obs: Observation, perception: MarketPerception) -> QuoteDecision:
        return self.to_decision(obs, self.optimise(obs), "optimise")

    def to_decision(self, obs: Observation, solution: Solution, label: str) -> QuoteDecision:
        """Apply only the first stage, then re-plan next time (receding horizon)."""
        if not solution.success:
            return QuoteDecision.withdraw("solver_failure")
        mpc, size = self.mpc, self.mpc.config.quote_size
        closed = mpc.u_min * 1.02  # an intensity at its floor means "do not quote this side"
        bid, ask = float(solution.bid_intensity[0]), float(solution.ask_intensity[0])
        bid_offset = mpc.offset(bid) if bid > closed else None
        ask_offset = mpc.offset(ask) if ask > closed else None
        rate = float(solution.sell_rate[0] if obs.inventory > 0 else solution.buy_rate[0])
        reduce = min(abs(obs.inventory), round(rate * self._interval))
        return QuoteDecision.from_offsets(
            obs.mid, bid_offset, ask_offset, size, size, reduce=reduce, label=label,
            diagnostics={
                "bid_offset": bid_offset, "ask_offset": ask_offset,
                "predicted_inventory": float(solution.inventory[-1]),
                "solve_ms": round(solution.solve_ms, 2),
            },
        )  # fmt: skip


class HybridController(MPCController):
    """RL proposes, MPC disposes.  See docs/hybrid.md.

    The policy's quotes enter the MPC as a first-stage reference.  The solver departs from
    it only where predicted spread income, inventory risk or a constraint outweighs the
    tracking term, and that term weakens as inventory approaches the limit.

    A side the policy withdraws is a hard constraint, not a target.  "Do not quote" has no
    equivalent intensity: as a target it became a wide quote, which a crash fills at once.
    """

    name = "hybrid"

    def __init__(self, policy: Controller, hybrid: HybridConfig, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.policy = policy
        self._hybrid = hybrid
        self._max_inventory = self.mpc.risk.max_inventory
        self.version = policy.version

    def reset(self) -> None:
        super().reset()
        self.policy.reset()

    def decide(self, obs: Observation, perception: MarketPerception) -> QuoteDecision:
        proposal = self.policy.decide(obs, perception)
        solution = self.optimise(obs, self._reference(obs, proposal))
        decision = self.to_decision(obs, solution, f"rl:{proposal.label}")
        decision.diagnostics["proposed_bid"] = proposal.bid_price
        decision.diagnostics["proposed_ask"] = proposal.ask_price
        return decision

    def _reference(self, obs: Observation, proposal: QuoteDecision) -> Reference:
        mpc = self.mpc
        size_ratio = max(proposal.bid_size, proposal.ask_size) / mpc.config.quote_size

        def intensity(offset: float | None) -> float:
            if offset is None:
                return mpc.u_min
            return float(np.clip(mpc.intensity(offset) * size_ratio, mpc.u_min, mpc.u_max))

        bid = None if proposal.bid_price is None else obs.mid - proposal.bid_price
        ask = None if proposal.ask_price is None else proposal.ask_price - obs.mid
        usage = min(1.0, abs(obs.inventory) / self._max_inventory)
        weight = self._hybrid.tracking_weight * (1 - self._hybrid.risk_softening * usage)
        rate = min(proposal.reduce / self._interval, mpc.config.max_reduce_rate)
        mode = self._hybrid.withdrawal
        # "adding": a veto may stop the position growing but never block a quote that shrinks it.
        bid_may_close = mode == "strict" or (mode == "adding" and obs.inventory >= 0)
        ask_may_close = mode == "strict" or (mode == "adding" and obs.inventory <= 0)
        return Reference(intensity(bid), intensity(ask), rate, weight,
                         bid is None and bid_may_close, ask is None and ask_may_close)  # fmt: skip
