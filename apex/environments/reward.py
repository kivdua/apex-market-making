r"""Reward for the market-making policy.  Derivation: docs/reinforcement_learning.md.

.. math::
    r_t = \frac{\Delta W_t - \eta\,\max(0, q_{t-1}\Delta m_t) - \lambda_a A_t}{S}
          - \lambda_q (q_t/q_{max})^2 - \lambda_c \max(0, c_t - c_0) - P\,1[\text{suspended}]

:math:`\Delta W_t` is the change in marked equity and is already net of fees, so fees are
not charged twice.  The other terms only ever *subtract*, so a policy cannot earn reward
from anything except realised or marked profit.  Large losses are passed on in full: an
earlier version clipped each step, which hid crash losses from the policy.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from apex.config import RewardConfig, RiskConfig
from apex.risk.engine import RiskState
from apex.simulator.session import StepResult


@dataclass(frozen=True)
class RewardBreakdown:
    profit: float
    speculation: float
    adverse_selection: float
    inventory: float
    cancellation: float
    suspension: float
    total: float


class RewardModel:
    def __init__(self, config: RewardConfig, risk: RiskConfig) -> None:
        self._c = config
        self._risk = risk
        self._pending: deque[list[tuple[int, int, float]]] = deque()

    def reset(self) -> None:
        self._pending.clear()

    def __call__(self, step: StepResult) -> RewardBreakdown:
        c = self._c
        mid = step.observation.mid
        # Mark-outs are settled a fixed number of steps after the fill, using known prices.
        self._pending.append([(f.side, f.quantity, mid) for f in step.fills])
        loss = 0.0
        if len(self._pending) > c.adverse_selection_horizon:
            for side, quantity, mid_at_fill in self._pending.popleft():
                loss += max(0.0, -side * (mid - mid_at_fill)) * quantity

        profit = step.equity_change / c.scale
        speculation = -c.speculation_damping * max(0.0, step.inventory_before * step.mid_change) / c.scale
        adverse = -c.adverse_selection_penalty * loss / c.scale
        inventory = -c.inventory_penalty * (step.observation.inventory / self._risk.max_inventory) ** 2
        cancellation = -c.cancel_penalty * max(0, step.cancels - c.free_cancels_per_step)
        suspension = -c.suspension_penalty if step.risk_state is RiskState.SUSPENDED else 0.0
        total = profit + speculation + adverse + inventory + cancellation + suspension
        return RewardBreakdown(
            profit, speculation, adverse, inventory, cancellation, suspension, total
        )
