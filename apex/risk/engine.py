"""Risk engine: the only component able to authorise an order.

It does not import, call or trust any controller.  Every order needs an
:class:`ApprovedOrder` issued here, and the gateway redeems it exactly once.  A
controller that builds its own token, or reuses one, raises :class:`RiskBypassError`.
"""

from __future__ import annotations

import itertools
import numbers
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from enum import StrEnum

from apex.config import RiskConfig
from apex.types import BUY, NS, SELL, OrderRequest, WorkingOrder


class RiskState(StrEnum):
    NORMAL = "normal"
    STALE_DATA = "stale_data"
    DISCONNECTED = "disconnected"
    COOLDOWN = "cooldown"
    SUSPENDED = "suspended"


class RiskBypassError(RuntimeError):
    """An order reached the gateway without valid approval."""


@dataclass(frozen=True, slots=True)
class RiskEvent:
    time_ns: int
    rule: str
    action: str  # "reject", "clip", "cancel_all", "suspend", "resume", "breach"
    detail: str
    # True when a controller asked for something the limits forbid.  Clipping caused only by
    # a cancellation still in flight is not the controller's fault and is not counted.
    violation: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ApprovedOrder:
    token: int
    request: OrderRequest


class RiskEngine:
    def __init__(self, limits: RiskConfig) -> None:
        self.limits = limits
        self.state = RiskState.NORMAL
        self.events: list[RiskEvent] = []
        self.counts: Counter[str] = Counter()
        self.violations: Counter[str] = Counter()
        self.peak_equity: float | None = None
        self.drawdown = 0.0
        self._tokens = itertools.count(1)
        self._outstanding: dict[int, OrderRequest] = {}
        self._cooldown_until = 0
        self._over_limit = False

    @property
    def can_quote(self) -> bool:
        return self.state is RiskState.NORMAL

    # -- portfolio-level supervision -----------------------------------------------------
    def supervise(
        self, now_ns: int, equity: float, inventory: int, data_age_s: float,
        last_contact_ns: int | None,
    ) -> RiskState:  # fmt: skip
        """Update the state machine.  Runs every tick, before any controller is asked."""
        limits = self.limits
        self.peak_equity = equity if self.peak_equity is None else max(self.peak_equity, equity)
        self.drawdown = self.peak_equity - equity

        over = abs(inventory) > limits.max_inventory
        if over and not self._over_limit:
            self._log(now_ns, "inventory_breach", "breach", f"inventory {inventory}", True)
        self._over_limit = over

        if self.state is RiskState.SUSPENDED:
            return self.state
        if self.drawdown >= limits.max_drawdown:
            self._enter(now_ns, RiskState.SUSPENDED, "max_drawdown", "suspend",
                        f"drawdown {self.drawdown:.0f} >= {limits.max_drawdown:.0f}", True)  # fmt: skip
            return self.state

        silence = float("inf") if last_contact_ns is None else (now_ns - last_contact_ns) / NS
        if silence > limits.disconnect_after_s:
            if self.state is not RiskState.DISCONNECTED:
                self._enter(now_ns, RiskState.DISCONNECTED, "disconnection", "cancel_all",
                            f"no exchange message for {silence:.1f}s")  # fmt: skip
        elif self.state is RiskState.DISCONNECTED:
            self._cooldown_until = now_ns + int(limits.reconnect_cooldown_s * NS)
            self._enter(now_ns, RiskState.COOLDOWN, "reconnected", "cancel_all",
                        f"quoting resumes in {limits.reconnect_cooldown_s:.0f}s")  # fmt: skip
        elif self.state is RiskState.COOLDOWN and now_ns < self._cooldown_until:
            pass
        elif data_age_s > limits.max_data_age_s:
            if self.state is not RiskState.STALE_DATA:
                self._enter(now_ns, RiskState.STALE_DATA, "stale_data", "cancel_all",
                            f"book is {data_age_s:.1f}s old")  # fmt: skip
        elif self.state is not RiskState.NORMAL:
            self._enter(now_ns, RiskState.NORMAL, "recovered", "resume", "quoting allowed")
        return self.state

    # -- order-level checks --------------------------------------------------------------
    def review(
        self, now_ns: int, request: OrderRequest, *, inventory: int, mid: float,
        working: Iterable[WorkingOrder],
    ) -> ApprovedOrder | None:  # fmt: skip
        """Approve, shrink or reject one order.  Cancellations never need approval."""
        limits = self.limits
        problem = self._malformed(request)
        if problem:
            return self._reject(now_ns, "malformed_order", problem)

        liquidating = request.purpose == "liquidate"
        if not self.can_quote and not (liquidating and self.state is RiskState.SUSPENDED):
            return self._reject(now_ns, "trading_halted", f"state is {self.state}")
        if request.quantity > limits.max_order_size:
            return self._reject(
                now_ns, "max_order_size", f"{request.quantity} > {limits.max_order_size}"
            )
        # An order further through the market than the collar is almost certainly an error.
        if abs(request.price - mid) > limits.price_collar_ticks:
            return self._reject(now_ns, "price_collar", f"price {request.price}, mid {mid:.1f}")

        orders = list(working)
        reducing = request.purpose in ("reduce", "liquidate")
        if reducing and request.side * inventory >= 0:
            return self._reject(now_ns, "reduce_only", "order would not reduce inventory")

        # Worst case: every live order on this side fills, including those being cancelled.
        same_side = [o for o in orders if o.side == request.side]
        position = request.side * inventory
        room = limits.max_inventory - position - sum(o.remaining for o in same_side)
        room_settled = limits.max_inventory - position - sum(
            o.remaining for o in same_side if not o.cancel_requested
        )
        quantity = min(request.quantity, room)
        if reducing:
            quantity = min(quantity, abs(inventory))
        if quantity < request.quantity and room < request.quantity:
            blamed = room_settled < request.quantity
            rule = "max_inventory" if blamed else "max_inventory_in_flight"
            detail = f"asked {request.quantity}, room {max(room, 0)}"
            if quantity <= 0:
                return self._reject(now_ns, rule, detail, blamed)
            self._log(now_ns, rule, "clip", detail, blamed)

        if not reducing:
            def exposure(live: list[WorkingOrder]) -> float:
                return (abs(inventory) + sum(o.remaining for o in live)) * mid

            free = int((limits.max_open_exposure - exposure(orders)) // mid)
            if free < quantity:
                settled = [o for o in orders if not o.cancel_requested]
                blamed = (limits.max_open_exposure - exposure(settled)) // mid < quantity
                rule = "max_exposure" if blamed else "max_exposure_in_flight"
                detail = f"asked {quantity}, room {max(free, 0)}"
                quantity = free
                if quantity <= 0:
                    return self._reject(now_ns, rule, detail, blamed)
                self._log(now_ns, rule, "clip", detail, blamed)

        approved = OrderRequest(request.side, int(quantity), int(request.price), request.purpose)
        token = next(self._tokens)
        self._outstanding[token] = approved
        return ApprovedOrder(token, approved)

    def redeem(self, order: ApprovedOrder) -> None:
        """Called by the gateway.  Each token is valid once, for exactly the approved order."""
        expected = self._outstanding.pop(getattr(order, "token", -1), None)
        if expected is None or expected != order.request:
            raise RiskBypassError("order was not approved by the risk engine")

    def report_fault(self, now_ns: int, detail: str) -> None:
        """A controller raised an exception or returned something that is not a decision."""
        self._log(now_ns, "controller_fault", "reject", detail, True)

    # -- helpers -------------------------------------------------------------------------
    @staticmethod
    def _malformed(request: OrderRequest) -> str | None:
        if request.side not in (BUY, SELL):
            return f"side {request.side!r}"
        for name in ("quantity", "price"):
            value = getattr(request, name)
            if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
                return f"{name} {value!r}"
        if request.purpose not in ("quote", "reduce", "liquidate"):
            return f"purpose {request.purpose!r}"
        return None

    def _reject(
        self, now: int, rule: str, detail: str, violation: bool = True
    ) -> ApprovedOrder | None:
        """Log the refusal and return the 'no approval' result."""
        self._log(now, rule, "reject", detail, violation)
        return None

    def _enter(
        self, now: int, state: RiskState, rule: str, action: str, detail: str,
        violation: bool = False,
    ) -> None:  # fmt: skip
        self.state = state
        self._log(now, rule, action, detail, violation)

    def _log(
        self, now: int, rule: str, action: str, detail: str, violation: bool = False
    ) -> None:
        self.events.append(RiskEvent(int(now), rule, action, detail, violation))
        self.counts[rule] += 1
        if violation:
            self.violations[rule] += 1
