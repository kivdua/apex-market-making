"""Typed configuration for every APEX component.

All prices are integer **cents** (one tick = one cent, as in ABIDES), all volumes are
shares, and all durations are seconds unless the field name says otherwise.  The models
are immutable and reject unknown keys, so a typo in a YAML file is an error rather than
a silently ignored setting.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class MarketConfig(_Model):
    """Background population and exchange parameters."""

    symbol: Literal["ABM"] = "ABM"  # ABIDES hard-codes "ABM" in ExchangeAgent termination code
    initial_price: int = Field(100_000, gt=0)
    # Fundamental value: Ornstein-Uhlenbeck around `initial_price`, on a fixed time grid.
    fundamental_vol: float = Field(4.0, ge=0, description="cents per sqrt(second)")
    fundamental_reversion: float = Field(1e-4, ge=0, description="per second")
    fundamental_grid_ms: int = Field(100, gt=0)

    # Population.  Rates are per second for the whole group.
    noise_rate: float = Field(0.6, ge=0)
    n_value: int = Field(40, ge=0)
    value_rate: float = Field(1.2, ge=0)
    value_urgency_ticks: float = Field(
        20.0, gt=0, description="mispricing beyond which value agents trade larger and deeper"
    )
    value_obs_variance: float = Field(50.0, gt=0, description="cents^2 observation noise")
    n_zero_intelligence: int = Field(40, ge=0)
    zi_rate: float = Field(3.0, ge=0)
    zi_min_offset: int = Field(8, ge=0, description="edge demanded by passive ZI orders, ticks")
    zi_offset_mean: float = Field(12.0, gt=0, description="mean depth beyond the minimum, ticks")
    zi_market_prob: float = Field(0.08, ge=0, le=1)
    n_momentum: int = Field(2, ge=0)
    momentum_period: float = Field(6.0, gt=0)
    n_mean_reversion: int = Field(5, ge=0)
    mean_reversion_period: float = Field(6.0, gt=0)
    mean_reversion_threshold: float = Field(6.0, gt=0, description="ticks from slow EWMA")
    n_market_makers: int = Field(1, ge=0)
    mm_period: float = Field(5.0, gt=0)
    mm_levels: int = Field(5, gt=0)
    mm_pov: float = Field(0.05, gt=0)
    mm_min_size: int = Field(100, gt=0)
    mm_window: int = Field(10, gt=0, description="quoted spread of competing makers, ticks")
    mm_level_ticks: int = Field(3, gt=0)
    order_size_scale: float = Field(0.5, gt=0)

    # Network.
    background_latency_ms: tuple[float, float] = (0.5, 13.0)
    latency_jitter: float = Field(0.1, ge=0, description="mean exponential jitter / base latency")


class CostConfig(_Model):
    """Transaction costs in cents per share; positive numbers are costs."""

    maker_fee: float = 0.05
    taker_fee: float = 0.30


class SessionConfig(_Model):
    warmup_s: int = Field(330, ge=30, description="market runs before APEX may trade")
    horizon_s: int = Field(1800, gt=0, description="APEX trading horizon")
    decision_interval_s: float = Field(1.0, gt=0)
    initial_cash: float = Field(100_000_000.0, gt=0, description="cents; $1,000,000")
    agent_latency_ms: float = Field(1.0, ge=0, description="one-way APEX to exchange latency")
    book_depth: int = Field(10, gt=0)


class RiskConfig(_Model):
    """Hard limits enforced outside every controller."""

    max_inventory: int = Field(300, gt=0)
    max_order_size: int = Field(100, gt=0)
    max_open_exposure: float = Field(
        50_000_000.0, gt=0, description="cents: (|inventory| + open order shares) * mid"
    )
    max_drawdown: float = Field(40_000.0, gt=0, description="cents, from the session equity peak")
    price_collar_ticks: int = Field(200, gt=0)
    max_data_age_s: float = Field(2.5, gt=0)
    disconnect_after_s: float = Field(5.0, gt=0)
    reconnect_cooldown_s: float = Field(3.0, ge=0)

    @model_validator(mode="after")
    def _ordering(self) -> RiskConfig:
        if self.disconnect_after_s < self.max_data_age_s:
            raise ValueError("disconnect_after_s must be >= max_data_age_s")
        return self


class Window(_Model):
    """A period measured from the start of APEX trading (after warm-up)."""

    start_s: float = Field(ge=0)
    duration_s: float = Field(gt=0)

    @property
    def end_s(self) -> float:
        return self.start_s + self.duration_s


class PriceShock(Window):
    """Fundamental value moves by `size` cents, linearly over the window."""

    size: float
    liquidation_shares: int = Field(0, ge=0, description="forced seller (or buyer) flow")


class VolatilityRegime(Window):
    multiplier: float = Field(gt=0)


class LiquidityWithdrawal(Window):
    """Competing market makers and a share of passive ZI flow leave the market."""

    zi_participation: float = Field(0.25, ge=0, le=1)


class LatencySpike(Window):
    agent_extra_ms: float = Field(0.0, ge=0)
    background_extra_ms: float = Field(0.0, ge=0)


class ExchangeOutage(Window):
    """Gateway stops responding.  Inbound messages are held and replayed on recovery."""


class ScenarioConfig(_Model):
    """One digital-twin experiment: the base market plus overrides and timed events."""

    name: str
    description: str = ""
    split: Literal["train", "eval"] = "eval"
    market_overrides: dict[str, Any] = Field(default_factory=dict)
    shocks: tuple[PriceShock, ...] = ()
    volatility: tuple[VolatilityRegime, ...] = ()
    liquidity: tuple[LiquidityWithdrawal, ...] = ()
    latency: tuple[LatencySpike, ...] = ()
    outages: tuple[ExchangeOutage, ...] = ()

    def apply(self, market: MarketConfig) -> MarketConfig:
        return MarketConfig(**{**market.model_dump(), **self.market_overrides})


class RewardConfig(_Model):
    """Coefficients of the reward in docs/reinforcement_learning.md.

    The shaping terms are deliberately small.  With damping 0.5 the best policy was never to
    quote: on zero-mean price moves the damping term costs ``eta |q| sigma / sqrt(2 pi)``
    per step, far more than a market maker earns.  Rewards are not clipped, because clipping
    hid crash losses and made carrying a large position look profitable.  ``tests/integration/test_reward_ranking.py``
    keeps the reward consistent with profit minus drawdown.
    """

    inventory_penalty: float = Field(0.2, ge=0, description="on (q / q_max)^2, reward units")
    speculation_damping: float = Field(0.05, ge=0, le=1, description="share of inventory gains removed")
    adverse_selection_penalty: float = Field(0.05, ge=0)
    adverse_selection_horizon: int = Field(5, gt=0, description="decision steps")
    cancel_penalty: float = Field(0.005, ge=0, description="per cancellation beyond the free allowance")
    free_cancels_per_step: int = Field(1, ge=0)
    suspension_penalty: float = Field(10.0, ge=0)
    scale: float = Field(100.0, gt=0, description="cents per reward unit")


class MPCConfig(_Model):
    horizon: int = Field(15, ge=2)
    dt_s: float = Field(2.0, gt=0)
    quote_size: int = Field(50, gt=0)
    risk_aversion: float = Field(2e-4, ge=0, description="gamma, 1/cents")
    terminal_penalty: float = Field(2e-3, ge=0, description="cents per share^2")
    min_half_spread: float = Field(1.0, ge=0)
    max_half_spread: float = Field(12.0, gt=0)
    inventory_buffer: int = Field(50, ge=0, description="margin inside the hard limit, shares")
    max_reduce_rate: float = Field(20.0, ge=0, description="aggressive shares per second")
    alpha_decay: float = Field(0.7, ge=0, le=1)
    smoothing: float = Field(0.05, ge=0, description="penalty on intensity changes")
    slack_penalty: float = Field(50.0, gt=0, description="cents per share outside the soft band")
    # Fitted by scripts/calibrate_fill_model.py on training seeds only.
    fill_intensity: float = Field(1.0, gt=0, description="A: size-weighted fills per second")
    fill_decay: float = Field(0.15, gt=0, description="k: per tick")
    alpha_microprice: float = 0.0
    alpha_flow: float = 0.0
    adverse_selection: float = Field(0.0, description="xi: expected mark-out loss per fill, ticks")


class HybridConfig(_Model):
    tracking_weight: float = Field(
        20.0, ge=0, description="cents per second lost for a full-scale departure from RL"
    )
    risk_softening: float = Field(0.75, ge=0, le=1, description="tracking weight lost at the limit")
    withdrawal: Literal["soft", "adding", "strict"] = Field(
        "strict", description="when the policy's 'no quote' binds: never, if it adds inventory, always"
    )


class RuleConfig(_Model):
    half_spread: float = Field(3.0, gt=0)
    skew_ticks: float = Field(3.0, ge=0, description="quote shift at maximum inventory")
    quote_size: int = Field(50, gt=0)
    vol_multiplier: float = Field(1.0, ge=0)


class ApexConfig(_Model):
    market: MarketConfig = MarketConfig()
    session: SessionConfig = SessionConfig()
    costs: CostConfig = CostConfig()
    risk: RiskConfig = RiskConfig()
    reward: RewardConfig = RewardConfig()
    mpc: MPCConfig = MPCConfig()
    hybrid: HybridConfig = HybridConfig()
    rule: RuleConfig = RuleConfig()

    def digest(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def with_updates(self, **sections: dict[str, Any]) -> ApexConfig:
        """Return a validated copy with some fields of some sections replaced."""
        data = self.model_dump()
        for section, values in sections.items():
            if section not in data:
                raise KeyError(f"unknown config section {section!r}")
            data[section].update(values)
        return ApexConfig(**data)


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


def load_config(path: str | Path | None = None) -> ApexConfig:
    """Load a config file on top of ``configs/calibrated.yaml`` (fitted and tuned values)."""
    merged: dict[str, Any] = {}
    calibrated = CONFIG_DIR / "calibrated.yaml"
    for source in (calibrated, Path(path) if path else CONFIG_DIR / "default.yaml"):
        if source == calibrated and not source.exists():
            continue
        for section, values in _read_yaml(source).items():
            merged.setdefault(section, {}).update(values or {})
    return ApexConfig(**merged)


def load_scenario(name_or_path: str | Path) -> ScenarioConfig:
    path = Path(name_or_path)
    if path.suffix not in {".yaml", ".yml"}:
        if not str(name_or_path).replace("_", "").isalnum():
            raise ValueError(f"invalid scenario name {name_or_path!r}")
        path = CONFIG_DIR / "scenarios" / f"{name_or_path}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"unknown scenario {name_or_path!r}")
    return ScenarioConfig(**_read_yaml(path))


def list_scenarios() -> list[ScenarioConfig]:
    return [load_scenario(p) for p in sorted((CONFIG_DIR / "scenarios").glob("*.yaml"))]
