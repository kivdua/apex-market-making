from __future__ import annotations

from pathlib import Path

from apex.config import REPO_ROOT, ApexConfig
from apex.controllers.base import Controller
from apex.controllers.mpc import HybridController, MPCController
from apex.controllers.rule_based import RuleBasedController

STRATEGIES = ("rule", "ppo", "mpc", "hybrid")
HYBRID_V1 = {"tracking_weight": 2400.0, "risk_softening": 0.75, "withdrawal": "soft"}
DEFAULT_CHECKPOINT = REPO_ROOT / "results" / "models" / "ppo_final.zip"


def make_controller(name: str, config: ApexConfig, checkpoint: str | Path | None = None) -> Controller:
    if name == "rule":
        return RuleBasedController(config.rule, config.risk)
    mpc_args = (config.mpc, config.risk, config.session, config.costs.maker_fee, config.costs.taker_fee)
    if name == "mpc":
        return MPCController(*mpc_args)
    if name == "hybrid_v1":  # the first published design, kept for comparison
        return make_controller("hybrid", config.with_updates(hybrid=HYBRID_V1), checkpoint)
    if name in ("ppo", "hybrid"):
        from apex.controllers.rl import PPOController  # torch is slow to import

        path = Path(checkpoint or DEFAULT_CHECKPOINT)
        if not path.exists():
            raise FileNotFoundError(f"no checkpoint at {path}; run `python -m apex.training.train`")
        policy = PPOController(path)
        return policy if name == "ppo" else HybridController(policy, config.hybrid, *mpc_args)
    raise ValueError(f"unknown strategy {name!r}; choose from {STRATEGIES}")
