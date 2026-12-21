"""Deterministic inference with a trained PPO checkpoint."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from stable_baselines3 import PPO

from apex.controllers.base import Controller
from apex.environments.actions import ACTIONS, to_decision
from apex.perception.engine import FEATURE_NAMES, MarketPerception, Observation
from apex.types import QuoteDecision


class PPOController(Controller):
    name = "ppo"

    def __init__(self, checkpoint: str | Path) -> None:
        self.checkpoint = Path(checkpoint)
        torch.set_num_threads(1)  # tiny network: more threads only add contention
        self.model = PPO.load(self.checkpoint, device="cpu")
        shape = self.model.observation_space.shape
        if shape != (len(FEATURE_NAMES),) or getattr(self.model.action_space, "n", None) != len(ACTIONS):
            raise ValueError(f"{checkpoint} was trained with a different observation or action space")
        self.version = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()[:12]

    def decide(self, obs: Observation, perception: MarketPerception) -> QuoteDecision:
        action, _ = self.model.predict(perception.vector(obs), deterministic=True)
        return to_decision(int(action), obs)
