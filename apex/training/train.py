"""Train the PPO market maker.

    python -m apex.training.train --run-id my_run

Everything lands in ``results/training/<run-id>/``: the exact configuration, a
``progress.jsonl`` the dashboard tails, every checkpoint, and ``best.zip``, which is
chosen by a utility on *validation* seeds and never by test results.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from pydantic import Field
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

from apex.config import CONFIG_DIR, REPO_ROOT, ApexConfig, _Model, _read_yaml, load_config
from apex.environments.market_making import MarketMakingEnv
from apex.evaluation.runner import Job, run_job
from apex.logging_setup import configure_logging
from apex.twin.sampling import sample_training_scenario
from apex.twin.seeds import seeds

log = logging.getLogger(__name__)
TRAINING_DIR = REPO_ROOT / "results" / "training"
RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class TrainingConfig(_Model):
    total_timesteps: int = Field(3_000_000, ge=1)
    n_envs: int = Field(10, ge=1, le=64)
    seed: int = Field(11, ge=0)
    horizon_s: int = Field(600, ge=30)
    n_steps: int = Field(512, ge=8)
    batch_size: int = Field(1024, ge=8)
    n_epochs: int = Field(8, ge=1)
    learning_rate: float = Field(3e-4, gt=0)
    gamma: float = Field(0.99, gt=0, le=1)
    gae_lambda: float = Field(0.95, gt=0, le=1)
    clip_range: float = Field(0.2, gt=0)
    ent_coef: float = Field(0.01, ge=0)
    vf_coef: float = Field(0.5, ge=0)
    max_grad_norm: float = Field(0.5, gt=0)
    hidden_sizes: tuple[int, ...] = (64, 64)
    eval_every: int = Field(250_000, ge=1)
    eval_sessions: int = Field(20, ge=1)


def load_training_config(path: str | Path | None = None, **overrides: Any) -> TrainingConfig:
    data = _read_yaml(Path(path) if path else CONFIG_DIR / "training.yaml")
    data.update({k: v for k, v in overrides.items() if v is not None})
    return TrainingConfig(**data)


def utility(row: dict[str, Any]) -> float:
    """Selection criterion shared by checkpoint choice and rule/MPC tuning: dollars earned
    minus the worst drawdown suffered on the way."""
    return row["pnl"] - row["max_drawdown"]


def validation_jobs(config: ApexConfig, checkpoint: Path, n: int) -> list[Job]:
    rng = np.random.default_rng(12345)  # the same scenarios for every checkpoint
    horizon = config.session.horizon_s
    return [
        Job("ppo", sample_training_scenario(rng, horizon), seed, config, str(checkpoint))
        for seed in seeds("validation", n)
    ]


class ProgressCallback(BaseCallback):
    """Logs training metrics, writes checkpoints and scores them on validation seeds."""

    def __init__(
        self, run_dir: Path, apex: ApexConfig, training: TrainingConfig, pool: ProcessPoolExecutor
    ) -> None:
        super().__init__()
        self._dir = run_dir
        self._apex = apex
        self._training = training
        self._pool = pool
        self._next_eval = training.eval_every
        self._began = time.time()
        self._episodes = 0
        self._recent: list[tuple[float, int]] = []
        self.best_score = -np.inf

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode" in info:
                self._episodes += 1
                self._recent.append((float(info["episode"]["r"]), int(info["episode"]["l"])))
        return not (self._dir / "STOP").exists()

    def _on_rollout_end(self) -> None:
        logged = self.model.logger.name_to_value  # losses from the previous update
        entry = {
            "kind": "rollout",
            "episode_reward": float(np.mean([r for r, _ in self._recent])) if self._recent else None,
            "episode_length": float(np.mean([n for _, n in self._recent])) if self._recent else None,
        }
        for key in ("approx_kl", "entropy_loss", "value_loss", "policy_gradient_loss",
                    "explained_variance", "clip_fraction"):  # fmt: skip
            value = logged.get(f"train/{key}")
            entry[key] = float(value) if value is not None and np.isfinite(value) else None
        self._recent = []
        self._write(entry)
        if self.num_timesteps >= self._next_eval:
            self._next_eval += self._training.eval_every
            self.evaluate()

    def evaluate(self) -> None:
        path = self._dir / "checkpoints" / f"step_{self.num_timesteps:09d}.zip"
        self.model.save(path)
        rows = list(self._pool.map(run_job, validation_jobs(self._apex, path, self._training.eval_sessions)))
        scores = [utility(r) for r in rows]
        score = float(np.mean(scores))
        best = score > self.best_score
        if best:
            self.best_score = score
            shutil.copy2(path, self._dir / "best.zip")
        self._write(
            {
                "kind": "evaluation", "checkpoint": path.name, "score": score,
                "score_stderr": float(np.std(scores, ddof=1) / np.sqrt(len(scores))) if len(scores) > 1 else None,
                "pnl": float(np.mean([r["pnl"] for r in rows])),
                "max_drawdown": float(np.mean([r["max_drawdown"] for r in rows])),
                "inventory_rms": float(np.mean([r["inventory_rms"] for r in rows])),
                "suspended": float(np.mean([r["suspended"] for r in rows])), "best": best,
            }
        )  # fmt: skip

    def _write(self, entry: dict[str, Any]) -> None:
        entry = {
            "timesteps": self.num_timesteps, "episodes": self._episodes,
            "elapsed_s": round(time.time() - self._began, 1), **entry,
        }  # fmt: skip
        with (self._dir / "progress.jsonl").open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
        log.info("progress", extra={"fields": entry})


def _write_status(run_dir: Path, **fields: Any) -> None:
    path = run_dir / "status.json"
    current = json.loads(path.read_text()) if path.exists() else {}
    current.update(fields, updated_at=time.time())
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(current, indent=2))
    temporary.replace(path)  # readers never see a half-written file


def train(run_id: str, training: TrainingConfig, apex: ApexConfig | None = None, base_dir: Path = TRAINING_DIR) -> Path:
    if not RUN_ID.match(run_id):
        raise ValueError("run id may contain only letters, digits, '-' and '_'")
    apex = (apex or load_config()).with_updates(session={"horizon_s": training.horizon_s})
    run_dir = base_dir / run_id
    if (run_dir / "progress.jsonl").exists():
        raise FileExistsError(f"run {run_id!r} already exists")
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(
            {"training": training.model_dump(mode="json"), "apex": apex.model_dump(mode="json"),
             "apex_digest": apex.digest()}, indent=2,
        )
    )  # fmt: skip
    _write_status(run_dir, run_id=run_id, status="running", pid=os.getpid(), started_at=time.time(),
                  total_timesteps=training.total_timesteps)  # fmt: skip

    set_random_seed(training.seed)
    torch.set_num_threads(1)

    def make() -> gym.Env:
        return MarketMakingEnv(apex)

    factories = [make] * training.n_envs
    vec = SubprocVecEnv(factories, start_method="spawn") if training.n_envs > 1 else DummyVecEnv(factories)
    # Observations are already scaled.  Rewards are normalised only inside the optimiser, so the
    # value loss does not drown the policy gradient; logged episode rewards stay raw.
    env = VecNormalize(VecMonitor(vec), norm_obs=False, norm_reward=True,
                       clip_reward=1000.0, gamma=training.gamma)  # fmt: skip
    env.seed(training.seed)
    try:
        with ProcessPoolExecutor(min(training.n_envs, training.eval_sessions)) as pool:
            model = PPO(
                "MlpPolicy", env, seed=training.seed, device="cpu", verbose=0,
                n_steps=training.n_steps, batch_size=training.batch_size,
                n_epochs=training.n_epochs, learning_rate=training.learning_rate,
                gamma=training.gamma, gae_lambda=training.gae_lambda,
                clip_range=training.clip_range, ent_coef=training.ent_coef,
                vf_coef=training.vf_coef, max_grad_norm=training.max_grad_norm,
                policy_kwargs={"net_arch": list(training.hidden_sizes)},
            )  # fmt: skip
            callback = ProgressCallback(run_dir, apex, training, pool)
            model.learn(training.total_timesteps, callback=callback)
            callback.evaluate()
        model.save(run_dir / "final.zip")
        stopped = (run_dir / "STOP").exists()
        _write_status(run_dir, status="stopped" if stopped else "completed", best_score=callback.best_score)
    except BaseException as error:
        _write_status(run_dir, status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        env.close()
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", default=time.strftime("ppo_%Y%m%d_%H%M%S"))
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--timesteps", type=int, dest="total_timesteps")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--n-envs", type=int, dest="n_envs")
    parser.add_argument("--learning-rate", type=float, dest="learning_rate")
    parser.add_argument("--ent-coef", type=float, dest="ent_coef")
    parser.add_argument("--eval-every", type=int, dest="eval_every")
    args = vars(parser.parse_args())
    configure_logging()
    run_id, path, output = args.pop("run_id"), args.pop("config"), args.pop("output_dir")
    print(train(run_id, load_training_config(path, **args), base_dir=output))


if __name__ == "__main__":
    main()
