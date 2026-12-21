"""Training runs: launched as separate processes, observed through their files."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from apex.config import REPO_ROOT
from apex.training.train import RUN_ID, TrainingConfig


class TrainingBusy(RuntimeError):
    pass


class TrainingJobs:
    def __init__(self, directory: Path) -> None:
        self._dir = directory
        self._processes: dict[str, subprocess.Popen] = {}

    def _path(self, run_id: str) -> Path:
        if not RUN_ID.match(run_id):
            raise KeyError(run_id)
        path = self._dir / run_id
        if not (path / "status.json").exists():
            raise KeyError(run_id)
        return path

    def status(self, run_id: str) -> dict[str, Any]:
        path = self._path(run_id)
        status = json.loads((path / "status.json").read_text())
        if status["status"] == "running" and not self._alive(run_id, status.get("pid")):
            status["status"] = "interrupted"
        status["has_model"] = (path / "best.zip").exists()
        return status

    def _alive(self, run_id: str, pid: int | None) -> bool:
        process = self._processes.get(run_id)
        if process is not None:
            return process.poll() is None
        if not pid:
            return False
        try:
            os.kill(pid, 0)  # signal 0 only tests for existence
        except OSError:
            return False
        return True

    def list(self) -> list[dict[str, Any]]:
        runs = [self.status(p.parent.name) for p in self._dir.glob("*/status.json")]
        return sorted(runs, key=lambda r: r.get("started_at", 0), reverse=True)

    def detail(self, run_id: str) -> dict[str, Any]:
        path = self._path(run_id)
        progress = []
        file = path / "progress.jsonl"
        if file.exists():
            for line in file.read_text().splitlines():
                with contextlib.suppress(json.JSONDecodeError):  # last line may be half-written
                    progress.append(json.loads(line))
        written = path / "config.json"  # appears once the training process has started up
        config = json.loads(written.read_text()) if written.exists() else {}
        checkpoints = sorted(p.name for p in (path / "checkpoints").glob("*.zip"))
        return {
            **self.status(run_id), "config": config.get("training"), "apex_digest": config.get("apex_digest"),
            "rollouts": [p for p in progress if p["kind"] == "rollout"],
            "evaluations": [p for p in progress if p["kind"] == "evaluation"],
            "checkpoints": checkpoints,
        }  # fmt: skip

    def start(self, run_id: str, config: TrainingConfig) -> None:
        if not RUN_ID.match(run_id):
            raise ValueError("run id may contain only letters, digits, '-' and '_'")
        if any(r["status"] == "running" for r in self.list()):
            raise TrainingBusy("a training run is already active")
        path = self._dir / run_id
        path.mkdir(parents=True, exist_ok=False)
        request = path / "request.yaml"
        request.write_text(json.dumps(config.model_dump(mode="json")))  # JSON is valid YAML
        (path / "status.json").write_text(
            json.dumps({"run_id": run_id, "status": "running", "pid": None, "started_at": time.time(),
                        "total_timesteps": config.total_timesteps})
        )  # fmt: skip
        with (path / "train.log").open("w") as log:
            self._processes[run_id] = subprocess.Popen(
                [sys.executable, "-W", "ignore", "-m", "apex.training.train", "--run-id", run_id,
                 "--config", str(request), "--output-dir", str(self._dir)],
                cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )  # fmt: skip

    def stop(self, run_id: str) -> None:
        """Ask for a clean stop.  The run saves its model at the end of the current rollout."""
        path = self._path(run_id)
        if self.status(run_id)["status"] != "running":
            raise TrainingBusy("this run is not active")
        (path / "STOP").touch()

    def model_path(self, run_id: str) -> Path:
        path = self._path(run_id) / "best.zip"
        if not path.exists():
            raise KeyError(run_id)
        return path
