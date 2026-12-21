"""Owns the one interactive simulation and fans its events out to WebSocket clients."""

from __future__ import annotations

import asyncio
import contextlib
import multiprocessing as mp
import queue
import threading
from collections import deque
from typing import Any

from apex.backend.storage import ExperimentStore
from apex.backend.worker import run_simulation
from apex.config import ApexConfig, ScenarioConfig

HISTORY = 1800
CLIENT_BACKLOG = 4000


class SimulationBusy(RuntimeError):
    pass


class SimulationManager:
    def __init__(self, store: ExperimentStore) -> None:
        self._store = store
        self._context = mp.get_context("spawn")
        self._lock = threading.Lock()
        self._process: Any = None
        self._commands: Any = None
        self._clients: set[asyncio.Queue] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._run = 0
        self._clear()

    def _clear(self) -> None:
        self.status = "idle"
        self.request: dict[str, Any] | None = None
        self.agent_version: str | None = None
        self.error: str | None = None
        self.metrics: dict[str, Any] | None = None
        self.experiment_id: str | None = None
        self.history: deque[dict[str, Any]] = deque(maxlen=HISTORY)

    # -- control -------------------------------------------------------------------------
    def start(
        self, strategy: str, scenario: ScenarioConfig, seed: int, config: ApexConfig, speed: float,
        checkpoint: str | None,
    ) -> None:  # fmt: skip
        with self._lock:
            if self.status in ("starting", "running", "paused"):
                raise SimulationBusy("a simulation is already running; reset it first")
            self._clear()
            self._run += 1
            self.status = "starting"
            self.request = {
                "strategy": strategy, "scenario": scenario.model_dump(mode="json"), "seed": seed,
                "config": config.model_dump(mode="json"), "config_digest": config.digest(),
                "speed": speed, "checkpoint": checkpoint,
            }  # fmt: skip
            self._commands = self._context.Queue()
            events = self._context.Queue()
            self._process = self._context.Process(
                target=run_simulation, args=(self.request, self._commands, events), daemon=True
            )
            self._process.start()
            threading.Thread(target=self._pump, args=(events, self._process, self._run), daemon=True).start()
        self._broadcast({"type": "reset"})
        self._broadcast(self.state_message())

    def command(self, name: str, value: Any = None) -> None:
        with self._lock:
            if self.status not in ("starting", "running", "paused"):
                raise SimulationBusy("no simulation is running")
            if name == "speed" and self.request:
                self.request["speed"] = value
            self._commands.put((name, value))

    def reset(self) -> None:
        """Discard the current simulation.  Nothing is saved for an abandoned run."""
        with self._lock:
            self._run += 1  # events still in flight from the old run are now ignored
            process, self._process = self._process, None
            self._clear()
        if process is not None and process.is_alive():
            process.terminate()
            process.join(timeout=5)
        self._broadcast({"type": "reset"})
        self._broadcast(self.state_message())

    def state_message(self) -> dict[str, Any]:
        request = self.request or {}
        return {
            "type": "state", "status": self.status, "strategy": request.get("strategy"),
            "scenario": request.get("scenario"), "seed": request.get("seed"),
            "config": request.get("config"), "config_digest": request.get("config_digest"),
            "speed": request.get("speed"), "checkpoint": request.get("checkpoint"),
            "agent_version": self.agent_version, "error": self.error, "metrics": self.metrics,
            "experiment_id": self.experiment_id,
        }  # fmt: skip

    # -- events --------------------------------------------------------------------------
    def _pump(self, events: Any, process: Any, run: int) -> None:
        while True:
            try:
                event = events.get(timeout=1.0)
            except queue.Empty:
                if process.is_alive():
                    continue
                event = {"type": "error", "message": f"simulation process exited ({process.exitcode})"}
            with self._lock:
                if run != self._run:
                    return
                finished = self._handle(event)
                state = self.state_message()
            if event["type"] == "tick":
                self._broadcast(event)
            else:
                self._broadcast(state)
            if finished:
                return

    def _handle(self, event: dict[str, Any]) -> bool:
        kind = event["type"]
        if kind == "tick":
            self.history.append(event)
        elif kind == "status":
            self.status = event["status"]
            self.agent_version = event.get("agent_version", self.agent_version)
        elif kind == "error":
            self.status, self.error = "failed", event["message"]
            return True
        elif kind == "result":
            assert self.request is not None
            self.experiment_id = self._store.add(
                status=event["status"], strategy=self.request["strategy"],
                scenario=self.request["scenario"]["name"], seed=self.request["seed"],
                agent_version=event["agent_version"], checkpoint=self.request["checkpoint"],
                config_digest=self.request["config_digest"],
                config={"apex": self.request["config"], "scenario": self.request["scenario"]},
                metrics=event["metrics"], series=event["series"], log=event["log"],
            )  # fmt: skip
            # Status last: readers do not take the lock, and "finished" must imply "saved".
            self.metrics = event["metrics"]
            self.status = event["status"]
            return True
        return False

    # -- clients -------------------------------------------------------------------------
    def connect(self) -> tuple[asyncio.Queue, list[dict[str, Any]]]:
        """Register a client.  Returns its queue and what it needs to catch up."""
        self._loop = asyncio.get_running_loop()
        client: asyncio.Queue = asyncio.Queue(maxsize=CLIENT_BACKLOG)
        with self._lock:
            backlog = [self.state_message(), {"type": "history", "ticks": list(self.history)}]
            self._clients.add(client)
        return client, backlog

    def disconnect(self, client: asyncio.Queue) -> None:
        self._clients.discard(client)

    def _broadcast(self, message: dict[str, Any]) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):  # the loop closed while shutting down
            self._loop.call_soon_threadsafe(self._deliver, message)

    def _deliver(self, message: dict[str, Any]) -> None:
        for client in list(self._clients):
            try:
                client.put_nowait(message)
            except asyncio.QueueFull:  # too slow to keep up; it reconnects and catches up
                self._clients.discard(client)
                while not client.empty():
                    client.get_nowait()
                client.put_nowait({"type": "overflow"})
