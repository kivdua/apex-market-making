"""FastAPI application.  Run it with ``python -m apex.backend``.

It is a single-user research tool, so it binds to localhost and rejects requests whose
Host or Origin is not local.  That stops other websites from driving it via the browser.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from apex import __version__
from apex.backend.simulation import SimulationBusy, SimulationManager
from apex.backend.storage import ExperimentStore
from apex.backend.training_jobs import TrainingBusy, TrainingJobs
from apex.backend.worker import MAX_SPEED
from apex.config import REPO_ROOT, list_scenarios, load_config, load_scenario
from apex.controllers.factory import DEFAULT_CHECKPOINT, STRATEGIES
from apex.environments.actions import ACTIONS
from apex.training.train import TRAINING_DIR, load_training_config
from apex.twin.seeds import split_of

LOCAL_HOSTS = ["localhost", "127.0.0.1", "[::1]", "testserver"]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RiskOverrides(_Body):
    max_inventory: int | None = Field(None, ge=50, le=5_000)
    max_order_size: int | None = Field(None, ge=1, le=1_000)
    max_exposure_usd: float | None = Field(None, gt=0, le=10_000_000)
    max_drawdown_usd: float | None = Field(None, gt=0, le=100_000)
    max_data_age_s: float | None = Field(None, ge=1.1, le=60)


class StartRequest(_Body):
    strategy: Literal["rule", "ppo", "mpc", "hybrid"]
    scenario: str = "normal"
    seed: int = Field(4_000_000, ge=0, lt=2**31)
    speed: float = Field(20.0, gt=0, le=MAX_SPEED)
    horizon_s: int = Field(1800, ge=30, le=7200)
    training_run: str | None = None
    risk: RiskOverrides = RiskOverrides()


class SpeedRequest(_Body):
    speed: float = Field(gt=0, le=MAX_SPEED)


class TrainRequest(_Body):
    run_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    total_timesteps: int = Field(200_000, ge=2_000, le=20_000_000)
    n_envs: int = Field(4, ge=1, le=16)
    seed: int = Field(11, ge=0, lt=2**31)
    learning_rate: float = Field(3e-4, gt=0, le=0.1)
    ent_coef: float = Field(0.01, ge=0, le=1)
    eval_every: int = Field(50_000, ge=1_000)


def create_app(
    database: Path = REPO_ROOT / "results" / "apex.db",
    training_dir: Path = TRAINING_DIR,
    evaluation_dir: Path = REPO_ROOT / "results" / "evaluation_v2",
    frontend: Path = REPO_ROOT / "frontend" / "dist",
) -> FastAPI:
    store = ExperimentStore(database)
    simulation = SimulationManager(store)
    training = TrainingJobs(training_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        simulation.reset()

    app = FastAPI(title="APEX", version=__version__, lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)
    app.state.simulation = simulation

    def local_origin(origin: str | None) -> bool:
        return origin is None or urlparse(origin).hostname in {"localhost", "127.0.0.1", "::1", "testserver"}

    @app.middleware("http")
    async def same_machine_only(request: Request, call_next: Any) -> Response:
        if request.method not in ("GET", "HEAD") and not local_origin(request.headers.get("origin")):
            return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
        return await call_next(request)

    # -- metadata ------------------------------------------------------------------------
    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        config = load_config()
        trained = [r["run_id"] for r in training.list() if r["has_model"]]
        needs_model = not DEFAULT_CHECKPOINT.exists()
        return {
            "strategies": [
                {"id": s, "available": bool(trained) or not needs_model or s in ("rule", "mpc")}
                for s in STRATEGIES
            ],
            "scenarios": [s.model_dump(mode="json") for s in list_scenarios()],
            "actions": [a.name for a in ACTIONS],
            "trained_runs": trained,
            "default_checkpoint": not needs_model,
            "config": config.model_dump(mode="json"),
            "training_defaults": load_training_config().model_dump(mode="json"),
        }

    # -- simulation ----------------------------------------------------------------------
    @app.get("/api/simulation")
    def simulation_state() -> dict[str, Any]:
        latest = simulation.history[-1] if simulation.history else None
        return {**simulation.state_message(), "latest": latest}

    @app.post("/api/simulation/start", status_code=202)
    def start(body: StartRequest) -> dict[str, Any]:
        if split_of(body.seed) == "test":
            raise HTTPException(422, "seeds 9,000,000 to 9,099,999 are reserved for the final evaluation")
        try:
            scenario = load_scenario(body.scenario)
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(404, str(error)) from error
        checkpoint: str | None = None
        if body.strategy in ("ppo", "hybrid"):
            try:
                path = training.model_path(body.training_run) if body.training_run else DEFAULT_CHECKPOINT
            except KeyError as error:
                raise HTTPException(404, "that training run has no saved model") from error
            if not path.exists():
                raise HTTPException(409, "no trained policy yet; launch a run in the training laboratory")
            checkpoint = str(path)
        limits = body.risk.model_dump(exclude_none=True)
        if "max_exposure_usd" in limits:
            limits["max_open_exposure"] = limits.pop("max_exposure_usd") * 100
        if "max_drawdown_usd" in limits:
            limits["max_drawdown"] = limits.pop("max_drawdown_usd") * 100
        if "max_data_age_s" in limits:
            limits["disconnect_after_s"] = max(5.0, 2 * limits["max_data_age_s"])
        try:
            config = load_config().with_updates(risk=limits, session={"horizon_s": body.horizon_s})
        except ValidationError as error:
            raise HTTPException(422, str(error)) from error
        try:
            simulation.start(body.strategy, scenario, body.seed, config, body.speed, checkpoint)
        except SimulationBusy as error:
            raise HTTPException(409, str(error)) from error
        return simulation.state_message()

    def control(name: str, value: Any = None) -> dict[str, Any]:
        try:
            simulation.command(name, value)
        except SimulationBusy as error:
            raise HTTPException(409, str(error)) from error
        return {"accepted": name}

    @app.post("/api/simulation/pause", status_code=202)
    def pause() -> dict[str, Any]:
        return control("pause")

    @app.post("/api/simulation/resume", status_code=202)
    def resume() -> dict[str, Any]:
        return control("resume")

    @app.post("/api/simulation/stop", status_code=202)
    def stop() -> dict[str, Any]:
        """End early and keep the partial result."""
        return control("stop")

    @app.post("/api/simulation/speed", status_code=202)
    def speed(body: SpeedRequest) -> dict[str, Any]:
        return control("speed", body.speed)

    @app.post("/api/simulation/reset")
    def reset() -> dict[str, Any]:
        simulation.reset()
        return simulation.state_message()

    @app.websocket("/ws/simulation")
    async def stream(socket: WebSocket) -> None:
        if not local_origin(socket.headers.get("origin")):
            await socket.close(code=1008)
            return
        await socket.accept()
        client, backlog = simulation.connect()

        async def send() -> None:
            for message in backlog:
                await socket.send_json(message)
            while True:
                message = await client.get()
                await socket.send_json(message)
                if message["type"] == "overflow":
                    return

        async def watch_for_close() -> None:
            while True:
                await socket.receive_text()

        tasks = [asyncio.create_task(send()), asyncio.create_task(watch_for_close())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                error = task.exception()
                if error is not None and not isinstance(error, (WebSocketDisconnect, RuntimeError)):
                    raise error
        finally:
            for task in tasks:
                task.cancel()
            simulation.disconnect(client)

    # -- training ------------------------------------------------------------------------
    @app.get("/api/training/runs")
    def training_runs() -> list[dict[str, Any]]:
        return training.list()

    @app.get("/api/training/runs/{run_id}")
    def training_run(run_id: str) -> dict[str, Any]:
        try:
            return training.detail(run_id)
        except KeyError as error:
            raise HTTPException(404, "unknown training run") from error

    @app.post("/api/training/runs", status_code=202)
    def start_training(body: TrainRequest) -> dict[str, Any]:
        options = body.model_dump()
        run_id = options.pop("run_id")
        try:
            training.start(run_id, load_training_config(**options))
        except TrainingBusy as error:
            raise HTTPException(409, str(error)) from error
        except FileExistsError as error:
            raise HTTPException(409, "a run with that name already exists") from error
        return training.status(run_id)

    @app.post("/api/training/runs/{run_id}/stop", status_code=202)
    def stop_training(run_id: str) -> dict[str, Any]:
        try:
            training.stop(run_id)
        except KeyError as error:
            raise HTTPException(404, "unknown training run") from error
        except TrainingBusy as error:
            raise HTTPException(409, str(error)) from error
        return {"accepted": "stop"}

    # -- results -------------------------------------------------------------------------
    @app.get("/api/comparison")
    def comparison() -> dict[str, Any]:
        """The published evaluation, exactly as written by apex.evaluation.experiment."""
        path = evaluation_dir / "summary.json"
        if not path.exists():
            raise HTTPException(404, "no evaluation yet; run `python -m apex.evaluation.followup`")
        summary = json.loads(path.read_text())
        curves = evaluation_dir / "curves.json"
        summary["curves"] = json.loads(curves.read_text()) if curves.exists() else []
        return summary

    @app.get("/api/experiments")
    def experiments() -> list[dict[str, Any]]:
        return store.list()

    @app.get("/api/experiments.csv")
    def experiments_csv() -> Response:
        rows = store.list(limit=100_000)
        metrics = sorted({k for r in rows for k, v in r["metrics"].items() if not isinstance(v, dict)})
        base = ["id", "created_at", "status", "strategy", "scenario", "seed", "agent_version", "config_digest"]
        table = [[r[c] for c in base] + [r["metrics"].get(m) for m in metrics] for r in rows]
        return _csv(base + metrics, table, "apex_experiments.csv")

    def find(experiment_id: str) -> dict[str, Any]:
        record = store.get(experiment_id)
        if record is None:
            raise HTTPException(404, "unknown experiment")
        return record

    @app.get("/api/experiments/{experiment_id}")
    def experiment(experiment_id: str) -> dict[str, Any]:
        return find(experiment_id)

    @app.get("/api/experiments/{experiment_id}/series.csv")
    def experiment_csv(experiment_id: str) -> Response:
        series = find(experiment_id)["series"]
        names = list(series)
        table = [list(row) for row in zip(*(series[n] for n in names), strict=True)]
        return _csv(names, table, f"apex_{experiment_id}.csv")

    if frontend.exists():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
    return app


def _csv(header: list[str], rows: list[list[Any]], filename: str) -> Response:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows(rows)
    return Response(
        buffer.getvalue(), media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"',
                 "Last-Modified": time.strftime("%a, %d %b %Y %H:%M:%S GMT", time.gmtime())},
    )  # fmt: skip
