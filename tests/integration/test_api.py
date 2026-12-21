"""HTTP and WebSocket behaviour, driving a real simulation in its worker process."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from apex.backend.app import create_app

START = {"strategy": "mpc", "scenario": "price_crash", "seed": 4_000_001, "speed": 1000, "horizon_s": 60}


@pytest.fixture
def client(tmp_path):
    app = create_app(tmp_path / "t.db", tmp_path / "training", tmp_path / "evaluation", tmp_path / "none")
    with TestClient(app) as test_client:
        yield test_client


def wait_for(client, *statuses, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = client.get("/api/simulation").json()
        if state["status"] in statuses:
            return state
        time.sleep(0.05)
    raise AssertionError(f"still {state['status']}: {state['error']}")


def test_meta(client):
    meta = client.get("/api/meta").json()
    assert {s["id"] for s in meta["strategies"]} == {"rule", "ppo", "mpc", "hybrid"}
    assert len(meta["scenarios"]) >= 6


def test_websocket_streams_a_real_run_and_the_result_is_stored(client):
    with client.websocket_connect("/ws/simulation") as socket:
        assert socket.receive_json()["status"] == "idle"
        assert socket.receive_json() == {"type": "history", "ticks": []}
        assert client.post("/api/simulation/start", json=START).status_code == 202
        ticks, state = [], {}
        while state.get("status") not in ("completed", "failed"):
            message = socket.receive_json()
            if message["type"] == "tick":
                ticks.append(message)
            elif message["type"] == "state":
                state = message
    assert state["status"] == "completed", state["error"]
    assert [t["step"] for t in ticks] == list(range(1, 61))
    assert all(t["bids"][0][0] == t["bid"] and t["asks"][0][0] == t["ask"] for t in ticks)
    assert sum(len(t["trades"]) for t in ticks) > 10
    assert all(0 <= x["t"] <= 60 for t in ticks for x in t["trades"])

    (summary,) = client.get("/api/experiments").json()
    assert (summary["strategy"], summary["seed"]) == ("mpc", START["seed"])
    detail = client.get(f"/api/experiments/{summary['id']}").json()
    assert detail["config"]["apex"]["session"]["horizon_s"] == 60
    assert len(detail["series"]["pnl"]) == 60
    assert detail["metrics"] == state["metrics"]
    csv = client.get(f"/api/experiments/{summary['id']}/series.csv").text.splitlines()
    assert csv[0] == "t,pnl,inventory,mid,drawdown" and len(csv) == 61
    assert summary["id"] in client.get("/api/experiments.csv").text


def test_pause_really_pauses_then_resume_and_reset(client):
    body = {**START, "strategy": "rule", "speed": 50, "horizon_s": 600}
    client.post("/api/simulation/start", json=body)
    wait_for(client, "running")
    assert client.post("/api/simulation/start", json=body).status_code == 409
    client.post("/api/simulation/pause")
    wait_for(client, "paused")
    first = client.get("/api/simulation").json()["latest"]
    time.sleep(0.4)
    assert client.get("/api/simulation").json()["latest"] == first
    client.post("/api/simulation/resume")
    wait_for(client, "running")
    time.sleep(0.4)
    assert client.get("/api/simulation").json()["latest"]["step"] > (first or {"step": 0})["step"]
    state = client.post("/api/simulation/reset").json()
    assert state["status"] == "idle" and client.get("/api/simulation").json()["latest"] is None
    assert client.get("/api/experiments").json() == []


def test_stop_keeps_the_partial_result(client):
    client.post("/api/simulation/start", json={**START, "strategy": "rule", "speed": 50, "horizon_s": 600})
    wait_for(client, "running")
    time.sleep(0.5)
    client.post("/api/simulation/stop")
    assert wait_for(client, "stopped")["experiment_id"]


def test_risk_limits_reach_the_engine(client):
    body = {**START, "risk": {"max_inventory": 100, "max_drawdown_usd": 50}}
    client.post("/api/simulation/start", json=body)
    state = wait_for(client, "completed")
    assert state["config"]["risk"]["max_inventory"] == 100
    assert state["config"]["risk"]["max_drawdown"] == 5000
    assert state["metrics"]["inventory_max_abs"] <= 100


@pytest.mark.parametrize(
    "change,status",
    [({"strategy": "yolo"}, 422), ({"scenario": "nope"}, 404), ({"scenario": "../x"}, 404),
     ({"speed": 0}, 422), ({"seed": 9_000_001}, 422), ({"surprise": 1}, 422),
     ({"strategy": "ppo", "training_run": "ghost"}, 404)],
)  # fmt: skip
def test_bad_requests_are_refused(client, change, status):
    assert client.post("/api/simulation/start", json={**START, **change}).status_code == status


def test_controls_without_a_simulation(client):
    assert client.post("/api/simulation/pause").status_code == 409


def test_other_websites_cannot_use_the_api(client):
    evil = {"origin": "https://evil.example"}
    assert client.post("/api/simulation/reset", headers=evil).status_code == 403
    assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400


def test_comparison_serves_the_file_or_404(client, tmp_path):
    assert client.get("/api/comparison").status_code == 404
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "evaluation" / "summary.json").write_text(json.dumps({"table": [1]}))
    assert client.get("/api/comparison").json() == {"table": [1], "curves": []}


def test_training_job_runs_in_the_background_and_finishes(client):
    body = {"run_id": "tiny", "total_timesteps": 2000, "n_envs": 1, "eval_every": 1_000_000}
    began = time.time()
    assert client.post("/api/training/runs", json=body).status_code == 202
    assert time.time() - began < 2  # the server does not wait for it
    assert client.post("/api/training/runs", json={**body, "run_id": "other"}).status_code == 409
    client.post("/api/training/runs/tiny/stop")
    deadline = time.time() + 90
    while client.get("/api/training/runs/tiny").json()["status"] == "running":
        assert time.time() < deadline
        time.sleep(0.25)
    detail = client.get("/api/training/runs/tiny").json()
    assert detail["status"] in ("stopped", "completed"), detail.get("error")
    assert detail["evaluations"] and detail["has_model"]
    assert client.get("/api/training/runs/ghost").status_code == 404
