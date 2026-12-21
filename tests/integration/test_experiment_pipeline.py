"""The published-results pipeline, run small: untrained policy, short sessions, calibration seeds."""

import json

import pytest

from apex.config import load_scenario
from apex.environments.market_making import MarketMakingEnv
from apex.evaluation import experiment, followup, market_study
from apex.twin.seeds import seeds
from tests.conftest import small_config


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    from stable_baselines3 import PPO

    path = tmp_path_factory.mktemp("model") / "policy.zip"
    PPO("MlpPolicy", MarketMakingEnv(small_config(), split="calibration"), seed=0, device="cpu").save(path)
    return path


def test_experiment_writes_consistent_results(checkpoint, tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "seeds", lambda _split, n, _offset=0: seeds("calibration", n, 4_000))
    scenarios = [load_scenario("normal"), load_scenario("extreme_volatility")]
    summary = experiment.run(small_config(), scenarios, 2, checkpoint, tmp_path, workers=2,
                             extra_policies={"again": checkpoint}, extra_seeds=2)  # fmt: skip
    rows = experiment.read_rows(tmp_path / "runs.csv")
    assert len(rows) == 4 * 2 * 2
    assert len({r["config_digest"] for r in rows}) == 1
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert {t["hypothesis"] for t in saved["hypotheses"]} == {"H1", "H2", "H3"}
    cell = next(r for r in saved["table"] if r["strategy"] == "mpc" and r["scenario"] == "normal")
    pnl = [r["pnl"] for r in rows if r["strategy"] == "mpc" and r["scenario"] == "normal"]
    assert cell["metrics"]["pnl"]["mean"] == pytest.approx(sum(pnl) / 2)
    # The same checkpoint on the same seeds must reproduce the main table exactly.
    main = next(r for r in summary["table"] if r["strategy"] == "ppo" and r["scenario"] == "normal")
    again = next(r for r in summary["policy_seeds"] if r["strategy"] == "ppo" and r["scenario"] == "normal")
    assert again["metrics"]["pnl"] == main["metrics"]["pnl"]
    assert len(json.loads((tmp_path / "curves.json").read_text())) == 4 * 2


def test_followup_compares_both_versions(checkpoint, tmp_path, monkeypatch):
    for module in (experiment, followup):
        monkeypatch.setattr(module, "seeds", lambda _split, n, _offset=0: seeds("calibration", n, 4_000))
    monkeypatch.setattr(followup, "SCENARIOS", ("normal", "price_crash"))
    followup.run(small_config(), 2, checkpoint, tmp_path, workers=2)
    saved = json.loads((tmp_path / "followup.json").read_text())
    assert [t["name"] for t in saved["tests"]] == ["F1", "F2", "F3", "F4"]
    rows = experiment.read_rows(tmp_path / "followup_runs.csv")
    assert {(r["strategy"], r["scenario"]) for r in rows} == {
        ("hybrid_v1", "normal"), ("hybrid_v1", "price_crash"), ("hybrid_v1", "price_jump"),
        ("hybrid", "price_jump"), ("ppo", "price_jump")}  # fmt: skip


def test_market_study_isolates_one_factor():
    base = small_config()
    cells = market_study.variants(base)
    assert {c[0] for c in cells} == {"volatility", "passive_liquidity", "arrival_rate", "latency_ms",
                                     "shock_ticks", "competing_makers"}  # fmt: skip
    wild = next(c for c in cells if c[0] == "volatility" and c[1] == 16.0)
    calm = next(c for c in cells if c[0] == "volatility" and c[1] == 2.0)
    seed = seeds("calibration", 1, 4_000)[0]
    assert market_study.study((*wild, seed))["volatility"] > market_study.study((*calm, seed))["volatility"]
