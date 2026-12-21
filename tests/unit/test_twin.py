from itertools import pairwise

import numpy as np
import pytest
from pydantic import ValidationError

from apex.config import (
    ApexConfig,
    LatencySpike,
    MarketConfig,
    PriceShock,
    ScenarioConfig,
    VolatilityRegime,
    list_scenarios,
    load_config,
    load_scenario,
)
from apex.environments import MarketMakingEnv
from apex.simulator.latency import ApexLatencyModel, Spike
from apex.simulator.oracle import GridOracle
from apex.twin import sampling
from apex.twin.seeds import RANGES, seeds, split_of
from apex.types import NS


def test_seed_ranges_are_disjoint():
    blocks = sorted(RANGES.values(), key=lambda r: r.start)
    assert all(a.stop <= b.start for a, b in pairwise(blocks))
    assert split_of(seeds("test", 1)[0]) == "test"
    with pytest.raises(ValueError):
        seeds("validation", 10**9)


def test_environment_refuses_test_seeds():
    with pytest.raises(ValueError):
        MarketMakingEnv(ApexConfig(), split="test")


def test_required_stress_scenarios_exist():
    names = {s.name for s in list_scenarios()}
    assert names >= {"normal", "price_crash", "extreme_volatility", "liquidity_withdrawal",
                     "latency_spike", "exchange_outage"}  # fmt: skip


def test_evaluation_scenarios_are_harsher_than_anything_in_training():
    rng = np.random.default_rng(0)
    drawn = [sampling.sample_training_scenario(rng, 600) for _ in range(2_000)]
    shock = max(abs(s.size) for d in drawn for s in d.shocks)
    vol = max(v.multiplier for d in drawn for v in d.volatility)
    latency = max(v.agent_extra_ms for d in drawn for v in d.latency)
    outage = max(o.duration_s for d in drawn for o in d.outages)
    zi = min(w.zi_participation for d in drawn for w in d.liquidity)
    assert shock < abs(load_scenario("price_crash").shocks[0].size)
    assert vol < load_scenario("extreme_volatility").volatility[0].multiplier
    assert latency < load_scenario("latency_spike").latency[0].agent_extra_ms
    assert outage < load_scenario("exchange_outage").outages[0].duration_s
    assert zi > load_scenario("liquidity_withdrawal").liquidity[0].zi_participation


def test_config_rejects_typos_and_unsafe_names():
    with pytest.raises(ValidationError):
        MarketConfig(volatilty=3)
    with pytest.raises(ValueError):
        load_scenario("../default")
    with pytest.raises(FileNotFoundError):
        load_scenario("nonexistent")


def test_config_digest_changes_with_content():
    base = load_config()
    assert base.digest() == load_config().digest()
    assert base.digest() != base.with_updates(risk={"max_inventory": 123}).digest()


def make_oracle(scenario, vol=0.0):
    market = MarketConfig(fundamental_vol=vol, fundamental_reversion=0.0)
    return GridOracle(market, scenario, 0, 100 * NS, 1100 * NS, np.random.RandomState(1))


def test_oracle_applies_a_ramped_permanent_shock():
    shock = PriceShock(start_s=50, duration_s=10, size=-200)
    oracle = make_oracle(ScenarioConfig(name="x", shocks=(shock,)))
    assert oracle.value_at(149 * NS) == 100_000
    assert oracle.value_at(155 * NS) == pytest.approx(99_900, abs=2)
    assert oracle.value_at(900 * NS) == 99_800


def test_oracle_volatility_regime():
    regime = VolatilityRegime(start_s=0, duration_s=500, multiplier=4)
    oracle = make_oracle(ScenarioConfig(name="x", volatility=(regime,)), vol=5.0)
    changes = np.diff(oracle.path[::10].astype(float))  # one-second changes
    assert np.std(changes[100:599]) / np.std(changes[601:]) == pytest.approx(4, rel=0.15)


def test_latency_is_fifo_and_spikes_hit_only_apex():
    now = [0]
    model = ApexLatencyModel(np.array([0.0, 1e6, 5e6]), 2.0, np.arange(3), 1,
                             [Spike(100, 200, int(4e8), 0)], lambda: now[0])  # fmt: skip
    arrivals = []
    for t in range(0, 90):
        now[0] = t * 1000
        arrivals.append(now[0] + model.get_latency(1, 0))
    assert arrivals == sorted(arrivals)
    now[0] = 150
    quiet = ApexLatencyModel(np.array([0.0, 1e6, 5e6]), 0.0, np.arange(3), 1,
                             [Spike(100, 200, int(4e8), 0)], lambda: now[0])  # fmt: skip
    assert quiet.get_latency(1, 0) == pytest.approx(4.01e8)
    assert quiet.get_latency(2, 0) == pytest.approx(5e6)
    assert LatencySpike(start_s=0, duration_s=1).agent_extra_ms == 0
