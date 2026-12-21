import numpy as np
import pytest

from apex.evaluation.experiment import METRICS, hypotheses, read_rows, summarise_rows, write_rows
from apex.evaluation.stats import bootstrap_ci, holm, paired_test, summarise


def test_holm_by_hand():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_bootstrap_interval_covers_the_mean():
    rng = np.random.default_rng(5)
    hits = 0
    for i in range(200):
        low, high = bootstrap_ci(rng.normal(3.0, 1.0, size=40), resamples=500, seed=i)
        hits += low <= 3.0 <= high
    assert 0.88 <= hits / 200 <= 0.99


def test_paired_test_detects_a_shift_and_ignores_identity():
    x = np.random.default_rng(0).normal(size=30)
    assert paired_test(x, x)["p"] == 1.0
    shifted = paired_test(x - 1.0, x)
    assert shifted["difference"] == pytest.approx(-1.0) and shifted["p"] < 1e-5


def test_undefined_values_are_dropped_not_counted_as_zero():
    assert summarise([1.0, float("nan"), 3.0])["mean"] == 2.0
    assert paired_test([1, float("nan"), 3], [0, 0, 0])["n"] == 2


def fake_rows(hybrid_inventory):
    rng = np.random.default_rng(1)
    rows = []
    for scenario in ("normal", "extreme_volatility"):
        for strategy in ("rule", "ppo", "mpc", "hybrid"):
            for seed in range(20):
                row = {m: float(rng.normal(10, 1)) for m in METRICS}
                if strategy == "hybrid":
                    row["inventory_rms"] = hybrid_inventory + float(rng.normal())
                rows.append({"strategy": strategy, "scenario": scenario, "seed": seed, **row})
    return rows


@pytest.mark.parametrize("level,verdict", [(5.0, "supported"), (15.0, "contradicted"), (10.0, "inconclusive")])
def test_verdicts_can_go_either_way(level, verdict):
    tests = hypotheses(fake_rows(level), ("normal", "extreme_volatility"))
    assert {t["verdict"] for t in tests if t["hypothesis"] == "H1"} == {verdict}


def test_rows_survive_a_csv_round_trip(tmp_path):
    rows = fake_rows(5.0)
    write_rows(tmp_path / "runs.csv", rows)
    scenarios = ("normal", "extreme_volatility")
    assert summarise_rows(read_rows(tmp_path / "runs.csv"), scenarios) == summarise_rows(rows, scenarios)
