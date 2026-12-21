from __future__ import annotations

import pytest

from apex.config import ApexConfig, ScenarioConfig

NORMAL = ScenarioConfig(name="normal")
TEST_SEED = 2_050_000  # calibration block: tests never touch reported test seeds


def small_config(**updates) -> ApexConfig:
    """Short sessions keep integration tests to about a second."""
    base = {"session": {"warmup_s": 60, "horizon_s": 120}}
    for section, values in updates.items():
        base.setdefault(section, {}).update(values)
    return ApexConfig().with_updates(**base)


@pytest.fixture
def config() -> ApexConfig:
    return small_config()
