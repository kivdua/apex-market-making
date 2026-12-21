"""Disjoint seed ranges.  Every experiment asks for seeds here instead of inventing them."""

from __future__ import annotations

from typing import Literal

Split = Literal["train", "calibration", "validation", "test"]

RANGES: dict[str, range] = {
    "train": range(1_000_000, 2_000_000),  # PPO rollouts
    "calibration": range(2_000_000, 2_100_000),  # fill model fit, rule and MPC tuning
    "validation": range(3_000_000, 3_100_000),  # checkpoint selection
    "test": range(9_000_000, 9_100_000),  # reported results only
}


def seeds(split: Split, n: int, offset: int = 0) -> list[int]:
    block = RANGES[split]
    if offset < 0 or n < 0 or offset + n > len(block):
        raise ValueError(f"split {split!r} has only {len(block)} seeds")
    return list(block[offset : offset + n])


def split_of(seed: int) -> str | None:
    return next((name for name, block in RANGES.items() if seed in block), None)
