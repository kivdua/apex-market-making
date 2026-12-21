"""Uncertainty estimates for paired simulation experiments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy import stats

Sample: TypeAlias = Sequence[float] | NDArray[Any]


def bootstrap_ci(
    values: Sample, level: float = 0.95, resamples: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean.  Undefined values are dropped."""
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    if len(data) < 2:
        return float("nan"), float("nan")
    index = np.random.default_rng(seed).integers(len(data), size=(resamples, len(data)))
    means = data[index].mean(axis=1)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def summarise(values: Sample) -> dict[str, Any]:
    data = np.asarray(values, dtype=float)
    finite = data[np.isfinite(data)]
    low, high = bootstrap_ci(finite)
    return {
        "mean": float(np.mean(finite)) if len(finite) else float("nan"),
        "sd": float(np.std(finite, ddof=1)) if len(finite) > 1 else float("nan"),
        "ci_low": low, "ci_high": high, "n": len(finite),
    }  # fmt: skip


def paired_test(a: Sample, b: Sample) -> dict[str, Any]:
    """Compare ``a - b`` over matched seeds with a bootstrap interval and a Wilcoxon test."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape:
        raise ValueError("paired samples must have the same length")
    difference = (x - y)[np.isfinite(x) & np.isfinite(y)]
    low, high = bootstrap_ci(difference)
    if len(difference) < 2 or np.all(difference == 0):
        p = 1.0
    else:
        p = float(stats.wilcoxon(difference, zero_method="wilcox").pvalue)
    return {
        "difference": float(np.mean(difference)) if len(difference) else float("nan"),
        "ci_low": low, "ci_high": high, "p": p, "n": len(difference),
        "share_lower": float(np.mean(difference < 0)) if len(difference) else float("nan"),
    }  # fmt: skip


def holm(p_values: Sample) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the original order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return [float(v) for v in adjusted]
