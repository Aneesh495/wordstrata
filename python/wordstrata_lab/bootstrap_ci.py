"""Stationary Politis-Romano block bootstrap and BCa jackknife confidence intervals.

Preserves temporal autocorrelation across historical frequency series when computing
confidence intervals for non-smooth estimators (Theil-Sen slopes, Spearman/Kendall
concordance, change-point magnitudes, median ratios).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Sequence

import numpy as np


@dataclass
class BlockBootstrapResult:
    point_estimate: float
    bootstrap_mean: float
    bootstrap_se: float
    percentile_ci95: tuple[float, float]
    bca_ci95: tuple[float, float]
    n_replicates: int
    mean_block_length: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "point_estimate": round(self.point_estimate, 5),
            "bootstrap_mean": round(self.bootstrap_mean, 5),
            "bootstrap_se": round(self.bootstrap_se, 5),
            "percentile_ci95": [round(self.percentile_ci95[0], 5), round(self.percentile_ci95[1], 5)],
            "bca_ci95": [round(self.bca_ci95[0], 5), round(self.bca_ci95[1], 5)],
            "n_replicates": int(self.n_replicates),
            "mean_block_length": round(self.mean_block_length, 2),
        }


def stationary_bootstrap_indices(n: int, mean_block_len: float, rng: np.random.Generator) -> np.ndarray:
    """Draws Politis & Romano (1994) circular stationary bootstrap index sequence of length `n`."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("bootstrap series length must be a positive integer")
    if not np.isfinite(mean_block_len) or mean_block_len < 1:
        raise ValueError("bootstrap mean block length must be finite and at least one")
    p_restart = 1.0 / mean_block_len
    idx = np.empty(n, dtype=int)
    pos = int(rng.integers(0, n))
    for t in range(n):
        idx[t] = pos
        if rng.random() < p_restart:
            pos = int(rng.integers(0, n))
        else:
            pos = (pos + 1) % n
    return idx


def moving_block_bootstrap_indices(n: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    """Draws Kunsch overlapping moving-block bootstrap indices of exact length `n`."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("bootstrap series length must be a positive integer")
    if (isinstance(block_len, (bool, np.bool_)) or not isinstance(block_len, (int, np.integer))
            or block_len < 1):
        raise ValueError("bootstrap block length must be a positive integer")
    L = min(block_len, n)
    n_blocks = int(np.ceil(n / float(L)))
    max_start = max(1, n - L + 1)
    starts = rng.integers(0, max_start, size=n_blocks)
    # Preserve each sampled start and circular-free contiguous block order;
    # broadcasting eliminates one temporary ndarray per sampled block.
    seq = (starts[:, None] + np.arange(L, dtype=int)[None, :]).reshape(-1)
    return seq[:n]


def run_stationary_block_bootstrap(
    data: np.ndarray,
    statistic_fn: Callable[[np.ndarray], float],
    mean_block_length: float = 6.0,
    n_replicates: int = 200,
    seed: int = 2026,
) -> BlockBootstrapResult:
    """Computes stationary bootstrap SE, percentile 95% CI, and jackknife BCa 95% CI."""
    from scipy.stats import norm

    if not isinstance(n_replicates, (int, np.integer)) or n_replicates < 2:
        raise ValueError("stationary bootstrap requires at least two replicates")
    if not np.isfinite(mean_block_length) or mean_block_length < 1.0:
        raise ValueError("mean block length must be finite and at least one")

    def evaluate(sample: np.ndarray) -> float:
        estimate = float(statistic_fn(sample))
        if not np.isfinite(estimate):
            raise ValueError("bootstrap requires a finite statistic on every sample")
        return estimate

    arr = np.asarray(data, dtype=float)
    n = len(arr)
    pt = evaluate(arr)
    if n < 6:
        return BlockBootstrapResult(pt, pt, 0.0, (pt, pt), (pt, pt), 0, mean_block_length)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_replicates, dtype=float)
    for b in range(n_replicates):
        idx = stationary_bootstrap_indices(n, mean_block_length, rng)
        boots[b] = evaluate(arr[idx])

    p_lo = float(np.quantile(boots, 0.025))
    p_hi = float(np.quantile(boots, 0.975))

    # Jackknife acceleration parameter `a` for BCa interval
    jack = np.array([evaluate(np.delete(arr, i, axis=0)) for i in range(n)], dtype=float)
    j_mean = float(np.mean(jack))
    diff = j_mean - jack
    num = float(np.sum(diff**3))
    den = 6.0 * (max(float(np.sum(diff**2)), 1e-18) ** 1.5)
    accel = float(np.clip(num / max(den, 1e-18), -0.4, 0.4))

    prop_below = float(np.clip(np.mean(boots < pt), 0.01, 0.99))
    z0 = float(norm.ppf(prop_below))

    def adj_q(z_alpha: float) -> float:
        denom = max(1.0 - accel * (z0 + z_alpha), 1e-6)
        q_prob = float(norm.cdf(z0 + (z0 + z_alpha) / denom))
        return float(np.quantile(boots, np.clip(q_prob, 0.005, 0.995)))

    bca_lo = adj_q(-1.95996)
    bca_hi = adj_q(1.95996)
    if bca_lo > bca_hi:
        bca_lo, bca_hi = p_lo, p_hi

    return BlockBootstrapResult(
        point_estimate=pt,
        bootstrap_mean=float(np.mean(boots)),
        bootstrap_se=float(np.std(boots, ddof=1)),
        percentile_ci95=(p_lo, p_hi),
        bca_ci95=(bca_lo, bca_hi),
        n_replicates=n_replicates,
        mean_block_length=mean_block_length,
    )
