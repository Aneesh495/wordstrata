"""Forecast sharpness, Diebold-Mariano equal-accuracy tests, and PIT uniformity audits.

Evaluates multi-horizon diachronic forecasting models rigorously against persistence
and damped-trend baselines using:
1. Diebold-Mariano (DM) test with Harvey-Leybourne-Newbold finite-sample correction
   and HAC Newey-West denominator on multi-step loss differentials.
2. Continuous Ranked Probability Score (CRPS) & interval Winkler score (sharpness + miscoverage penalty).
3. Probability Integral Transform (PIT) Kolmogorov-Smirnov uniformity check.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np


@dataclass
class DieboldMarianoResult:
    n_forecasts: int
    mean_loss_model: float
    mean_loss_baseline: float
    mean_loss_diff: float
    dm_stat: float
    p_value_two_sided: float
    skill_score: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_forecasts": int(self.n_forecasts),
            "mean_loss_model": round(self.mean_loss_model, 6),
            "mean_loss_baseline": round(self.mean_loss_baseline, 6),
            "mean_loss_diff": round(self.mean_loss_diff, 6),
            "dm_stat": round(self.dm_stat, 4),
            "p_value_two_sided": float(self.p_value_two_sided),
            "skill_score": round(self.skill_score, 4),
        }


def diebold_mariano_test(
    y_true: Sequence[float],
    pred_model: Sequence[float],
    pred_baseline: Sequence[float],
    horizon_h: int = 1,
) -> DieboldMarianoResult:
    """Tests whether model squared-error loss differs significantly from baseline under HAC."""
    from math import erfc, sqrt

    yt = np.asarray(y_true, dtype=float)
    pm = np.asarray(pred_model, dtype=float)
    pb = np.asarray(pred_baseline, dtype=float)
    n = len(yt)
    if n < 5:
        return DieboldMarianoResult(n, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)

    e_m = (yt - pm) ** 2
    e_b = (yt - pb) ** 2
    d = e_m - e_b  # negative d means model outperforms baseline
    d_mean = float(np.mean(d))
    dc = d - d_mean

    # Newey-West variance for h-step overlap
    lag_cap = max(0, min(horizon_h - 1, n - 2))
    gamma0 = float(np.dot(dc, dc)) / float(n)
    long_run = gamma0
    for k in range(1, lag_cap + 1):
        wk = 1.0 - k / float(lag_cap + 1)
        gk = float(np.dot(dc[k:], dc[:-k])) / float(n)
        long_run += 2.0 * wk * gk

    var_mean = max(long_run / float(n), 1e-12)
    dm_raw = d_mean / sqrt(var_mean)
    # Harvey-Leybourne-Newbold small-sample adjustment
    h = max(1, horizon_h)
    hln_factor = sqrt(max((n + 1.0 - 2.0 * h + h * (h - 1.0) / float(n)) / float(n), 1e-6))
    dm_adj = dm_raw * hln_factor
    p_val = float(erfc(abs(dm_adj) / sqrt(2.0)))

    loss_m = float(np.mean(e_m))
    loss_b = float(np.mean(e_b))
    skill = 1.0 - (loss_m / max(loss_b, 1e-12))
    return DieboldMarianoResult(n, loss_m, loss_b, d_mean, dm_adj, p_val, skill)


def winkler_interval_score(
    y_true: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    alpha: float = 0.2,
) -> Dict[str, float]:
    """Computes proper Winkler score balancing interval sharpness against miscoverage penalty."""
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if any(a.ndim != 1 for a in (yt, lo, hi)) or not (yt.shape == lo.shape == hi.shape):
        raise ValueError("observations and interval bounds must be equal-length vectors")
    if not all(np.isfinite(a).all() for a in (yt, lo, hi)):
        raise ValueError("observations and interval bounds must be finite")
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if np.any(lo > hi):
        raise ValueError("lower interval bounds must not exceed upper bounds")
    if len(yt) == 0:
        return {"winkler_score": 0.0, "empirical_coverage": 0.0, "mean_width": 0.0}

    widths = hi - lo
    below = np.maximum(lo - yt, 0.0)
    above = np.maximum(yt - hi, 0.0)
    scores = widths + (2.0 / alpha) * (below + above)
    covered = (yt >= lo) & (yt <= hi)
    return {
        "winkler_score": round(float(np.mean(scores)), 5),
        "empirical_coverage": round(float(np.mean(covered)), 4),
        "mean_width": round(float(np.mean(widths)), 5),
    }


def gaussian_crps(y_true: Sequence[float], mu: Sequence[float], sigma: Sequence[float]) -> float:
    """Closed-form strictly proper Continuous Ranked Probability Score for Normal forecasts."""
    from scipy.stats import norm

    yt = np.asarray(y_true, dtype=float)
    m = np.asarray(mu, dtype=float)
    s = np.maximum(np.asarray(sigma, dtype=float), 1e-8)
    z = (yt - m) / s
    crps = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def pit_uniformity_ks(y_true: Sequence[float], mu: Sequence[float], sigma: Sequence[float]) -> Dict[str, float]:
    """Checks Probabilistic Calibration via Probability Integral Transform KS distance vs U(0,1)."""
    from scipy.stats import kstest, norm

    yt = np.asarray(y_true, dtype=float)
    m = np.asarray(mu, dtype=float)
    s = np.maximum(np.asarray(sigma, dtype=float), 1e-8)
    pits = norm.cdf((yt - m) / s)
    stat, p_val = kstest(pits, "uniform")
    return {"pit_ks_stat": round(float(stat), 5), "pit_ks_p_value": float(p_val)}


@dataclass(frozen=True)
class BinaryReliabilityGroup:
    forecast: float
    observations: int
    positive_count: int


@dataclass(frozen=True)
class BinaryReliabilityReport:
    """Exact-value grouping; unlike coarse bins, no within-group spread."""

    brier_score: float
    reliability: float
    resolution: float
    uncertainty: float
    groups: tuple[BinaryReliabilityGroup, ...]


def binary_reliability_by_value(
    forecasts: Sequence[float], observations: Sequence[int]
) -> BinaryReliabilityReport:
    """Offline binary-event score study with distinct forecast values retained.

    This is an equal-weight mathematical diagnostic, not a fitted predictor.
    Exact floating-point forecast equality defines each group: nearby values
    are intentionally not rounded or bucketed. Empty/invalid inputs are errors.
    """
    p = np.asarray(forecasts, dtype=float)
    y = np.asarray(observations, dtype=float)
    if p.ndim != 1 or y.ndim != 1 or p.shape != y.shape or len(p) == 0:
        raise ValueError("forecasts and observations must be equal nonempty vectors")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("forecasts must be finite probabilities")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("observations must be binary")
    values, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
    positives = np.bincount(inverse, weights=y, minlength=len(values))
    freq = positives / counts
    weight = counts / len(p)
    base = float(np.mean(y))
    return BinaryReliabilityReport(
        brier_score=float(np.mean((p-y)**2)),
        reliability=float(np.sum(weight * (values-freq)**2)),
        resolution=float(np.sum(weight * (freq-base)**2)),
        uncertainty=base*(1-base),
        groups=tuple(BinaryReliabilityGroup(float(v), int(k), int(n))
                     for v, k, n in zip(values, counts, positives)),
    )
