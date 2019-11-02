"""Exact dynamic-programming Bayesian change-point detection for lexical count rates.

Implements offline exact marginal-likelihood segmentation with a conjugate
Gamma-Poisson rate prior and geometric regime-duration hazard, producing:
1. Posterior distribution over number and locations of regime transitions.
2. Per-year posterior changepoint probability P(changepoint at t | data).
3. Exact Viterbi MAP segmentation into stationary lexical rate regimes.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lgamma
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class BayesianRegime:
    start_year: int
    end_year: int
    n_years: int
    total_counts: float
    total_exposure: float
    posterior_mean_ppm: float
    ci95_low_ppm: float
    ci95_high_ppm: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "start_year": int(self.start_year),
            "end_year": int(self.end_year),
            "n_years": int(self.n_years),
            "total_counts": float(self.total_counts),
            "total_exposure": float(self.total_exposure),
            "posterior_mean_ppm": round(self.posterior_mean_ppm, 6),
            "ci95_low_ppm": round(self.ci95_low_ppm, 6),
            "ci95_high_ppm": round(self.ci95_high_ppm, 6),
        }


@dataclass
class BayesianChangepointResult:
    map_changepoint_years: List[int]
    regimes: List[BayesianRegime]
    annual_cp_posterior: Dict[int, float]
    log_marginal_evidence: float
    expected_num_breaks: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "map_changepoint_years": self.map_changepoint_years,
            "regimes": [r.to_dict() for r in self.regimes],
            "top_posterior_years": sorted(
                ((int(y), round(float(p), 4)) for y, p in self.annual_cp_posterior.items() if p >= 0.05),
                key=lambda x: x[1],
                reverse=True,
            )[:10],
            "log_marginal_evidence": round(self.log_marginal_evidence, 4),
            "expected_num_breaks": round(self.expected_num_breaks, 4),
        }


def _logsumexp(vals: np.ndarray) -> float:
    if len(vals) == 0:
        return -np.inf
    m = float(np.max(vals))
    if not np.isfinite(m):
        return -np.inf
    return m + float(np.log(np.sum(np.exp(vals - m))))


def _gamma_poisson_seg_log_ml(
    sum_y: float,
    sum_exp_millions: float,
    alpha0: float,
    beta0: float,
) -> float:
    """Exact marginal log-likelihood of a Poisson segment with Gamma(alpha0, beta0) prior on ppm."""
    # P(y | E, alpha0, beta0) proportional to:
    # (beta0^alpha0 / Gamma(alpha0)) * Gamma(alpha0 + sum_y) / (beta0 + sum_E)^(alpha0 + sum_y)
    # Summed factorial term lgamma(y_i + 1) is constant across partitions and omitted identically.
    a_post = alpha0 + sum_y
    b_post = beta0 + sum_exp_millions
    return (
        alpha0 * float(np.log(max(beta0, 1e-12)))
        - lgamma(alpha0)
        + lgamma(a_post)
        - a_post * float(np.log(max(b_post, 1e-12)))
    )


def detect_bayesian_changepoints(
    years: Sequence[int],
    counts: Sequence[float],
    exposure: Sequence[float],
    hazard_prob: float = 0.025,
    min_segment_len: int = 4,
    prior_strength: float = 1.0,
) -> BayesianChangepointResult:
    """Runs forward-backward exact DP segmentation on observed lexical rate series."""
    n = len(years)
    if n < 2 * min_segment_len:
        tot_y = float(np.sum(counts)) if n > 0 else 0.0
        tot_e = float(np.sum(exposure)) if n > 0 else 1.0
        mean_ppm = 1e6 * tot_y / max(tot_e, 1.0)
        return BayesianChangepointResult(
            map_changepoint_years=[],
            regimes=[
                BayesianRegime(
                    start_year=int(years[0]) if n else 0,
                    end_year=int(years[-1]) if n else 0,
                    n_years=n,
                    total_counts=tot_y,
                    total_exposure=tot_e,
                    posterior_mean_ppm=mean_ppm,
                    ci95_low_ppm=mean_ppm,
                    ci95_high_ppm=mean_ppm,
                )
            ]
            if n
            else [],
            annual_cp_posterior={},
            log_marginal_evidence=0.0,
            expected_num_breaks=0.0,
        )

    order = np.argsort(np.asarray(years, dtype=int))
    yr = np.asarray(years, dtype=int)[order]
    y = np.asarray(counts, dtype=float)[order]
    exp_m = np.maximum(np.asarray(exposure, dtype=float)[order] / 1e6, 1e-9)

    global_ppm = max(float(np.sum(y) / max(float(np.sum(exp_m)), 1e-9)), 1e-4)
    alpha0 = max(prior_strength, 0.2)
    beta0 = alpha0 / global_ppm

    # Prefix sums for O(1) segment sufficient statistics
    pref_y = np.concatenate([[0.0], np.cumsum(y)])
    pref_e = np.concatenate([[0.0], np.cumsum(exp_m)])

    # Precompute segment log marginal likelihood matrix seg_ll[i, j] for 0 <= i < j <= n (j - i >= min_segment_len)
    seg_ll = np.full((n + 1, n + 1), -np.inf, dtype=float)
    for i in range(n):
        for j in range(i + min_segment_len, n + 1):
            sy = float(pref_y[j] - pref_y[i])
            se = float(pref_e[j] - pref_e[i])
            seg_ll[i, j] = _gamma_poisson_seg_log_ml(sy, se, alpha0, beta0)

    log_h = float(np.log(np.clip(hazard_prob, 1e-6, 0.5)))
    log_1mh = float(np.log(1.0 - np.clip(hazard_prob, 1e-6, 0.5)))

    # Forward marginal likelihood F[j] = log P(y_{0:j}, split after j) and backward B[i] = log P(y_{i:n} | split at i)
    # Segment length d carries geometric duration weight (d - 1)*log(1 - h) + log(h) (final segment omits trailing hazard).
    F = np.full(n + 1, -np.inf, dtype=float)
    F[0] = 0.0
    for j in range(min_segment_len, n + 1):
        cands = []
        penalty_tail = 0.0 if j == n else log_h
        for i in range(0, j - min_segment_len + 1):
            if np.isfinite(F[i]) and np.isfinite(seg_ll[i, j]):
                dur_pen = (j - i - 1) * log_1mh + penalty_tail
                cands.append(F[i] + seg_ll[i, j] + dur_pen)
        F[j] = _logsumexp(np.asarray(cands, dtype=float))

    B = np.full(n + 1, -np.inf, dtype=float)
    B[n] = 0.0
    for i in range(n - min_segment_len, -1, -1):
        cands = []
        for j in range(i + min_segment_len, n + 1):
            if np.isfinite(B[j]) and np.isfinite(seg_ll[i, j]):
                penalty_tail = 0.0 if j == n else log_h
                dur_pen = (j - i - 1) * log_1mh + penalty_tail
                cands.append(seg_ll[i, j] + dur_pen + B[j])
        B[i] = _logsumexp(np.asarray(cands, dtype=float))

    total_log_ml = float(F[n])

    # Posterior probability that a regime boundary occurs cleanly between index t-1 and t (start of new regime at yr[t])
    annual_cp: Dict[int, float] = {}
    expected_breaks = 0.0
    for t in range(1, n):
        if np.isfinite(F[t]) and np.isfinite(B[t]) and np.isfinite(total_log_ml):
            prob = float(np.exp(np.clip(F[t] + B[t] - total_log_ml, -50.0, 0.0)))
        else:
            prob = 0.0
        annual_cp[int(yr[t])] = prob
        expected_breaks += prob

    # Viterbi MAP segmentation
    V = np.full(n + 1, -np.inf, dtype=float)
    back = np.full(n + 1, -1, dtype=int)
    V[0] = 0.0
    for j in range(min_segment_len, n + 1):
        penalty_tail = 0.0 if j == n else log_h
        best_val = -np.inf
        best_i = 0
        for i in range(0, j - min_segment_len + 1):
            if np.isfinite(V[i]) and np.isfinite(seg_ll[i, j]):
                dur_pen = (j - i - 1) * log_1mh + penalty_tail
                cand = V[i] + seg_ll[i, j] + dur_pen
                if cand > best_val:
                    best_val = cand
                    best_i = i
        V[j] = best_val
        back[j] = best_i

    bounds: List[tuple[int, int]] = []
    cur = n
    while cur > 0:
        prev = int(back[cur])
        if prev < 0:
            bounds.append((0, cur))
            break
        bounds.append((prev, cur))
        cur = prev
    bounds.reverse()

    cp_years = [int(yr[a]) for a, _ in bounds[1:]]
    regimes: List[BayesianRegime] = []
    for a, b in bounds:
        sy = float(pref_y[b] - pref_y[a])
        se = float(pref_e[b] - pref_e[a])
        a_post = alpha0 + sy
        b_post = beta0 + se
        mean_ppm = a_post / b_post
        # Normal approximation to Gamma(a_post, b_post) CI when a_post >= 10, exact quantile otherwise
        from scipy.stats import gamma as gamma_dist

        lo = float(gamma_dist.ppf(0.025, a=a_post, scale=1.0 / b_post))
        hi = float(gamma_dist.ppf(0.975, a=a_post, scale=1.0 / b_post))
        regimes.append(
            BayesianRegime(
                start_year=int(yr[a]),
                end_year=int(yr[b - 1]),
                n_years=int(b - a),
                total_counts=sy,
                total_exposure=se * 1e6,
                posterior_mean_ppm=mean_ppm,
                ci95_low_ppm=lo,
                ci95_high_ppm=hi,
            )
        )

    return BayesianChangepointResult(
        map_changepoint_years=cp_years,
        regimes=regimes,
        annual_cp_posterior=annual_cp,
        log_marginal_evidence=total_log_ml,
        expected_num_breaks=expected_breaks,
    )
