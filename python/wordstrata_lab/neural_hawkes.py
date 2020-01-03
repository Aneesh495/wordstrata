"""Discrete-time Self-Exciting Hawkes intensity model for historical lexical bursts.

Models annual burst / surplus word-rate intensities as an additive exogenous rate mu_t
plus exponentially decaying self-excitation triggered by past surges:
  lambda_t = exp(log_mu) + sum_{s < t} alpha * exp(-beta * (t - s)) * excess_{s}
allowing quantification of:
- Baseline exogenous rate `mu`
- Branching / contagion ratio `alpha / beta` (< 1 stationary subcritical virality)
- Mean burst persistence half-life `ln(2) / beta` (in years)
- AIC comparison against a flat homogeneous Poisson baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from scipy.optimize import minimize


@dataclass
class HawkesFitResult:
    n_years: int
    baseline_mu: float
    excitation_alpha: float
    decay_beta: float
    branching_ratio: float
    half_life_years: float
    loglik_hawkes: float
    loglik_poisson_null: float
    aic_improvement: float
    converged: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_years": int(self.n_years),
            "baseline_mu": round(self.baseline_mu, 4),
            "excitation_alpha": round(self.excitation_alpha, 5),
            "decay_beta": round(self.decay_beta, 5),
            "branching_ratio": round(self.branching_ratio, 4),
            "half_life_years": round(self.half_life_years, 2),
            "loglik_hawkes": round(self.loglik_hawkes, 3),
            "loglik_poisson_null": round(self.loglik_poisson_null, 3),
            "aic_improvement": round(self.aic_improvement, 3),
            "converged": bool(self.converged),
        }


def simulate_discrete_hawkes(
    n_years: int = 80,
    mu: float = 5.0,
    alpha: float = 0.25,
    beta: float = 0.45,
    seed: int = 404,
) -> List[float]:
    """Generates exact discrete-time Poisson-Hawkes burst counts."""
    rng = np.random.default_rng(seed)
    y = np.zeros(n_years, dtype=float)
    state = 0.0
    decay = float(np.exp(-beta))
    for t in range(n_years):
        lam = max(mu + alpha * state, 1e-4)
        y[t] = float(rng.poisson(lam))
        state = state * decay + y[t]
    return y.tolist()


def fit_discrete_hawkes(
    years: Sequence[int],
    counts_or_scaled_ppm: Sequence[float],
) -> HawkesFitResult:
    """Fits discrete-time Poisson-Hawkes process with recursive O(T) log-likelihood."""
    yr = np.asarray(years, dtype=int)
    y = np.maximum(np.asarray(counts_or_scaled_ppm, dtype=float), 0.0)
    order = np.argsort(yr)
    y = y[order]
    n = len(y)
    if n < 10:
        return HawkesFitResult(n, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)

    mean_y = max(float(np.mean(y)), 0.1)
    from math import lgamma

    const_norm = sum(lgamma(float(round(val)) + 1.0) for val in y)
    ll_null = float(np.sum(y * np.log(mean_y) - mean_y)) - const_norm

    # Optimize [log(mu), logit(eta_branch), log(beta)] enforcing alpha / (1 - exp(-beta)) constraint via decay rate
    # State recursion uses discrete kernel R_t = e^{-beta} * R_{t-1} + y_{t-1}, sum kernel = 1 / (1 - e^{-beta})
    # Stationary condition requires alpha / (1 - exp(-beta)) < 0.98
    def neg_ll(theta: np.ndarray) -> float:
        mu = float(np.exp(theta[0]))
        branch = 0.96 / (1.0 + float(np.exp(-theta[1])))
        beta = float(np.exp(theta[2]))
        decay = float(np.exp(-beta))
        alpha = branch * (1.0 - decay)

        state = 0.0
        ll = 0.0
        for t in range(n):
            lam = max(mu + alpha * state, 1e-8)
            ll += y[t] * float(np.log(lam)) - lam
            state = state * decay + y[t]
        return float(-ll + const_norm + 1e-3 * (theta[1] ** 2))

    init = np.array([np.log(mean_y * 0.6), 0.0, np.log(0.45)], dtype=float)
    bounds = [(np.log(1e-4), np.log(mean_y * 3.0 + 1.0)), (-6.0, 4.0), (np.log(0.05), np.log(3.0))]
    res = minimize(neg_ll, init, method="L-BFGS-B", bounds=bounds)

    mu_hat = float(np.exp(res.x[0]))
    branch_hat = 0.96 / (1.0 + float(np.exp(-res.x[1])))
    beta_hat = float(np.exp(res.x[2]))
    decay_hat = float(np.exp(-beta_hat))
    alpha_hat = branch_hat * (1.0 - decay_hat)

    ll_hawkes = -float(res.fun) + 1e-3 * float(res.x[1] ** 2)
    aic_null = -2.0 * ll_null + 2.0 * 1.0
    aic_hwk = -2.0 * ll_hawkes + 2.0 * 3.0
    half_life = float(np.log(2.0) / max(beta_hat, 1e-6))

    return HawkesFitResult(
        n_years=n,
        baseline_mu=mu_hat,
        excitation_alpha=alpha_hat,
        decay_beta=beta_hat,
        branching_ratio=branch_hat,
        half_life_years=half_life,
        loglik_hawkes=ll_hawkes,
        loglik_poisson_null=ll_null,
        aic_improvement=aic_null - aic_hwk,
        converged=bool(res.success),
    )
