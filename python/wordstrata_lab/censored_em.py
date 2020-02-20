"""Expectation-Maximization solver for left-censored count regression (`Y_t <= c_t`).

Demonstrates exact EM updates for Google Books censoring (`count <= 40`):
- E-step: computes exact truncated-Poisson expectation E[Y_t | Y_t <= c_t, mu_t]
- M-step: updates log-linear trend parameters via weighted Poisson IRLS with `log(E_t)`
Comparing converged EM slope vs naive zero-filled and raw censored-floor substitution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from scipy.special import gammaln, logsumexp


@dataclass
class CensoredEmFit:
    em_intercept: float
    em_slope_per_decade: float
    zero_fill_naive_slope: float
    floor_sub_naive_slope: float
    em_iterations: int
    mean_imputed_censored_count: float
    converged: bool
    final_slope_delta: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "em_intercept": round(self.em_intercept, 5),
            "em_slope_per_decade": round(self.em_slope_per_decade, 5),
            "zero_fill_naive_slope": round(self.zero_fill_naive_slope, 5),
            "floor_sub_naive_slope": round(self.floor_sub_naive_slope, 5),
            "em_iterations": int(self.em_iterations),
            "mean_imputed_censored_count": round(self.mean_imputed_censored_count, 3),
            "converged": bool(self.converged),
            "final_slope_delta": float(self.final_slope_delta),
        }


def _truncated_poisson_expectation(mu: float, floor: int) -> float:
    """Computes exact E[Y | Y <= floor] for Y ~ Poisson(mu) without underflow."""
    ks = np.arange(0, floor + 1, dtype=float)
    mu_safe = max(mu, 1e-8)
    log_pmf = ks * np.log(mu_safe) - mu_safe - gammaln(ks + 1.0)
    log_z = float(logsumexp(log_pmf))
    probs = np.exp(log_pmf - log_z)
    return float(np.sum(ks * probs))


def _weighted_poisson_irls(
    X: np.ndarray,
    y: np.ndarray,
    log_exp: np.ndarray,
    n_iter: int = 12,
) -> np.ndarray:
    p = X.shape[1]
    beta = np.zeros(p, dtype=float)
    rate0 = max(float(np.sum(y) / max(float(np.sum(np.exp(log_exp))), 1.0)), 1e-12)
    beta[0] = float(np.log(rate0))
    for _ in range(n_iter):
        eta = np.clip(X @ beta + log_exp, -22.0, 22.0)
        mu = np.exp(eta)
        w = np.maximum(mu, 1e-10)
        z = (eta - log_exp) + (y - mu) / w
        H = (X.T * w) @ X + 1e-6 * np.eye(p)
        try:
            beta_new = np.linalg.solve(H, X.T @ (w * z))
        except np.linalg.LinAlgError:
            break
        if np.max(np.abs(beta_new - beta)) < 1e-7:
            beta = beta_new
            break
        beta = beta_new
    return beta


def fit_left_censored_poisson_em(
    years: Sequence[int],
    observed_counts: Sequence[float],
    exposure: Sequence[float],
    is_censored: Sequence[bool],
    censor_floor: int = 40,
    max_em_iters: int = 40,
    tol: float = 1e-5,
) -> CensoredEmFit:
    """Runs EM left-censored count regression comparing against naive substitutions."""
    yr = np.asarray(years, dtype=float)
    y_obs = np.asarray(observed_counts, dtype=float)
    exp_arr = np.maximum(np.asarray(exposure, dtype=float), 1.0)
    cens = np.asarray(is_censored, dtype=bool)
    n = len(yr)
    if n < 6 or int(np.sum(~cens)) < 4:
        return CensoredEmFit(0.0, 0.0, 0.0, 0.0, 0, 0.0, False, 0.0)

    t_dec = (yr - float(np.mean(yr))) / 10.0
    X = np.column_stack([np.ones(n), t_dec])
    log_exp = np.log(exp_arr)

    y_zero = np.where(cens, 0.0, y_obs)
    y_floor = np.where(cens, float(censor_floor), y_obs)
    beta_zero = _weighted_poisson_irls(X, y_zero, log_exp)
    beta_floor = _weighted_poisson_irls(X, y_floor, log_exp)

    # Initialize EM from non-censored years only
    beta = _weighted_poisson_irls(X[~cens], y_obs[~cens], log_exp[~cens])
    y_work = y_obs.copy()
    iters = 0
    converged = False
    last_delta = 1.0

    for it in range(max_em_iters):
        iters = it + 1
        mu_cur = np.exp(np.clip(X @ beta + log_exp, -22.0, 22.0))
        for idx in np.where(cens)[0]:
            y_work[idx] = _truncated_poisson_expectation(float(mu_cur[idx]), censor_floor)
        beta_next = _weighted_poisson_irls(X, y_work, log_exp)
        last_delta = float(abs(beta_next[1] - beta[1]))
        beta = beta_next
        if last_delta < tol:
            converged = True
            break

    mean_imp = float(np.mean(y_work[cens])) if np.any(cens) else 0.0
    return CensoredEmFit(
        em_intercept=float(beta[0]),
        em_slope_per_decade=float(beta[1]),
        zero_fill_naive_slope=float(beta_zero[1]),
        floor_sub_naive_slope=float(beta_floor[1]),
        em_iterations=iters,
        mean_imputed_censored_count=mean_imp,
        converged=converged,
        final_slope_delta=last_delta,
    )
