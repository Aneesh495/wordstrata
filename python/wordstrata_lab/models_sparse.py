"""Sparse / Hurdle count models, Empirical Bayes shrinkage, and multi-window baselines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln


@dataclass(frozen=True)
class HurdleCountFit:
    zero_gate_intercept: float
    zero_gate_slope: float
    count_intercept: float
    count_slope: float
    log_likelihood: float
    aic: float
    bic: float
    zero_fraction: float
    converged: bool


def fit_hurdle_poisson_offset(
    years: np.ndarray,
    counts: np.ndarray,
    log_exposure: np.ndarray,
    measurable_mask: np.ndarray,
) -> HurdleCountFit:
    """Fits a two-part Hurdle Poisson model with log(exposure) offset strictly on
    measurable counts (e.g., raw-enumerated reference corpora where zeros are true zeros):
    Part 1: Logistic presence model P(Y_t > 0 | t, log E_t).
    Part 2: Zero-truncated Poisson count model for Y_t > 0."""
    valid = measurable_mask & np.isfinite(counts) & np.isfinite(log_exposure) & (counts >= 0)
    if np.sum(valid) < 6:
        return HurdleCountFit(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)

    y = counts[valid]
    off = log_exposure[valid]
    t_mid = float(np.mean(years[valid]))
    x = (years[valid] - t_mid) / 10.0
    is_pos = (y > 0).astype(np.float64)
    zero_frac = float(1.0 - np.mean(is_pos))

    # Part 1: Penalized logistic regression for P(Y > 0)
    def nll_gate(p: np.ndarray) -> float:
        logits = np.clip(p[0] + p[1] * x + 0.2 * off, -20.0, 20.0)
        prob = np.clip(expit(logits), 1e-9, 1.0 - 1e-9)
        ll = np.sum(is_pos * np.log(prob) + (1.0 - is_pos) * np.log(1.0 - prob))
        return float(-ll + 1e-3 * (p[1] ** 2))

    res_g = minimize(nll_gate, np.array([0.0, 0.0]), method="BFGS")

    # Part 2: Zero-truncated Poisson on positive observations
    pos = y > 0
    if np.sum(pos) < 3:
        return HurdleCountFit(
            float(res_g.x[0]),
            float(res_g.x[1]),
            0.0,
            0.0,
            float(-res_g.fun),
            0.0,
            0.0,
            zero_frac,
            False,
        )

    yp = y[pos]
    xp = x[pos]
    op = off[pos]

    def nll_trunc(p: np.ndarray) -> float:
        eta = np.clip(op + p[0] + p[1] * xp, -18.0, 18.0)
        lam = np.exp(eta)
        # Factor lambda out of the nonzero normalization before taking logs.
        # log((1-exp(-lambda))/lambda) has the expansion
        # -lambda/2 + lambda^2/24 - lambda^4/2880 + O(lambda^6).
        # For y=1 the large eta terms cancel symbolically, not numerically.
        correction = np.where(
            lam <= 1e-3,
            -lam / 2.0 + lam * lam / 24.0 - lam**4 / 2880.0,
            np.log(-np.expm1(-lam)) - eta,
        )
        losses = (1.0 - yp) * eta + lam + correction + gammaln(yp + 1.0)
        return float(np.sum(losses) + 1e-3 * (p[1] ** 2))

    res_c = minimize(nll_trunc, np.array([0.0, 0.0]), method="BFGS")
    tot_ll = float(-(res_g.fun + res_c.fun))
    n_tot = len(y)
    aic = 2.0 * 4.0 - 2.0 * tot_ll
    bic = 4.0 * np.log(max(2, n_tot)) - 2.0 * tot_ll

    return HurdleCountFit(
        zero_gate_intercept=float(res_g.x[0]),
        zero_gate_slope=float(res_g.x[1]),
        count_intercept=float(res_c.x[0]),
        count_slope=float(res_c.x[1]),
        log_likelihood=tot_ll,
        aic=float(aic),
        bic=float(bic),
        zero_fraction=zero_frac,
        converged=bool(res_g.success and res_c.success),
    )


def empirical_bayes_shrinkage(
    raw_slopes: np.ndarray, std_errors: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """James-Stein / normal-normal Empirical Bayes shrinkage across a cohort of
    heterogeneous-exposure word slopes, pulling noisy rare-word estimates toward
    the cohort prior mean."""
    valid = np.isfinite(raw_slopes) & np.isfinite(std_errors) & (std_errors > 0)
    if np.sum(valid) < 3:
        return raw_slopes.copy(), 0.0, 1.0

    s = raw_slopes[valid]
    se2 = std_errors[valid] ** 2
    prior_mean = float(np.median(s))
    total_var = float(np.var(s))
    prior_var = max(1e-6, total_var - float(np.median(se2)))

    shrunk = raw_slopes.copy()
    weight = prior_var / (prior_var + se2)
    shrunk[valid] = weight * s + (1.0 - weight) * prior_mean
    return shrunk, prior_mean, prior_var


def compare_window_lengths(
    years: np.ndarray,
    ppm: np.ndarray,
    obs_mask: np.ndarray,
    windows: tuple[int, ...] = (5, 10, 20, 40),
) -> dict[int, float]:
    """Computes annualized log-ppm trend slopes across multiple trailing window lengths
    on observed points only (never bridging missing gaps)."""
    out: dict[int, float] = {}
    valid = obs_mask & np.isfinite(ppm) & (ppm > 0)
    if np.sum(valid) < 4:
        return out
    vy = years[valid]
    vp = np.log(ppm[valid])
    max_y = int(vy.max())
    for w in windows:
        mask = vy >= (max_y - w + 1)
        if np.sum(mask) < 3:
            continue
        x = vy[mask] - np.mean(vy[mask])
        denom = float(np.sum(x * x))
        if denom > 0:
            slope = float(np.sum(x * (vp[mask] - np.mean(vp[mask]))) / denom)
            out[w] = slope * 10.0  # per decade
    return out
