"""Diachronic capitalization-shift and homograph disambiguation modeling P(strict_lower | total)
and quasi-binomial / Beta-Binomial variance inflation for capitonym series."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class HomographContaminationReport:
    """Measures strict-case vs case-folded discrepancy across observed years."""

    term: str
    mean_lowercase_share: float
    min_lowercase_share: float
    max_lowercase_share: float
    trend_slope_per_decade: float
    beta_binomial_dispersion: float
    crossover_year_50pct: int | None
    severe_capitonym_drift: bool


def fit_beta_binomial_dispersion(successes: Sequence[float], totals: Sequence[float]) -> float:
    """Estimates Betabinomial / Williams overdispersion phi in [0, 1) cleanly via method-of-moments."""
    k = np.asarray(successes, dtype=np.float64)
    n = np.asarray(totals, dtype=np.float64)
    valid = (n >= 2.0) & np.isfinite(k) & np.isfinite(n)
    k = k[valid]
    n = n[valid]
    if k.size < 4:
        return 0.0
    p_hat = np.clip(k / n, 0.0, 1.0)
    p_bar = float(np.sum(k) / np.sum(n))
    v_binom = max(1e-12, p_bar * (1.0 - p_bar))
    # Weighted variance of residuals standardized by binomial variance
    w = n
    emp_var = float(np.sum(w * ((p_hat - p_bar) ** 2)) / max(1e-9, np.sum(w)))
    mean_inv_n = float(np.mean(1.0 / n))
    denom = max(1e-9, v_binom * max(1e-4, 1.0 - mean_inv_n))
    raw_rho = (emp_var - v_binom * mean_inv_n) / denom
    return round(float(np.clip(raw_rho, 0.0, 0.99)), 5)


def evaluate_homograph_case_shift(
    term: str,
    years: Sequence[int],
    strict_lower_counts: Sequence[float],
    case_folded_counts: Sequence[float],
) -> HomographContaminationReport:
    """Fits weighted logistic trend for lowercase share inside a case-folded total."""
    yrs = np.asarray(years, dtype=np.float64)
    low = np.asarray(strict_lower_counts, dtype=np.float64)
    tot = np.asarray(case_folded_counts, dtype=np.float64)

    mask = (tot > 0.0) & np.isfinite(low) & np.isfinite(tot) & (low >= 0.0)
    yrs = yrs[mask]
    low = np.minimum(low[mask], tot[mask])
    tot = tot[mask]
    if yrs.size < 4:
        return HomographContaminationReport(
            term=term,
            mean_lowercase_share=1.0,
            min_lowercase_share=1.0,
            max_lowercase_share=1.0,
            trend_slope_per_decade=0.0,
            beta_binomial_dispersion=0.0,
            crossover_year_50pct=None,
            severe_capitonym_drift=False,
        )

    shares = low / tot
    phi = fit_beta_binomial_dispersion(low, tot)
    t_centered = (yrs - np.mean(yrs)) / 10.0  # per decade

    def nll(theta: np.ndarray) -> float:
        a, b = theta
        eta = np.clip(a + b * t_centered, -15.0, 15.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        # Down-weight overdispersed binomial likelihood
        wt = 1.0 / (1.0 + phi * np.maximum(0.0, tot - 1.0))
        ll = wt * (low * np.log(np.maximum(1e-12, p)) + (tot - low) * np.log(np.maximum(1e-12, 1.0 - p)))
        return float(-np.sum(ll) + 0.05 * (b * b))

    opt = minimize(nll, np.array([0.0, 0.0]), method="BFGS")
    a_hat, b_hat = float(opt.x[0]), float(opt.x[1])

    crossover: int | None = None
    if abs(b_hat) > 0.05:
        t_cross = -a_hat / b_hat
        yr_cross = int(round(np.mean(yrs) + t_cross * 10.0))
        if int(yrs.min()) - 20 <= yr_cross <= int(yrs.max()) + 20:
            crossover = yr_cross

    spread = float(np.max(shares) - np.min(shares))
    severe = (spread >= 0.25) or (float(np.min(shares)) < 0.60 and float(np.mean(shares)) < 0.90)

    return HomographContaminationReport(
        term=term,
        mean_lowercase_share=round(float(np.mean(shares)), 4),
        min_lowercase_share=round(float(np.min(shares)), 4),
        max_lowercase_share=round(float(np.max(shares)), 4),
        trend_slope_per_decade=round(b_hat, 5),
        beta_binomial_dispersion=phi,
        crossover_year_50pct=crossover,
        severe_capitonym_drift=bool(severe),
    )
