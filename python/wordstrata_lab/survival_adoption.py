"""Censoring-aware Kaplan-Meier lexical survival analysis and S-curve logistic
adoption / orthographic replacement velocity models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit


@dataclass(frozen=True)
class KaplanMeierCurve:
    times: list[int]
    survival_probs: list[float]
    median_survival_time: float | None
    events_observed: int
    right_censored: int


@dataclass(frozen=True)
class LogisticAdoptionFit:
    asymptote_L: float
    growth_rate_k: float
    midpoint_year_t0: float
    t0_se_years: float
    r_squared: float
    converged: bool


def kaplan_meier_estimator(durations: np.ndarray, event_observed: np.ndarray) -> KaplanMeierCurve:
    """Computes the exact non-parametric Kaplan-Meier product-limit survival function
    S(t) = prod_{t_i <= t} (1 - d_i / n_i) accounting for right-censored lifetimes."""
    d = np.asarray(durations, dtype=np.int32)
    e = np.asarray(event_observed, dtype=bool)
    if d.size == 0:
        return KaplanMeierCurve([], [], None, 0, 0)

    unique_times = sorted(set(d[e].tolist()))
    surv = 1.0
    times_out: list[int] = [0]
    probs_out: list[float] = [1.0]
    median_time: float | None = None

    for t in unique_times:
        at_risk = int(np.sum(d >= t))
        events = int(np.sum((d == t) & e))
        if at_risk > 0:
            surv *= 1.0 - (events / at_risk)
        times_out.append(int(t))
        probs_out.append(float(surv))
        if median_time is None and surv <= 0.5:
            median_time = float(t)

    return KaplanMeierCurve(
        times=times_out,
        survival_probs=probs_out,
        median_survival_time=median_time,
        events_observed=int(np.sum(e)),
        right_censored=int(np.sum(~e)),
    )


def fit_logistic_adoption_scurve(
    years: np.ndarray,
    shares_or_rates: np.ndarray,
    mask: np.ndarray,
) -> LogisticAdoptionFit:
    """Fits the Piotrowski-law logistic S-curve `f(t) = L / (1 + exp(-k * (t - t0)))`
    for spelling replacement shares (e.g. `color / (color + colour)`) or neologism growth."""
    valid = mask & np.isfinite(shares_or_rates) & np.isfinite(years)
    t = years[valid].astype(np.float64)
    y = shares_or_rates[valid].astype(np.float64)
    if len(t) < 6:
        return LogisticAdoptionFit(0.0, 0.0, 0.0, 0.0, 0.0, False)

    def model(x: np.ndarray, L: float, k: float, t0: float) -> np.ndarray:
        return L / (1.0 + np.exp(-np.clip(k * (x - t0), -30.0, 30.0)))

    l_init = float(max(1e-3, np.percentile(y, 95)))
    t0_init = float(np.median(t))
    k_init = 0.05 if y[-1] >= y[0] else -0.05

    try:
        popt, pcov = curve_fit(
            model,
            t,
            y,
            p0=[l_init, k_init, t0_init],
            bounds=([1e-6, -1.0, float(t.min()) - 100.0], [max(1.5, l_init * 3.0), 1.0, float(t.max()) + 100.0]),
            maxfev=5000,
        )
        pred = model(t, *popt)
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
        t0_se = float(np.sqrt(max(0.0, pcov[2, 2]))) if np.all(np.isfinite(pcov)) else 0.0
        return LogisticAdoptionFit(
            asymptote_L=float(popt[0]),
            growth_rate_k=float(popt[1]),
            midpoint_year_t0=float(popt[2]),
            t0_se_years=t0_se,
            r_squared=float(r2),
            converged=True,
        )
    except Exception:
        return LogisticAdoptionFit(l_init, 0.0, t0_init, 0.0, 0.0, False)
