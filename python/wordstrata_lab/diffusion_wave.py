"""Bass innovation/imitation diffusion and Gompertz asymmetric S-curve models.

Models the adoption trajectory of lexical innovations:
1. Bass Diffusion Cumulative & Adoption Rate curve:
   F(t) = (1 - exp(-(p + q) t)) / (1 + (q / p) exp(-(p + q) t))
   separating external innovation (p) from internal social/print imitation (q).
2. Asymmetric Gompertz adoption model for slow-onset / rapid-rise or rapid-onset shifts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
from scipy.optimize import least_squares


@dataclass
class BassDiffusionFit:
    p_innovation: float
    q_imitation: float
    ceiling_ppm: float
    t0_onset_year: float
    inflection_year: float
    imitation_to_innovation_ratio: float
    rmse_ppm: float
    aic: float
    converged: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "p_innovation": round(self.p_innovation, 5),
            "q_imitation": round(self.q_imitation, 5),
            "ceiling_ppm": round(self.ceiling_ppm, 4),
            "t0_onset_year": round(self.t0_onset_year, 2),
            "inflection_year": round(self.inflection_year, 2),
            "imitation_to_innovation_ratio": round(self.imitation_to_innovation_ratio, 3),
            "rmse_ppm": round(self.rmse_ppm, 5),
            "aic": round(self.aic, 3),
            "converged": bool(self.converged),
        }


@dataclass
class GompertzFit:
    ceiling_ppm: float
    growth_rate_b: float
    inflection_year: float
    rmse_ppm: float
    aic: float
    converged: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "ceiling_ppm": round(self.ceiling_ppm, 4),
            "growth_rate_b": round(self.growth_rate_b, 5),
            "inflection_year": round(self.inflection_year, 2),
            "rmse_ppm": round(self.rmse_ppm, 5),
            "aic": round(self.aic, 3),
            "converged": bool(self.converged),
        }


def bass_cdf(dt: np.ndarray, p: float, q: float) -> np.ndarray:
    pq = p + q
    exp_term = np.exp(-np.clip(pq * np.maximum(dt, 0.0), 0.0, 50.0))
    val = (1.0 - exp_term) / (1.0 + (q / max(p, 1e-8)) * exp_term)
    return np.where(dt >= 0.0, val, 0.0)


def fit_bass_diffusion(
    years: Sequence[int],
    ppm: Sequence[float],
    obs_mask: Sequence[bool] | None = None,
) -> BassDiffusionFit:
    """Fits generalized Bass cumulative S-curve to historical adoption ppm series."""
    yr_all = np.asarray(years, dtype=float)
    y_all = np.asarray(ppm, dtype=float)
    if obs_mask is not None:
        mask = np.asarray(obs_mask, dtype=bool) & np.isfinite(y_all)
    else:
        mask = np.isfinite(y_all)
    yr = yr_all[mask]
    y = np.maximum(y_all[mask], 0.0)
    n = len(yr)
    if n < 8:
        return BassDiffusionFit(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)

    order = np.argsort(yr)
    yr = yr[order]
    y = y[order]

    y_max = max(float(np.max(y)), 1e-4)
    y_min_yr = float(yr[0])
    y_max_yr = float(yr[-1])

    # Params: log(p), log(q), log(K), t0
    mid_yr = float(yr[int(np.argmin(np.abs(y - 0.5 * y_max)))])
    init = np.array([np.log(0.015), np.log(0.18), np.log(y_max * 1.05), max(y_min_yr, mid_yr - 15.0)])
    lo = np.array([np.log(1e-5), np.log(1e-4), np.log(y_max * 0.5), y_min_yr - 40.0])
    hi = np.array([np.log(0.5), np.log(1.2), np.log(y_max * 4.0), y_max_yr - 2.0])

    def resid(theta: np.ndarray) -> np.ndarray:
        p = np.exp(theta[0])
        q = np.exp(theta[1])
        k_ceil = np.exp(theta[2])
        t0 = theta[3]
        pred = k_ceil * bass_cdf(yr - t0, p, q)
        return pred - y

    res = least_squares(resid, init, bounds=(lo, hi), max_nfev=400)
    p_hat = float(np.exp(res.x[0]))
    q_hat = float(np.exp(res.x[1]))
    k_hat = float(np.exp(res.x[2]))
    t0_hat = float(res.x[3])

    # Analytical peak-adoption / inflection time t* = ln(q / p) / (p + q) when q > p
    pq = p_hat + q_hat
    dt_star = float(np.log(max(q_hat / max(p_hat, 1e-8), 1.0)) / max(pq, 1e-8)) if q_hat > p_hat else 0.0
    inflect = t0_hat + dt_star
    sse = max(float(np.sum(res.fun**2)), 1e-12)
    rmse = float(np.sqrt(sse / n))
    aic = n * float(np.log(sse / n)) + 2.0 * 4.0

    return BassDiffusionFit(
        p_innovation=p_hat,
        q_imitation=q_hat,
        ceiling_ppm=k_hat,
        t0_onset_year=t0_hat,
        inflection_year=inflect,
        imitation_to_innovation_ratio=q_hat / max(p_hat, 1e-8),
        rmse_ppm=rmse,
        aic=aic,
        converged=bool(res.success),
    )


def fit_gompertz_adoption(
    years: Sequence[int],
    ppm: Sequence[float],
    obs_mask: Sequence[bool] | None = None,
) -> GompertzFit:
    """Fits 3-parameter asymmetric Gompertz S-curve K * exp(-exp(-b * (t - t_inf)))."""
    yr_all = np.asarray(years, dtype=float)
    y_all = np.asarray(ppm, dtype=float)
    if obs_mask is not None:
        mask = np.asarray(obs_mask, dtype=bool) & np.isfinite(y_all)
    else:
        mask = np.isfinite(y_all)
    yr = yr_all[mask]
    y = np.maximum(y_all[mask], 0.0)
    n = len(yr)
    if n < 8:
        return GompertzFit(0.0, 0.0, 0.0, 0.0, 0.0, False)

    order = np.argsort(yr)
    yr = yr[order]
    y = y[order]
    y_max = max(float(np.max(y)), 1e-4)
    mid_yr = float(yr[int(np.argmin(np.abs(y - 0.368 * y_max)))])

    init = np.array([np.log(y_max * 1.1), np.log(0.12), mid_yr])
    lo = np.array([np.log(y_max * 0.5), np.log(1e-3), float(yr[0]) - 30.0])
    hi = np.array([np.log(y_max * 5.0), np.log(1.5), float(yr[-1]) + 20.0])

    def resid(theta: np.ndarray) -> np.ndarray:
        k_ceil = np.exp(theta[0])
        b = np.exp(theta[1])
        t_inf = theta[2]
        pred = k_ceil * np.exp(-np.exp(-np.clip(b * (yr - t_inf), -25.0, 25.0)))
        return pred - y

    res = least_squares(resid, init, bounds=(lo, hi), max_nfev=350)
    k_hat = float(np.exp(res.x[0]))
    b_hat = float(np.exp(res.x[1]))
    t_hat = float(res.x[2])
    sse = max(float(np.sum(res.fun**2)), 1e-12)
    rmse = float(np.sqrt(sse / n))
    aic = n * float(np.log(sse / n)) + 2.0 * 3.0
    return GompertzFit(
        ceiling_ppm=k_hat,
        growth_rate_b=b_hat,
        inflection_year=t_hat,
        rmse_ppm=rmse,
        aic=aic,
        converged=bool(res.success),
    )
