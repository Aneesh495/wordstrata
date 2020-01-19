"""Peaks-Over-Threshold Generalized Pareto tail model for extreme lexical surges.

Characterizes rare tail shocks (wartime terminology spikes, technological hype waves,
pandemic spikes) using Extreme Value Theory:
1. Automated threshold selection at high empirical quantile (default q80).
2. MLE fit of the 2-parameter Generalized Pareto Distribution (xi shape, sigma scale).
3. T-year extreme return level quantiles (25-year and 100-year annual shock bounds).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
from scipy.optimize import minimize


@dataclass
class GpdTailFit:
    n_total: int
    n_exceedances: int
    threshold_u: float
    shape_xi: float
    scale_sigma: float
    return_level_25yr: float
    return_level_100yr: float
    heavy_tail_flag: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_total": int(self.n_total),
            "n_exceedances": int(self.n_exceedances),
            "threshold_u": round(self.threshold_u, 5),
            "shape_xi": round(self.shape_xi, 4),
            "scale_sigma": round(self.scale_sigma, 5),
            "return_level_25yr": round(self.return_level_25yr, 5),
            "return_level_100yr": round(self.return_level_100yr, 5),
            "heavy_tail_flag": bool(self.heavy_tail_flag),
        }


def fit_peaks_over_threshold_gpd(values: Sequence[float], threshold_quantile: float = 0.80) -> GpdTailFit:
    """Fits GPD(xi, sigma) by maximum likelihood to exceedances (x - u | x > u)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 20:
        u0 = float(np.median(arr)) if n > 0 else 0.0
        return GpdTailFit(n, 0, u0, 0.0, 0.0, u0, u0, False)

    u = float(np.quantile(arr, threshold_quantile))
    exc = arr[arr > u] - u
    nu = len(exc)
    if nu < 5:
        return GpdTailFit(n, nu, u, 0.0, 0.0, u, u, False)

    exc_max = float(np.max(exc))
    sig0 = max(float(np.mean(exc)) * 0.8, 1e-4)

    def neg_ll(params: np.ndarray) -> float:
        xi = float(params[0])
        sigma = float(np.exp(params[1]))
        if xi < 0.0 and sigma <= -xi * exc_max:
            return 1e12
        arg = 1.0 + xi * exc / sigma
        if np.any(arg <= 1e-9):
            return 1e12
        if abs(xi) < 1e-6:
            return float(nu * np.log(sigma) + np.sum(exc) / sigma)
        return float(nu * np.log(sigma) + (1.0 + 1.0 / xi) * np.sum(np.log(arg)))

    res = minimize(
        neg_ll,
        x0=np.array([0.1, np.log(sig0)], dtype=float),
        method="Nelder-Mead",
        options={"maxiter": 400},
    )
    xi_hat = float(np.clip(res.x[0], -0.45, 0.95))
    sig_hat = max(float(np.exp(res.x[1])), 1e-5)

    p_u = nu / float(n)

    def return_level(m_years: float) -> float:
        prob_factor = max(m_years * p_u, 1.01)
        if abs(xi_hat) < 1e-5:
            return u + sig_hat * float(np.log(prob_factor))
        return u + (sig_hat / xi_hat) * ((prob_factor ** xi_hat) - 1.0)

    return GpdTailFit(
        n_total=n,
        n_exceedances=nu,
        threshold_u=u,
        shape_xi=xi_hat,
        scale_sigma=sig_hat,
        return_level_25yr=return_level(25.0),
        return_level_100yr=return_level(100.0),
        heavy_tail_flag=xi_hat > 0.15,
    )
