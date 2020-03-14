"""Interrupted Time Series (ITS) quasi-experimental event-study regression.

Estimates immediate level jump (beta_2) and sustained post-intervention slope change
(beta_3) relative to extrapolated pre-intervention trend:
  y_t = beta_0 + beta_1 * t + beta_2 * I(t >= t0) + beta_3 * max(t - t0, 0) + eps_t
with Newey-West HAC standard errors and systematic pre-period placebo date falsification.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erfc, sqrt
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class InterruptedTimeSeriesResult:
    intervention_year: int
    n_obs: int
    pre_trend_slope_per_dec: float
    level_shift_beta2: float
    se_level_hac: float
    p_value_level: float
    slope_change_beta3_per_dec: float
    se_slope_change_hac: float
    p_value_slope_change: float
    counterfactual_at_end: float
    observed_at_end: float
    cumulative_excess: float
    placebo_false_positive_rate: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "intervention_year": int(self.intervention_year),
            "n_obs": int(self.n_obs),
            "pre_trend_slope_per_dec": round(self.pre_trend_slope_per_dec, 5),
            "level_shift_beta2": round(self.level_shift_beta2, 5),
            "se_level_hac": round(self.se_level_hac, 5),
            "p_value_level": float(self.p_value_level),
            "slope_change_beta3_per_dec": round(self.slope_change_beta3_per_dec, 5),
            "se_slope_change_hac": round(self.se_slope_change_hac, 5),
            "p_value_slope_change": float(self.p_value_slope_change),
            "counterfactual_at_end": round(self.counterfactual_at_end, 5),
            "observed_at_end": round(self.observed_at_end, 5),
            "cumulative_excess": round(self.cumulative_excess, 5),
            "placebo_false_positive_rate": round(self.placebo_false_positive_rate, 3),
        }


def _fit_its_hac(yr: np.ndarray, y: np.ndarray, t0: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_dec = (yr.astype(float) - float(t0)) / 10.0
    post = (yr >= t0).astype(float)
    post_time = np.maximum(t_dec, 0.0)
    X = np.column_stack([np.ones(len(yr)), t_dec, post, post_time])

    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n = len(yr)
    L = max(1, int(np.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))))
    scores = X * resid[:, None]
    S = scores.T @ scores
    for lag in range(1, min(L, n - 1) + 1):
        w = 1.0 - lag / float(L + 1)
        g = scores[lag:].T @ scores[:-lag]
        S = S + w * (g + g.T)

    bread_inv = np.linalg.pinv(X.T @ X)
    cov_hac = bread_inv @ S @ bread_inv
    se = np.sqrt(np.maximum(np.diag(cov_hac), 1e-12))
    return beta, se, X


def fit_interrupted_time_series(
    years: Sequence[int],
    values: Sequence[float],
    obs_mask: Sequence[bool] | None = None,
    intervention_year: int = 1950,
    run_placebo_dates: bool = True,
) -> InterruptedTimeSeriesResult:
    """Fits HAC-robust ITS regression plus pre-intervention placebo falsification sweeps."""
    yr = np.asarray(years, dtype=int)
    y = np.asarray(values, dtype=float)
    ok = np.isfinite(y)
    if obs_mask is not None:
        ok &= np.asarray(obs_mask, dtype=bool)
    yr, y = yr[ok], y[ok]
    order = np.argsort(yr)
    yr, y = yr[order], y[order]

    n = len(yr)
    pre_n = int(np.sum(yr < intervention_year))
    post_n = int(np.sum(yr >= intervention_year))
    if n < 12 or pre_n < 5 or post_n < 4:
        return InterruptedTimeSeriesResult(intervention_year, n, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0)

    beta, se, X = _fit_its_hac(yr, y, intervention_year)
    cf = beta[0] + beta[1] * X[:, 1]
    post_mask = yr >= intervention_year
    cum_excess = float(np.sum((y - cf)[post_mask]))

    p_lvl = float(erfc(abs(float(beta[2] / se[2])) / sqrt(2.0)))
    p_sl = float(erfc(abs(float(beta[3] / se[3])) / sqrt(2.0)))

    # Placebo date falsification inside strictly pre-intervention window
    fp_rate = 0.0
    if run_placebo_dates and pre_n >= 16:
        pre_yr = yr[yr < intervention_year]
        pre_y = y[yr < intervention_year]
        cands = [int(pre_yr[i]) for i in range(6, len(pre_yr) - 6, max(1, (len(pre_yr) - 12) // 5))]
        false_pos = 0
        for p_yr in cands:
            pb, pse, _ = _fit_its_hac(pre_yr, pre_y, p_yr)
            pp = float(erfc(abs(float(pb[2] / pse[2])) / sqrt(2.0)))
            if pp < 0.05:
                false_pos += 1
        fp_rate = false_pos / float(max(len(cands), 1))

    return InterruptedTimeSeriesResult(
        intervention_year=intervention_year,
        n_obs=n,
        pre_trend_slope_per_dec=float(beta[1]),
        level_shift_beta2=float(beta[2]),
        se_level_hac=float(se[2]),
        p_value_level=p_lvl,
        slope_change_beta3_per_dec=float(beta[3]),
        se_slope_change_hac=float(se[3]),
        p_value_slope_change=p_sl,
        counterfactual_at_end=float(cf[-1]),
        observed_at_end=float(y[-1]),
        cumulative_excess=cum_excess,
        placebo_false_positive_rate=fp_rate,
    )
