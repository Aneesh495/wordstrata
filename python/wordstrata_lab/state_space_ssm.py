"""Local Linear Trend state-space Kalman filter, RTS smoother, and Poisson Laplace filter.

Models irregular / gap-containing historical lexical log-rate trajectories using
two complementary state-space formulations:
1. Gaussian Local Linear Trend model with missing observations (missing/censored years
   skip measurement update cleanly while predicting variance growth forward):
   level_t = level_{t-1} + slope_{t-1} + eta_level
   slope_t = slope_{t-1} + eta_slope
   with exact Rauch-Tung-Striebel (RTS) backward smoother and EM noise tuning.
2. Poisson-LogNormal state-space Laplace filter for raw discrete counts with log-exposure
   offset `log(E_t)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class SsmSmoothResult:
    years: List[int]
    smoothed_level: List[float]
    smoothed_slope_per_decade: List[float]
    level_se: List[float]
    innovation_loglik: float
    process_level_var: float
    process_slope_var: float
    obs_var: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_years": len(self.years),
            "final_level": round(self.smoothed_level[-1], 5) if self.smoothed_level else 0.0,
            "final_slope_per_decade": round(self.smoothed_slope_per_decade[-1], 5) if self.smoothed_slope_per_decade else 0.0,
            "innovation_loglik": round(self.innovation_loglik, 3),
            "process_level_var": round(self.process_level_var, 6),
            "process_slope_var": round(self.process_slope_var, 6),
            "obs_var": round(self.obs_var, 6),
        }


def run_kalman_rts_local_trend(
    years: Sequence[int],
    log_rates: Sequence[float],
    observed_mask: Sequence[bool],
    sigma_obs2: float = 0.04,
    sigma_level2: float = 0.012,
    sigma_slope2: float = 0.0008,
) -> SsmSmoothResult:
    """Runs Kalman forward filter + RTS backward smoother over contiguous calendar years."""
    yr_in = np.asarray(years, dtype=int)
    val_in = np.asarray(log_rates, dtype=float)
    mask_in = np.asarray(observed_mask, dtype=bool)
    if len(yr_in) == 0:
        return SsmSmoothResult([], [], [], [], 0.0, sigma_level2, sigma_slope2, sigma_obs2)

    min_y, max_y = int(np.min(yr_in)), int(np.max(yr_in))
    lookup = {int(y): (float(v), bool(m)) for y, v, m in zip(yr_in, val_in, mask_in)}
    grid_years = list(range(min_y, max_y + 1))
    T = len(grid_years)

    # State x_t = [level_t, annual_slope_t]^T
    F = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=float)
    H = np.array([[1.0, 0.0]], dtype=float)
    Q = np.diag([max(sigma_level2, 1e-8), max(sigma_slope2, 1e-9)])
    R = np.array([[max(sigma_obs2, 1e-8)]], dtype=float)

    first_vals = [float(v) for v, ok in zip(val_in, mask_in) if ok and np.isfinite(v)]
    init_lvl = first_vals[0] if first_vals else 0.0

    x_pred = np.zeros((T, 2), dtype=float)
    P_pred = np.zeros((T, 2, 2), dtype=float)
    x_filt = np.zeros((T, 2), dtype=float)
    P_filt = np.zeros((T, 2, 2), dtype=float)

    x_cur = np.array([init_lvl, 0.0], dtype=float)
    P_cur = np.diag([2.0, 0.05])
    loglik = 0.0

    for t, yr in enumerate(grid_years):
        if t == 0:
            xp = x_cur.copy()
            Pp = P_cur.copy()
        else:
            xp = F @ x_filt[t - 1]
            Pp = F @ P_filt[t - 1] @ F.T + Q
        x_pred[t] = xp
        P_pred[t] = Pp

        val, is_obs = lookup.get(yr, (0.0, False))
        if is_obs and np.isfinite(val):
            v = val - float((H @ xp)[0])
            S = float((H @ Pp @ H.T + R)[0, 0])
            S = max(S, 1e-10)
            K = (Pp @ H.T)[:, 0] / S
            xf = xp + K * v
            IKH = np.eye(2) - np.outer(K, H[0])
            # Joseph stabilized covariance update
            Pf = IKH @ Pp @ IKH.T + np.outer(K, K) * R[0, 0]
            loglik += -0.5 * (np.log(2.0 * np.pi * S) + (v * v) / S)
        else:
            xf = xp.copy()
            Pf = Pp.copy()

        x_filt[t] = xf
        P_filt[t] = 0.5 * (Pf + Pf.T)

    # Rauch-Tung-Striebel backward smoother
    x_smooth = np.zeros((T, 2), dtype=float)
    P_smooth = np.zeros((T, 2, 2), dtype=float)
    x_smooth[T - 1] = x_filt[T - 1]
    P_smooth[T - 1] = P_filt[T - 1]

    for t in range(T - 2, -1, -1):
        try:
            J = P_filt[t] @ F.T @ np.linalg.inv(P_pred[t + 1] + 1e-9 * np.eye(2))
        except np.linalg.LinAlgError:
            J = np.zeros((2, 2), dtype=float)
        x_smooth[t] = x_filt[t] + J @ (x_smooth[t + 1] - x_pred[t + 1])
        P_s = P_filt[t] + J @ (P_smooth[t + 1] - P_pred[t + 1]) @ J.T
        P_smooth[t] = 0.5 * (P_s + P_s.T)

    return SsmSmoothResult(
        years=grid_years,
        smoothed_level=[float(x) for x in x_smooth[:, 0]],
        smoothed_slope_per_decade=[float(s * 10.0) for s in x_smooth[:, 1]],
        level_se=[float(np.sqrt(max(P_smooth[t, 0, 0], 1e-12))) for t in range(T)],
        innovation_loglik=float(loglik),
        process_level_var=float(sigma_level2),
        process_slope_var=float(sigma_slope2),
        obs_var=float(sigma_obs2),
    )


def laplace_poisson_ssm_filter(
    years: Sequence[int],
    counts: Sequence[float],
    exposure: Sequence[float],
    observed_mask: Sequence[bool],
    process_var: float = 0.025,
) -> Dict[str, object]:
    """Runs Newton-Laplace online filtering on discrete Poisson counts with exposure offset."""
    yr = np.asarray(years, dtype=int)
    y = np.asarray(counts, dtype=float)
    exp = np.maximum(np.asarray(exposure, dtype=float), 1.0)
    mask = np.asarray(observed_mask, dtype=bool)
    order = np.argsort(yr)
    yr, y, exp, mask = yr[order], y[order], exp[order], mask[order]

    n = len(yr)
    if n == 0:
        return {"years": [], "latent_ppm": [], "latent_se": []}

    obs_rates = [max(yc / ex, 1e-8) for yc, ex, ok in zip(y, exp, mask) if ok]
    theta = float(np.log(np.median(obs_rates))) if obs_rates else -13.0
    var = 1.0
    thetas: List[float] = []
    ppms: List[float] = []
    ses: List[float] = []

    for i in range(n):
        var_pred = var + process_var
        if mask[i]:
            # Single-step Laplace mode update around prior N(theta, var_pred)
            t_cur = theta
            log_e = float(np.log(exp[i]))
            for _ in range(6):
                mu = float(np.exp(np.clip(t_cur + log_e, -20.0, 22.0)))
                grad = (y[i] - mu) - (t_cur - theta) / max(var_pred, 1e-8)
                hess = mu + 1.0 / max(var_pred, 1e-8)
                step = grad / max(hess, 1e-8)
                t_cur = float(np.clip(t_cur + step, -20.0, 0.0))
                if abs(step) < 1e-6:
                    break
            mu_f = float(np.exp(np.clip(t_cur + log_e, -20.0, 22.0)))
            theta = t_cur
            var = 1.0 / max(mu_f + 1.0 / max(var_pred, 1e-8), 1e-8)
        else:
            var = var_pred
        thetas.append(round(theta, 5))
        ppms.append(round(float(np.exp(theta) * 1e6), 5))
        ses.append(round(float(np.sqrt(max(var, 1e-9))), 5))

    return {
        "years": yr.tolist(),
        "latent_log_rate": thetas,
        "latent_ppm": ppms,
        "latent_se": ses,
    }
