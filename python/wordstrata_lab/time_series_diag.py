"""Non-parametric trend tests (Mann-Kendall, Sen's slope), serial autocorrelation
(ACF/PACF, Ljung-Box), and Pettitt / CUSUM structural stability diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, norm


@dataclass(frozen=True)
class MannKendallResult:
    n: int
    s_stat: float
    z_score: float
    p_value: float
    sen_slope_per_decade: float
    sen_ci_low: float
    sen_ci_high: float


@dataclass(frozen=True)
class SerialDiagnostics:
    acf_lags: list[float]
    pacf_lags: list[float]
    ljung_box_q: float
    ljung_box_p: float
    pettitt_cp_year: int | None
    pettitt_p_value: float
    cusum_max_abs: float


def mann_kendall_sen(years: np.ndarray, values: np.ndarray, mask: np.ndarray) -> MannKendallResult:
    """Computes tie-corrected Mann-Kendall trend Z/p-value and Sen's median pairwise slope."""
    valid = mask & np.isfinite(values) & np.isfinite(years)
    y = years[valid].astype(np.float64)
    v = values[valid].astype(np.float64)
    # The statistic compares earlier/later observations, not input row order.
    order = np.argsort(y, kind="stable")
    y, v = y[order], v[order]
    if np.any(np.diff(y) == 0):
        raise ValueError("Mann-Kendall requires unique years; found duplicate observations")
    n = len(v)
    if n < 5:
        return MannKendallResult(n, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)

    slopes: list[float] = []
    s_stat = 0.0
    for i in range(n - 1):
        dt = y[i + 1 :] - y[i]
        dv = v[i + 1 :] - v[i]
        s_stat += float(np.sum(np.sign(dv)))
        nz = dt > 0
        if np.any(nz):
            slopes.extend(((dv[nz] / dt[nz]) * 10.0).tolist())

    # Tie-corrected variance of S
    _, tie_counts = np.unique(v, return_counts=True)
    tie_term = np.sum(tie_counts * (tie_counts - 1) * (2 * tie_counts + 5))
    var_s = (n * (n - 1) * (2 * n + 5) - float(tie_term)) / 18.0
    if var_s <= 0:
        z = 0.0
    elif s_stat > 0:
        z = (s_stat - 1.0) / np.sqrt(var_s)
    elif s_stat < 0:
        z = (s_stat + 1.0) / np.sqrt(var_s)
    else:
        z = 0.0

    p_val = float(2.0 * norm.sf(abs(z)))
    slopes_arr = np.sort(np.asarray(slopes, dtype=np.float64))
    sen_med = float(np.median(slopes_arr)) if slopes_arr.size else 0.0
    if slopes_arr.size >= 5:
        c_alpha = 1.96 * np.sqrt(max(1.0, var_s))
        m_pairs = len(slopes_arr)
        lo_idx = max(0, int(np.floor((m_pairs - c_alpha) / 2.0)))
        hi_idx = min(m_pairs - 1, int(np.ceil((m_pairs + c_alpha) / 2.0)))
        ci_lo, ci_hi = float(slopes_arr[lo_idx]), float(slopes_arr[hi_idx])
    else:
        ci_lo = ci_hi = sen_med

    return MannKendallResult(n, float(s_stat), float(z), p_val, sen_med, ci_lo, ci_hi)


def compute_acf_pacf(residuals: np.ndarray, max_lag: int = 8) -> tuple[list[float], list[float]]:
    """Computes sample ACF and Yule-Walker / Durbin-Levinson PACF for finite residuals."""
    r = residuals[np.isfinite(residuals)]
    n = len(r)
    k_max = min(max_lag, max(1, n // 3))
    if n < 4:
        return [], []
    r_c = r - np.mean(r)
    denom = float(np.dot(r_c, r_c))
    if denom <= 1e-12:
        return [0.0] * k_max, [0.0] * k_max

    acf = []
    for k in range(1, k_max + 1):
        acf.append(float(np.dot(r_c[:-k], r_c[k:]) / denom))

    # Durbin-Levinson recursion for PACF
    pacf: list[float] = []
    phi = np.zeros((k_max + 1, k_max + 1), dtype=np.float64)
    for k in range(1, k_max + 1):
        if k == 1:
            phi[1, 1] = acf[0]
        else:
            num = acf[k - 1] - sum(phi[k - 1, j] * acf[k - 1 - j] for j in range(1, k))
            den = 1.0 - sum(phi[k - 1, j] * acf[j - 1] for j in range(1, k))
            phi[k, k] = num / den if abs(den) > 1e-9 else 0.0
            for j in range(1, k):
                phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        pacf.append(float(np.clip(phi[k, k], -1.0, 1.0)))
    return acf, pacf


def run_serial_diagnostics(
    years: np.ndarray, residuals: np.ndarray, max_lag: int = 6
) -> SerialDiagnostics:
    """Computes Ljung-Box Q-test, Pettitt non-parametric change-point test, and CUSUM."""
    valid = np.isfinite(residuals)
    y = years[valid]
    r = residuals[valid]
    n = len(r)
    if n < 8:
        return SerialDiagnostics([], [], 0.0, 1.0, None, 1.0, 0.0)

    acf, pacf = compute_acf_pacf(r, max_lag=max_lag)
    lags = len(acf)
    q_stat = 0.0
    for k, rk in enumerate(acf, start=1):
        if n - k > 0:
            q_stat += (rk * rk) / (n - k)
    q_stat *= n * (n + 2)
    q_p = float(chi2.sf(q_stat, df=max(1, lags)))

    # Pettitt test U_{t, T} = 2 * sum_{i=1..t} rank(x_i) - t * (T + 1)
    ranks = np.argsort(np.argsort(r)) + 1.0
    cum_ranks = np.cumsum(ranks)
    t_idx = np.arange(1, n + 1, dtype=np.float64)
    u_stats = np.abs(2.0 * cum_ranks[:-1] - t_idx[:-1] * (n + 1.0))
    k_star = int(np.argmax(u_stats))
    u_max = float(u_stats[k_star])
    p_pettitt = float(min(1.0, 2.0 * np.exp((-6.0 * u_max * u_max) / (n**3 + n**2))))
    cp_year = int(y[k_star]) if p_pettitt < 0.05 else None

    # Normalized OLS-CUSUM
    r_std = max(1e-9, float(np.std(r)))
    cusum = np.cumsum(r - np.mean(r)) / (r_std * np.sqrt(n))
    cusum_max = float(np.max(np.abs(cusum)))

    return SerialDiagnostics(
        acf_lags=acf,
        pacf_lags=pacf,
        ljung_box_q=float(q_stat),
        ljung_box_p=q_p,
        pettitt_cp_year=cp_year,
        pettitt_p_value=p_pettitt,
        cusum_max_abs=cusum_max,
    )
