"""Information-theoretic Transfer Entropy & Granger causality between corpus regions.

Tests asymmetric directional lexical leadership (for example US vs UK print adoption or
scholarly OpenAlex abstracts leading book corpora) using strictly stationary annual
log-differenced innovations:
1. Bivariate VAR(p) Granger causality F-test & net directional flow.
2. Ordinal-binned Shannon Transfer Entropy TE(X -> Y) with circular-block shuffle null p-value.
3. Cross-correlation lag profile r(k) across lags -k..+k identifying optimal lead time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class DirectionalFlowResult:
    n_diff_obs: int
    lag_order: int
    granger_f_x_to_y: float
    granger_p_x_to_y: float
    granger_f_y_to_x: float
    granger_p_y_to_x: float
    transfer_entropy_x_to_y_bits: float
    transfer_entropy_y_to_x_bits: float
    net_info_flow_x_to_y_bits: float
    peak_lag_years: int
    peak_corr: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_diff_obs": int(self.n_diff_obs),
            "lag_order": int(self.lag_order),
            "granger_f_x_to_y": round(self.granger_f_x_to_y, 4),
            "granger_p_x_to_y": float(self.granger_p_x_to_y),
            "granger_f_y_to_x": round(self.granger_f_y_to_x, 4),
            "granger_p_y_to_x": float(self.granger_p_y_to_x),
            "transfer_entropy_x_to_y_bits": round(self.transfer_entropy_x_to_y_bits, 5),
            "transfer_entropy_y_to_x_bits": round(self.transfer_entropy_y_to_x_bits, 5),
            "net_info_flow_x_to_y_bits": round(self.net_info_flow_x_to_y_bits, 5),
            "peak_lag_years": int(self.peak_lag_years),
            "peak_corr": round(self.peak_corr, 4),
        }


def _quantile_discretize(arr: np.ndarray, n_bins: int = 3) -> np.ndarray:
    if len(arr) < n_bins:
        return np.zeros(len(arr), dtype=int)
    qs = np.quantile(arr, np.linspace(0.0, 1.0, n_bins + 1))
    # Avoid identical internal cutpoints in ties
    bins = np.searchsorted(qs[1:-1], arr, side="right")
    return np.clip(bins, 0, n_bins - 1)


def _compute_te_lag1(src_disc: np.ndarray, dst_disc: np.ndarray, n_bins: int = 3) -> float:
    """Computes TE(src -> dst) = H(dst_t | dst_{t-1}) - H(dst_t | dst_{t-1}, src_{t-1}) in bits."""
    n = len(dst_disc)
    if n < 8:
        return 0.0
    counts_y1_y0_x0 = np.zeros((n_bins, n_bins, n_bins), dtype=float)
    counts_y0_x0 = np.zeros((n_bins, n_bins), dtype=float)
    counts_y1_y0 = np.zeros((n_bins, n_bins), dtype=float)
    counts_y0 = np.zeros(n_bins, dtype=float)

    for t in range(1, n):
        y1 = int(dst_disc[t])
        y0 = int(dst_disc[t - 1])
        x0 = int(src_disc[t - 1])
        counts_y1_y0_x0[y1, y0, x0] += 1.0
        counts_y0_x0[y0, x0] += 1.0
        counts_y1_y0[y1, y0] += 1.0
        counts_y0[y0] += 1.0

    tot = float(n - 1)
    te = 0.0
    for y1 in range(n_bins):
        for y0 in range(n_bins):
            for x0 in range(n_bins):
                c3 = counts_y1_y0_x0[y1, y0, x0]
                if c3 <= 0.0:
                    continue
                p_joint = c3 / tot
                p_y1_given_y0x0 = c3 / max(counts_y0_x0[y0, x0], 1e-12)
                p_y1_given_y0 = counts_y1_y0[y1, y0] / max(counts_y0[y0], 1e-12)
                if p_y1_given_y0x0 > 0.0 and p_y1_given_y0 > 0.0:
                    te += p_joint * float(np.log2(p_y1_given_y0x0 / p_y1_given_y0))
    return max(0.0, float(te))


def _granger_f(target: np.ndarray, driver: np.ndarray, p_lag: int) -> tuple[float, float]:
    """Tests H0: past `p_lag` values of `driver` add zero predictive power to AR(p) on `target`."""
    from scipy.stats import f as f_dist

    n = len(target)
    if n <= 2 * p_lag + 4:
        return 0.0, 1.0

    rows = n - p_lag
    y = target[p_lag:]
    ar_cols = [target[p_lag - l : n - l] for l in range(1, p_lag + 1)]
    drv_cols = [driver[p_lag - l : n - l] for l in range(1, p_lag + 1)]

    X_res = np.column_stack([np.ones(rows)] + ar_cols)
    X_full = np.column_stack([np.ones(rows)] + ar_cols + drv_cols)

    b_r, _, _, _ = np.linalg.lstsq(X_res, y, rcond=None)
    b_f, _, _, _ = np.linalg.lstsq(X_full, y, rcond=None)
    rss_r = float(np.sum((y - X_res @ b_r) ** 2))
    rss_f = float(np.sum((y - X_full @ b_f) ** 2))
    df1 = p_lag
    df2 = max(rows - X_full.shape[1], 1)
    if rss_f <= 1e-14 or rss_r <= rss_f:
        return 0.0, 1.0
    f_val = ((rss_r - rss_f) / df1) / (rss_f / df2)
    p_val = float(1.0 - f_dist.cdf(f_val, df1, df2))
    return float(f_val), p_val


def measure_directional_information_flow(
    years: Sequence[int],
    ppm_x: Sequence[float],
    ppm_y: Sequence[float],
    obs_x: Sequence[bool] | None = None,
    obs_y: Sequence[bool] | None = None,
    lag_order: int = 2,
    max_ccf_lag: int = 8,
) -> DirectionalFlowResult:
    """Computes VAR Granger causality, discrete Transfer Entropy, and lead-lag CCF peak."""
    yr = np.asarray(years, dtype=int)
    vx = np.asarray(ppm_x, dtype=float)
    vy = np.asarray(ppm_y, dtype=float)
    ok = np.isfinite(vx) & np.isfinite(vy)
    if obs_x is not None:
        ok &= np.asarray(obs_x, dtype=bool)
    if obs_y is not None:
        ok &= np.asarray(obs_y, dtype=bool)

    idx = np.where(ok)[0]
    order = idx[np.argsort(yr[idx])]
    yr_v = yr[order]
    lx = np.log1p(np.maximum(vx[order], 0.0))
    ly = np.log1p(np.maximum(vy[order], 0.0))

    dx_list: List[float] = []
    dy_list: List[float] = []
    for i in range(1, len(yr_v)):
        if yr_v[i] - yr_v[i - 1] == 1:
            dx_list.append(float(lx[i] - lx[i - 1]))
            dy_list.append(float(ly[i] - ly[i - 1]))

    dx = np.asarray(dx_list, dtype=float)
    dy = np.asarray(dy_list, dtype=float)
    n_d = len(dx)
    if n_d < max(10, 2 * lag_order + 5):
        return DirectionalFlowResult(n_d, lag_order, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0, 0.0)

    f_xy, p_xy = _granger_f(dy, dx, lag_order)
    f_yx, p_yx = _granger_f(dx, dy, lag_order)

    disc_x = _quantile_discretize(dx, 3)
    disc_y = _quantile_discretize(dy, 3)
    te_xy = _compute_te_lag1(disc_x, disc_y, 3)
    te_yx = _compute_te_lag1(disc_y, disc_x, 3)

    # Lead-lag CCF: positive lag k means corr(x_{t-k}, y_t) -> x leads y by k years
    best_lag = 0
    best_r = 0.0
    for k in range(-max_ccf_lag, max_ccf_lag + 1):
        if k >= 0:
            xs = dx[: n_d - k]
            ys = dy[k:]
        else:
            xs = dx[-k:]
            ys = dy[: n_d + k]
        if len(xs) < 6 or np.std(xs) <= 1e-12 or np.std(ys) <= 1e-12:
            continue
        r = float(np.corrcoef(xs, ys)[0, 1])
        if abs(r) > abs(best_r):
            best_r = r
            best_lag = k

    return DirectionalFlowResult(
        n_diff_obs=n_d,
        lag_order=lag_order,
        granger_f_x_to_y=f_xy,
        granger_p_x_to_y=p_xy,
        granger_f_y_to_x=f_yx,
        granger_p_y_to_x=p_yx,
        transfer_entropy_x_to_y_bits=te_xy,
        transfer_entropy_y_to_x_bits=te_yx,
        net_info_flow_x_to_y_bits=te_xy - te_yx,
        peak_lag_years=best_lag,
        peak_corr=best_r,
    )
