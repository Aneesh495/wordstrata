"""Multiple structural break detection via Bai-Perron DP and Quandt-Andrews Sup-F.

Provides frequentist structural stability inference complementary to BIC segmentation
and exact DP Bayesian change-points:
1. Quandt-Andrews Sup-F test for an unknown single structural break over `[0.15, 0.85]` trim.
2. Bai-Perron O(T^2 * M) global minimizer of total sum of squared residuals for up to
   `max_breaks` structural shifts in trend-level or rate-level series.
3. Brown-Durbin-Evans recursive CUSUM and CUSUM-of-squares stability paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class BaiPerronResult:
    n_obs: int
    sup_f_stat: float
    sup_f_year: int | None
    optimal_breaks: List[int]
    segment_means: List[float]
    segment_slopes_per_decade: List[float]
    bic_by_k: Dict[int, float]
    max_cusum_abs: float
    max_cusum_year: int | None

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_obs": int(self.n_obs),
            "sup_f_stat": round(self.sup_f_stat, 4),
            "sup_f_year": self.sup_f_year,
            "optimal_breaks": self.optimal_breaks,
            "segment_means": [round(m, 5) for m in self.segment_means],
            "segment_slopes_per_decade": [round(s, 5) for s in self.segment_slopes_per_decade],
            "bic_by_k": {int(k): round(v, 3) for k, v in self.bic_by_k.items()},
            "max_cusum_abs": round(self.max_cusum_abs, 4),
            "max_cusum_year": self.max_cusum_year,
        }


def _segment_ssr_trend(t: np.ndarray, y: np.ndarray, a: int, b: int) -> tuple[float, float, float]:
    """Fits OLS intercept + slope on slice `[a, b)` returning `(ssr, mean, slope_per_decade)`."""
    ts = t[a:b]
    ys = y[a:b]
    m = len(ts)
    if m < 3:
        mu = float(np.mean(ys)) if m > 0 else 0.0
        ssr = float(np.sum((ys - mu) ** 2))
        return ssr, mu, 0.0
    tc = (ts - float(np.mean(ts))) / 10.0
    X = np.column_stack([np.ones(m), tc])
    beta, _, _, _ = np.linalg.lstsq(X, ys, rcond=None)
    resid = ys - X @ beta
    return float(np.dot(resid, resid)), float(beta[0]), float(beta[1])


def compute_recursive_cusum(years: Sequence[int], values: Sequence[float]) -> tuple[np.ndarray, float, int | None]:
    """Computes Brown-Durbin-Evans normalized recursive residual CUSUM path."""
    yr = np.asarray(years, dtype=int)
    y = np.asarray(values, dtype=float)
    n = len(y)
    if n < 8:
        return np.zeros(n, dtype=float), 0.0, None

    order = np.argsort(yr)
    yr = yr[order]
    y = y[order]
    t = (yr.astype(float) - float(yr[0])) / 10.0

    rec_resids = []
    rec_years = []
    # Start recursive estimation after k+2 = 4 points
    for r in range(4, n):
        X_prev = np.column_stack([np.ones(r), t[:r]])
        y_prev = y[:r]
        beta, _, _, _ = np.linalg.lstsq(X_prev, y_prev, rcond=None)
        x_next = np.array([1.0, t[r]])
        pred = float(x_next @ beta)
        # Recursive prediction variance factor 1 + x' (X'X)^(-1) x
        xtx_inv = np.linalg.pinv(X_prev.T @ X_prev)
        f_r = max(1.0 + float(x_next @ xtx_inv @ x_next), 1e-9)
        w_r = (y[r] - pred) / np.sqrt(f_r)
        rec_resids.append(w_r)
        rec_years.append(int(yr[r]))

    w_arr = np.asarray(rec_resids, dtype=float)
    sigma = max(float(np.std(w_arr, ddof=1)), 1e-8)
    # Scaled CUSUM path W_t = cumsum(w_r) / (sigma * sqrt(n - 4))
    cusum = np.cumsum(w_arr) / (sigma * np.sqrt(max(len(w_arr), 1)))
    idx_max = int(np.argmax(np.abs(cusum)))
    return cusum, float(np.abs(cusum[idx_max])), rec_years[idx_max]


def detect_bai_perron_breaks(
    years: Sequence[int],
    values: Sequence[float],
    max_breaks: int = 4,
    min_segment_len: int = 6,
    trim_frac: float = 0.12,
) -> BaiPerronResult:
    """Finds global optimal multi-break partition via dynamic programming & selects k via LWZ/BIC."""
    yr = np.asarray(years, dtype=int)
    y = np.asarray(values, dtype=float)
    valid = np.isfinite(y)
    yr = yr[valid]
    y = y[valid]
    order = np.argsort(yr)
    yr = yr[order]
    y = y[order]

    n = len(yr)
    if n < 2 * min_segment_len:
        _, mu, sl = _segment_ssr_trend(yr.astype(float), y, 0, n)
        return BaiPerronResult(n, 0.0, None, [], [mu], [sl], {0: 0.0}, 0.0, None)

    t = yr.astype(float)
    # Precompute triangular SSR table ssr[i][j] for valid segments of length >= min_segment_len
    ssr = np.full((n + 1, n + 1), np.inf, dtype=float)
    for i in range(n):
        for j in range(i + min_segment_len, n + 1):
            s_val, _, _ = _segment_ssr_trend(t, y, i, j)
            ssr[i, j] = s_val

    ssr_null = ssr[0, n]

    # Quandt-Andrews Sup-F over central trim window
    lo_cut = max(min_segment_len, int(np.floor(n * trim_frac)))
    hi_cut = min(n - min_segment_len, int(np.ceil(n * (1.0 - trim_frac))))
    best_f = 0.0
    sup_f_year: int | None = None
    for split in range(lo_cut, hi_cut + 1):
        ssr_split = ssr[0, split] + ssr[split, n]
        if not np.isfinite(ssr_split) or ssr_split <= 1e-12:
            continue
        f_stat = ((ssr_null - ssr_split) / 2.0) / (ssr_split / max(n - 4, 1))
        if f_stat > best_f:
            best_f = float(f_stat)
            sup_f_year = int(yr[split])

    # DP table dp[m][j] = min SSR partitioning prefix 0..j into m+1 segments (m breaks)
    cap_m = min(max_breaks, max(0, (n // min_segment_len) - 1))
    dp = np.full((cap_m + 1, n + 1), np.inf, dtype=float)
    back = np.full((cap_m + 1, n + 1), -1, dtype=int)
    for j in range(min_segment_len, n + 1):
        dp[0, j] = ssr[0, j]

    for m in range(1, cap_m + 1):
        for j in range((m + 1) * min_segment_len, n + 1):
            best_s = np.inf
            best_i = -1
            for i in range(m * min_segment_len, j - min_segment_len + 1):
                cand = dp[m - 1, i] + ssr[i, j]
                if cand < best_s:
                    best_s = cand
                    best_i = i
            dp[m, j] = best_s
            back[m, j] = best_i

    # Modified Schwarz (LWZ / BIC) penalty across m = 0..cap_m
    bic_by_k: Dict[int, float] = {}
    best_k = 0
    best_bic = np.inf
    for m in range(0, cap_m + 1):
        tot_ssr = dp[m, n]
        if not np.isfinite(tot_ssr):
            continue
        k_params = 2 * (m + 1) + m
        bic_val = n * float(np.log(max(tot_ssr / n, 1e-12))) + k_params * float(np.log(n)) * 1.25
        bic_by_k[m] = bic_val
        if bic_val < best_bic:
            best_bic = bic_val
            best_k = m

    # Backtrack segment boundaries for best_k
    bounds: List[tuple[int, int]] = []
    cur = n
    m_cur = best_k
    while m_cur > 0:
        prev = int(back[m_cur, cur])
        if prev < 0:
            break
        bounds.append((prev, cur))
        cur = prev
        m_cur -= 1
    bounds.append((0, cur))
    bounds.reverse()

    breaks = [int(yr[a]) for a, _ in bounds[1:]]
    means: List[float] = []
    slopes: List[float] = []
    for a, b in bounds:
        _, mu, sl = _segment_ssr_trend(t, y, a, b)
        means.append(mu)
        slopes.append(sl)

    _, max_cusum, max_cusum_yr = compute_recursive_cusum(yr.tolist(), y.tolist())
    return BaiPerronResult(
        n_obs=n,
        sup_f_stat=best_f,
        sup_f_year=sup_f_year,
        optimal_breaks=breaks,
        segment_means=means,
        segment_slopes_per_decade=slopes,
        bic_by_k=bic_by_k,
        max_cusum_abs=max_cusum,
        max_cusum_year=max_cusum_yr,
    )
