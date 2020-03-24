"""Two-Way Fixed Effects Difference-in-Differences and Dynamic Event-Study estimators
with explicit pre-trend placebo F-tests and wild cluster bootstrap inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.stats import f as f_dist


@dataclass(frozen=True)
class EventStudyCoef:
    """Single lead/lag coefficient relative to policy/lexical shock year."""

    rel_year: int
    estimate: float
    se_cluster: float
    ci95_low: float
    ci95_high: float
    p_value: float


@dataclass(frozen=True)
class DidEventStudyResult:
    """Output of TWFE dynamic event-study regression across unit-year panel."""

    treatment_year: int
    reference_rel_year: int
    att_post_mean: float
    att_se: float
    att_p_value: float
    pre_trend_f_stat: float
    pre_trend_p_value: float
    parallel_trends_plausible: bool
    wild_cluster_p_value: float
    n_obs: int
    n_units: int
    coefficients: list[EventStudyCoef]


def fit_twfe_event_study(
    outcomes: np.ndarray,
    treated_mask: np.ndarray,
    years: Sequence[int],
    treatment_year: int,
    min_lead: int = -6,
    max_lag: int = 8,
    n_boot: int = 120,
    seed: int = 42,
) -> DidEventStudyResult:
    """Fits Two-Way Fixed Effects dynamic event-study regression:

        y_{it} = alpha_i + gamma_t + sum_{k != -1} beta_k * D_i * 1{t - t0 == k} + eps_{it}

    `outcomes` has shape `(N_units, T_years)` with optional NaNs excluded automatically.
    `treated_mask` is boolean array of length `N_units`.
    """
    y_mat = np.asarray(outcomes, dtype=np.float64)
    tr = np.asarray(treated_mask, dtype=bool)
    yrs = np.asarray(years, dtype=int)
    if y_mat.ndim != 2 or y_mat.shape[0] != tr.size or y_mat.shape[1] != yrs.size:
        raise ValueError("Shape mismatch among outcomes, treated_mask, and years")
    n_units, n_years = y_mat.shape
    if int(np.sum(tr)) == 0 or int(np.sum(~tr)) == 0:
        raise ValueError("Need at least one treated and one control unit")

    rel_bins = [k for k in range(min_lead, max_lag + 1) if k != -1]
    k_cols = len(rel_bins)

    # Assemble long panel of finite observations
    rows_y: list[float] = []
    rows_u: list[int] = []
    rows_t: list[int] = []
    rows_d: list[list[float]] = []

    for u in range(n_units):
        is_tr = bool(tr[u])
        for t_idx, yr in enumerate(yrs):
            val = y_mat[u, t_idx]
            if not np.isfinite(val):
                continue
            rel = int(yr - treatment_year)
            # Bin endpoints to keep tail leads/lags informative if window exceeds leads
            rel_clamped = max(min_lead, min(max_lag, rel)) if rel >= min_lead - 5 and rel <= max_lag + 5 else None
            vec = [0.0] * k_cols
            if is_tr and rel_clamped is not None and rel_clamped != -1 and rel_clamped in rel_bins:
                vec[rel_bins.index(rel_clamped)] = 1.0
            rows_y.append(float(val))
            rows_u.append(u)
            rows_t.append(t_idx)
            rows_d.append(vec)

    n_obs = len(rows_y)
    if n_obs < n_units + n_years + k_cols + 2:
        raise ValueError("Insufficient finite panel cells for TWFE estimation")

    y_vec = np.asarray(rows_y, dtype=np.float64)
    u_idx = np.asarray(rows_u, dtype=int)
    t_idx_arr = np.asarray(rows_t, dtype=int)
    d_mat = np.asarray(rows_d, dtype=np.float64)

    # Full fixed effects matrix (drop one time FE for collinearity; include unit dummies + T-1 year dummies + K event dummies)
    u_fe = np.zeros((n_obs, n_units), dtype=np.float64)
    u_fe[np.arange(n_obs), u_idx] = 1.0
    t_fe = np.zeros((n_obs, max(0, n_years - 1)), dtype=np.float64)
    for row_i, ti in enumerate(t_idx_arr):
        if ti > 0:
            t_fe[row_i, ti - 1] = 1.0

    x_full = np.hstack([u_fe, t_fe, d_mat])
    xtx = x_full.T @ x_full + np.eye(x_full.shape[1], dtype=np.float64) * 1e-8
    beta_all = np.linalg.solve(xtx, x_full.T @ y_vec)
    resid = y_vec - x_full @ beta_all

    offset = n_units + max(0, n_years - 1)
    gamma_hat = beta_all[offset:]

    # Cluster-robust (Liang-Zeger) CR1 covariance over units
    p_total = x_full.shape[1]
    bread = np.linalg.inv(xtx)
    meat = np.zeros((p_total, p_total), dtype=np.float64)
    for u in range(n_units):
        mask = u_idx == u
        if not np.any(mask):
            continue
        score_u = x_full[mask].T @ resid[mask]
        meat += np.outer(score_u, score_u)

    scale = (float(n_units) / float(max(1, n_units - 1))) * (
        float(n_obs - 1) / float(max(1, n_obs - p_total))
    )
    vcov_full = scale * (bread @ meat @ bread)
    vcov_d = vcov_full[offset:, offset:]

    coefs: list[EventStudyCoef] = []
    for idx, k in enumerate(rel_bins):
        est = float(gamma_hat[idx])
        se = float(np.sqrt(max(1e-12, vcov_d[idx, idx])))
        z = est / se
        pval = float(2.0 * (1.0 - f_dist.cdf(z * z, 1, max(1, n_units - 1))))
        coefs.append(
            EventStudyCoef(
                rel_year=k,
                estimate=round(est, 6),
                se_cluster=round(se, 6),
                ci95_low=round(est - 1.96 * se, 6),
                ci95_high=round(est + 1.96 * se, 6),
                p_value=float(np.clip(pval, 0.0, 1.0)),
            )
        )

    # Joint pre-trend F-test on all leads < -1
    lead_idxs = [i for i, k in enumerate(rel_bins) if k < -1]
    if lead_idxs:
        g_pre = gamma_hat[lead_idxs]
        v_pre = vcov_d[np.ix_(lead_idxs, lead_idxs)] + np.eye(len(lead_idxs)) * 1e-10
        wald = float(g_pre.T @ np.linalg.solve(v_pre, g_pre))
        pre_f = max(0.0, wald / float(len(lead_idxs)))
        pre_p = float(1.0 - f_dist.cdf(pre_f, len(lead_idxs), max(1, n_units - 1)))
    else:
        pre_f = 0.0
        pre_p = 1.0

    # Average post ATT across k >= 0
    post_idxs = [i for i, k in enumerate(rel_bins) if k >= 0]
    w_post = np.zeros(k_cols, dtype=np.float64)
    for i in post_idxs:
        w_post[i] = 1.0 / float(max(1, len(post_idxs)))
    att_mean = float(w_post @ gamma_hat)
    att_se = float(np.sqrt(max(1e-12, float(w_post @ vcov_d @ w_post))))
    att_t = att_mean / att_se
    att_p = float(1.0 - f_dist.cdf(att_t * att_t, 1, max(1, n_units - 1)))

    # Rademacher wild cluster bootstrap on ATT t-statistic
    rng = np.random.default_rng(seed)
    boot_ts: list[float] = []
    fitted = x_full @ beta_all
    for _ in range(n_boot):
        weights_u = rng.choice([-1.0, 1.0], size=n_units)
        y_star = fitted + resid * weights_u[u_idx]
        b_star = np.linalg.solve(xtx, x_full.T @ y_star)
        g_star = b_star[offset:]
        att_star = float(w_post @ (g_star - gamma_hat))
        boot_ts.append(abs(att_star / att_se))
    wild_p = float(np.mean(np.asarray(boot_ts) >= abs(att_t))) if boot_ts else att_p

    return DidEventStudyResult(
        treatment_year=treatment_year,
        reference_rel_year=-1,
        att_post_mean=round(att_mean, 6),
        att_se=round(att_se, 6),
        att_p_value=float(np.clip(att_p, 0.0, 1.0)),
        pre_trend_f_stat=round(pre_f, 4),
        pre_trend_p_value=round(pre_p, 6),
        parallel_trends_plausible=bool(pre_p >= 0.05),
        wild_cluster_p_value=round(float(np.clip(wild_p, 0.0, 1.0)), 6),
        n_obs=n_obs,
        n_units=n_units,
        coefficients=coefs,
    )
