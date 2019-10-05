"""Original exposure-offset count models (Poisson IRLS, Quasi-Poisson / Negative Binomial
overdispersion, interval-censored <=40 likelihood, segmented BIC change-point detection,
and moving-block bootstrap uncertainty)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp


@dataclass(frozen=True)
class ExposureCountFit:
    model_family: str
    intercept: float
    slope_per_decade: float
    dispersion_alpha: float
    deviance: float
    aic: float
    bic: float
    censored_years_modeled: int
    slope_ci_low: float
    slope_ci_high: float
    converged: bool


@dataclass(frozen=True)
class ChangePointResult:
    change_points: list[int]
    segment_slopes_per_decade: list[float]
    null_bic: float
    segmented_bic: float
    delta_bic: float
    bootstrap_cp_iqr_years: float | None
    is_significant: bool


def fit_penalized_poisson_irls(
    years: np.ndarray,
    counts: np.ndarray,
    log_exposure: np.ndarray,
    obs_mask: np.ndarray,
    ridge_penalty: float = 1e-4,
    max_iter: int = 40,
) -> tuple[np.ndarray, float, float, bool]:
    """Fits log-linear Poisson GLM with log(exposure) offset via IRLS:
    log(mu_t) = log(E_t) + beta_0 + beta_1 * ((t - t_mid) / 10).
    Returns `(beta, deviance, dispersion_phi, converged)`."""
    valid = obs_mask & np.isfinite(counts) & np.isfinite(log_exposure) & (counts >= 0)
    if np.sum(valid) < 4:
        return np.array([0.0, 0.0]), 0.0, 1.0, False

    y = counts[valid]
    off = log_exposure[valid]
    t_mid = float(np.mean(years[valid]))
    x1 = (years[valid] - t_mid) / 10.0
    X = np.column_stack([np.ones_like(x1), x1])
    P = np.diag([0.0, ridge_penalty])

    beta = np.array([float(np.log(np.maximum(np.mean(y / np.exp(off)), 1e-6))), 0.0])
    converged = False
    for _ in range(max_iter):
        eta = np.clip(off + X @ beta, -25.0, 25.0)
        mu = np.exp(eta)
        W = np.maximum(mu, 1e-9)
        z = eta - off + (y - mu) / W
        XtW = X.T * W
        H = XtW @ X + P
        rhs = XtW @ z
        try:
            beta_new = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        if np.max(np.abs(beta_new - beta)) < 1e-7:
            beta = beta_new
            converged = True
            break
        beta = beta_new

    eta = np.clip(off + X @ beta, -25.0, 25.0)
    mu = np.maximum(np.exp(eta), 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / mu), 0.0)
    deviance = float(2.0 * np.sum(term - (y - mu)))
    dof = max(1, int(np.sum(valid)) - 2)
    pearson_chi2 = float(np.sum(((y - mu) ** 2) / mu))
    dispersion_phi = max(1.0, pearson_chi2 / dof)
    return beta, deviance, dispersion_phi, converged


def fit_negbin_censored_offset(
    years: np.ndarray,
    counts: np.ndarray,
    log_exposure: np.ndarray,
    status_codes: np.ndarray,
    censor_floor_corpus: float = 40.0,
    bootstrap_reps: int = 80,
    seed: int = 42,
) -> ExposureCountFit:
    """Fits a Negative Binomial NB2 model with log(exposure) offset and explicit
    left-censored likelihood contribution for `status_codes == 0` (CensoredBelowThreshold):
    for censored year t, adds log P(Y_t <= c_t) where c_t = min(40, c_budget) instead of
    zero-filling Y_t = 0. Uses moving-block bootstrap for CI under serial autocorrelation."""
    obs_mask = (status_codes == 1) | (status_codes == 2)
    cens_mask = status_codes == 0
    usable = (obs_mask | cens_mask) & np.isfinite(log_exposure)

    if np.sum(obs_mask & usable) < 5:
        return ExposureCountFit(
            model_family="negbin_censored",
            intercept=0.0,
            slope_per_decade=0.0,
            dispersion_alpha=1.0,
            deviance=0.0,
            aic=0.0,
            bic=0.0,
            censored_years_modeled=int(np.sum(cens_mask & usable)),
            slope_ci_low=0.0,
            slope_ci_high=0.0,
            converged=False,
        )

    u_years = years[usable]
    u_counts = counts[usable]
    u_off = log_exposure[usable]
    u_cens = cens_mask[usable]
    t_mid = float(np.mean(u_years))
    x1 = (u_years - t_mid) / 10.0

    # Initialize from Poisson IRLS
    beta_init, _, phi_init, _ = fit_penalized_poisson_irls(
        years, np.where(np.isfinite(counts), counts, 0.0), log_exposure, obs_mask & usable
    )
    log_alpha_init = float(np.log(max(0.05, (phi_init - 1.0) * 0.25)))

    k_max = int(max(0, censor_floor_corpus))
    ks = np.arange(0, k_max + 1, dtype=np.float64)[None, :]

    def neg_log_lik(params: np.ndarray) -> float:
        b0, b1, log_alpha = params
        alpha = np.exp(log_alpha)
        r = 1.0 / alpha
        eta = np.clip(u_off + b0 + b1 * x1, -20.0, 20.0)
        mu = np.exp(eta)
        p = r / (r + mu)

        ll = 0.0
        obs_idx = ~u_cens
        if np.any(obs_idx):
            y_o = u_counts[obs_idx]
            p_o = p[obs_idx]
            ll_obs = (
                gammaln(y_o + r)
                - gammaln(r)
                - gammaln(y_o + 1.0)
                + r * np.log(np.maximum(p_o, 1e-12))
                + y_o * np.log(np.maximum(1.0 - p_o, 1e-12))
            )
            ll += float(np.sum(ll_obs))

        if np.any(u_cens):
            p_c = p[u_cens][:, None]
            log_pmf = (
                gammaln(ks + r)
                - gammaln(r)
                - gammaln(ks + 1.0)
                + r * np.log(np.maximum(p_c, 1e-12))
                + ks * np.log(np.maximum(1.0 - p_c, 1e-12))
            )
            log_cdf = logsumexp(log_pmf, axis=1)
            ll += float(np.sum(log_cdf))

        penalty = 1e-3 * (b1**2) + 1e-3 * (log_alpha**2)
        return -ll + penalty

    init = np.array(
        [
            float(np.clip(beta_init[0], -14.0, 14.0)),
            float(np.clip(beta_init[1], -4.5, 4.5)),
            float(np.clip(log_alpha_init, -7.5, 3.5)),
        ],
        dtype=np.float64,
    )
    res = minimize(
        neg_log_lik,
        init,
        method="L-BFGS-B",
        bounds=[(-15.0, 15.0), (-5.0, 5.0), (-8.0, 4.0)],
    )
    b0, b1, log_alpha = res.x
    alpha = float(np.exp(log_alpha))
    n_tot = len(u_years)
    nll = float(res.fun)
    aic = 2.0 * 3.0 + 2.0 * nll
    bic = 3.0 * np.log(max(2, n_tot)) + 2.0 * nll

    # Moving-block bootstrap (block_len=5 years) capturing serial autocorrelation
    rng = np.random.default_rng(seed)
    boot_slopes: list[float] = []
    block_len = min(5, max(2, n_tot // 4))
    n_blocks = max(1, int(np.ceil(n_tot / block_len)))

    for _ in range(bootstrap_reps):
        idx_list: list[int] = []
        for _b in range(n_blocks):
            start = int(rng.integers(0, max(1, n_tot - block_len + 1)))
            idx_list.extend(range(start, min(n_tot, start + block_len)))
        b_idx = np.array(idx_list[:n_tot], dtype=np.int32)
        b_obs = ~u_cens[b_idx]
        if np.sum(b_obs) < 4:
            continue
        beta_b, _, _, ok_b = fit_penalized_poisson_irls(
            u_years[b_idx],
            np.where(b_obs, u_counts[b_idx], 0.0),
            u_off[b_idx],
            b_obs,
        )
        if ok_b and np.isfinite(beta_b[1]):
            boot_slopes.append(float(beta_b[1]))

    if len(boot_slopes) >= 10:
        ci_lo = float(np.percentile(boot_slopes, 2.5))
        ci_hi = float(np.percentile(boot_slopes, 97.5))
    else:
        ci_lo = float(b1)
        ci_hi = float(b1)

    return ExposureCountFit(
        model_family="negbin_censored_nb2",
        intercept=float(b0),
        slope_per_decade=float(b1),
        dispersion_alpha=alpha,
        deviance=2.0 * nll,
        aic=float(aic),
        bic=float(bic),
        censored_years_modeled=int(np.sum(u_cens)),
        slope_ci_low=ci_lo,
        slope_ci_high=ci_hi,
        converged=bool(res.success),
    )


def detect_poisson_changepoints(
    years: np.ndarray,
    counts: np.ndarray,
    log_exposure: np.ndarray,
    obs_mask: np.ndarray,
    max_changepoints: int = 2,
    min_seg_len: int = 8,
    bootstrap_reps: int = 40,
    seed: int = 7,
) -> ChangePointResult:
    """Detects structural breaks in exposure-adjusted count trends using penalized
    segmented Poisson likelihood + BIC model selection (binary segmentation)."""
    valid = obs_mask & np.isfinite(counts) & np.isfinite(log_exposure) & (counts >= 0)
    y_arr = years[valid]
    c_arr = counts[valid]
    o_arr = log_exposure[valid]
    n = len(y_arr)
    if n < min_seg_len * 2:
        return ChangePointResult([], [], 0.0, 0.0, 0.0, None, False)

    def segment_nll(s: int, e: int) -> tuple[float, float]:
        sub_y = y_arr[s:e]
        sub_c = c_arr[s:e]
        sub_o = o_arr[s:e]
        sub_mask = np.ones(len(sub_y), dtype=bool)
        beta, _, _, _ = fit_penalized_poisson_irls(sub_y, sub_c, sub_o, sub_mask)
        t_mid = float(np.mean(sub_y))
        eta = np.clip(sub_o + beta[0] + beta[1] * ((sub_y - t_mid) / 10.0), -20.0, 20.0)
        mu = np.exp(eta)
        # Poisson NLL up to log(y!) constant
        nll = float(np.sum(mu - sub_c * eta + gammaln(sub_c + 1.0)))
        return nll, float(beta[1])

    null_nll, null_slope = segment_nll(0, n)
    null_bic = 2.0 * null_nll + 2.0 * np.log(n)

    def find_best_splits(
        splits: list[int],
    ) -> tuple[list[int], float, list[float]]:
        bounds = [0] + sorted(splits) + [n]
        cur_nll = 0.0
        slopes = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            seg_l, seg_s = segment_nll(a, b)
            cur_nll += seg_l
            slopes.append(seg_s)
        return splits, cur_nll, slopes

    chosen_idx: list[int] = []
    cur_bic = null_bic
    cur_slopes = [null_slope]

    for _ in range(max_changepoints):
        bounds = [0] + sorted(chosen_idx) + [n]
        best_cand = None
        best_bic = cur_bic
        best_slopes = cur_slopes

        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < 2 * min_seg_len:
                continue
            for split in range(a + min_seg_len, b - min_seg_len + 1, 2):
                cand = sorted(chosen_idx + [split])
                _, cand_nll, cand_slopes = find_best_splits(cand)
                k_params = (len(cand) + 1) * 2 + len(cand)
                cand_bic = 2.0 * cand_nll + k_params * np.log(n)
                if cand_bic + 6.0 < best_bic:
                    best_bic = cand_bic
                    best_cand = cand
                    best_slopes = cand_slopes
        if best_cand is not None:
            chosen_idx = best_cand
            cur_bic = best_bic
            cur_slopes = best_slopes
        else:
            break

    cp_years = [int(y_arr[i]) for i in chosen_idx]
    delta_bic = float(null_bic - cur_bic)

    # Parametric Poisson residual bootstrap for primary change-point location IQR
    cp_iqr: float | None = None
    if cp_years and bootstrap_reps > 0:
        rng = np.random.default_rng(seed)
        bounds = [0] + sorted(chosen_idx) + [n]
        mu_hat = np.empty(n, dtype=np.float64)
        for a, b in zip(bounds[:-1], bounds[1:]):
            beta, _, _, _ = fit_penalized_poisson_irls(
                y_arr[a:b], c_arr[a:b], o_arr[a:b], np.ones(b - a, dtype=bool)
            )
            t_mid = float(np.mean(y_arr[a:b]))
            mu_hat[a:b] = np.exp(
                np.clip(o_arr[a:b] + beta[0] + beta[1] * ((y_arr[a:b] - t_mid) / 10.0), -18.0, 18.0)
            )
        boot_first_cp: list[int] = []
        for _ in range(bootstrap_reps):
            sim_c = rng.poisson(np.clip(mu_hat, 1e-6, 1e8)).astype(np.float64)
            best_s_bic = np.inf
            best_s_yr = None
            for split in range(min_seg_len, n - min_seg_len + 1, 3):
                b1, _, _, _ = fit_penalized_poisson_irls(
                    y_arr[:split], sim_c[:split], o_arr[:split], np.ones(split, dtype=bool)
                )
                b2, _, _, _ = fit_penalized_poisson_irls(
                    y_arr[split:], sim_c[split:], o_arr[split:], np.ones(n - split, dtype=bool)
                )
                m1 = float(np.mean(y_arr[:split]))
                m2 = float(np.mean(y_arr[split:]))
                e1 = np.clip(o_arr[:split] + b1[0] + b1[1] * ((y_arr[:split] - m1) / 10.0), -20, 20)
                e2 = np.clip(o_arr[split:] + b2[0] + b2[1] * ((y_arr[split:] - m2) / 10.0), -20, 20)
                nll1 = float(np.sum(np.exp(e1) - sim_c[:split] * e1))
                nll2 = float(np.sum(np.exp(e2) - sim_c[split:] * e2))
                sb = 2.0 * (nll1 + nll2)
                if sb < best_s_bic:
                    best_s_bic = sb
                    best_s_yr = int(y_arr[split])
            if best_s_yr is not None:
                boot_first_cp.append(best_s_yr)
        if len(boot_first_cp) >= 5:
            cp_iqr = float(np.percentile(boot_first_cp, 75) - np.percentile(boot_first_cp, 25))

    return ChangePointResult(
        change_points=cp_years,
        segment_slopes_per_decade=cur_slopes,
        null_bic=float(null_bic),
        segmented_bic=float(cur_bic),
        delta_bic=delta_bic,
        bootstrap_cp_iqr_years=cp_iqr,
        is_significant=delta_bic >= 10.0 and len(cp_years) > 0,
    )
