"""Autocorrelation-robust longitudinal trend estimation for historical word series.

Historical token-count series exhibit strong serial dependence (book reprint inertia,
multi-year publishing waves). Standard Poisson/NB2 standard errors assume temporal
independence and underestimate uncertainty when lag-1 residual correlation exceeds 0.3.
This module provides:
1. Newey-West Heteroskedasticity and Autocorrelation Consistent (HAC) sandwich covariance
   with Bartlett kernel weights.
2. Generalized Estimating Equations (GEE) quasi-Poisson solver under an AR(1) working
   correlation matrix across contiguous observed temporal blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class HacTrendResult:
    """Linear-in-log-rate slope estimate with both naive and Newey-West HAC inference."""

    slope_per_decade: float
    se_naive: float
    se_hac: float
    z_naive: float
    z_hac: float
    p_value_hac: float
    lag1_autocorr: float
    bandwidth_used: int
    variance_inflation_factor: float
    n_obs: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "slope_per_decade": round(self.slope_per_decade, 6),
            "se_naive": round(self.se_naive, 6),
            "se_hac": round(self.se_hac, 6),
            "z_naive": round(self.z_naive, 4),
            "z_hac": round(self.z_hac, 4),
            "p_value_hac": float(self.p_value_hac),
            "lag1_autocorr": round(self.lag1_autocorr, 4),
            "bandwidth_used": int(self.bandwidth_used),
            "variance_inflation_factor": round(self.variance_inflation_factor, 4),
            "n_obs": int(self.n_obs),
        }


def _normal_two_sided_p(z: float) -> float:
    from math import erfc, sqrt

    return float(erfc(abs(z) / sqrt(2.0)))


def _fit_poisson_irls(
    X: np.ndarray,
    y: np.ndarray,
    log_exposure: np.ndarray,
    max_iter: int = 35,
) -> tuple[np.ndarray, np.ndarray]:
    """Fits log-link Poisson regression via iteratively reweighted least squares."""
    p = X.shape[1]
    beta = np.zeros(p, dtype=float)
    mean_rate = max(float(np.sum(y) / max(float(np.sum(np.exp(log_exposure))), 1.0)), 1e-12)
    beta[0] = float(np.log(mean_rate))

    for _ in range(max_iter):
        eta = np.clip(X @ beta + log_exposure, -25.0, 25.0)
        mu = np.exp(eta)
        w = np.maximum(mu, 1e-10)
        z = (eta - log_exposure) + (y - mu) / w
        Xw = X * w[:, None]
        hess = X.T @ Xw + 1e-8 * np.eye(p)
        rhs = X.T @ (w * z)
        try:
            beta_new = np.linalg.solve(hess, rhs)
        except np.linalg.LinAlgError:
            break
        if np.max(np.abs(beta_new - beta)) < 1e-7:
            beta = beta_new
            break
        beta = beta_new
    mu_final = np.exp(np.clip(X @ beta + log_exposure, -25.0, 25.0))
    return beta, mu_final


def fit_newey_west_poisson(
    years: Sequence[int],
    counts: Sequence[float],
    exposure: Sequence[float],
    bandwidth: int | None = None,
) -> HacTrendResult:
    """Estimates log-rate slope per decade with Bartlett-kernel Newey-West HAC covariance."""
    y_arr = np.asarray(counts, dtype=float)
    exp_arr = np.maximum(np.asarray(exposure, dtype=float), 1.0)
    t_arr = np.asarray(years, dtype=float)
    n = len(t_arr)
    if n < 6:
        return HacTrendResult(0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0, 1.0, n)

    order = np.argsort(t_arr)
    t_arr = t_arr[order]
    y_arr = y_arr[order]
    exp_arr = exp_arr[order]

    t_dec = (t_arr - np.mean(t_arr)) / 10.0
    X = np.column_stack([np.ones(n), t_dec])
    log_exp = np.log(exp_arr)
    beta, mu = _fit_poisson_irls(X, y_arr, log_exp)

    # Pearson residuals and estimating-equation scores u_t = x_t * (y_t - mu_t)
    resid = y_arr - mu
    pearson = resid / np.sqrt(np.maximum(mu, 1e-6))
    p_var = float(np.var(pearson))
    rho1 = 0.0
    if p_var > 1e-12 and n > 2:
        p_c = pearson - np.mean(pearson)
        rho1 = float(np.dot(p_c[:-1], p_c[1:]) / max(float(np.dot(p_c, p_c)), 1e-12))

    # Bread: inverse Hessian H = (X' W X)^(-1) where W = diag(mu)
    H = (X.T * mu) @ X + 1e-8 * np.eye(2)
    H_inv = np.linalg.inv(H)

    # Overdispersion-adjusted naive covariance (quasi-Poisson phi)
    phi = max(float(np.sum(pearson**2) / max(n - 2, 1)), 1.0)
    cov_naive = phi * H_inv

    # Andrews/Newey-West automatic plug-in lag bandwidth L = floor(4 * (n/100)^(2/9))
    L = bandwidth if bandwidth is not None else max(1, int(np.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))))
    scores = X * resid[:, None]  # (n, 2)
    S = scores.T @ scores
    for lag in range(1, min(L, n - 1) + 1):
        weight = 1.0 - lag / float(L + 1)
        gamma_l = scores[lag:].T @ scores[:-lag]
        S = S + weight * (gamma_l + gamma_l.T)

    cov_hac = H_inv @ S @ H_inv
    se_naive = float(np.sqrt(max(cov_naive[1, 1], 1e-12)))
    se_hac = float(np.sqrt(max(cov_hac[1, 1], 1e-12)))
    slope = float(beta[1])
    z_naive = slope / se_naive
    z_hac = slope / se_hac
    vif = (se_hac / max(se_naive, 1e-12)) ** 2
    return HacTrendResult(
        slope_per_decade=slope,
        se_naive=se_naive,
        se_hac=se_hac,
        z_naive=z_naive,
        z_hac=z_hac,
        p_value_hac=_normal_two_sided_p(z_hac),
        lag1_autocorr=rho1,
        bandwidth_used=L,
        variance_inflation_factor=vif,
        n_obs=n,
    )


@dataclass
class GeeAr1Result:
    """Quasi-Poisson GEE AR(1) longitudinal regression output."""

    intercept: float
    slope_per_decade: float
    ar1_rho: float
    quasi_dispersion_phi: float
    se_robust: float
    p_value_robust: float
    iterations: int
    clusters_used: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "intercept": round(self.intercept, 6),
            "slope_per_decade": round(self.slope_per_decade, 6),
            "ar1_rho": round(self.ar1_rho, 4),
            "quasi_dispersion_phi": round(self.quasi_dispersion_phi, 4),
            "se_robust": round(self.se_robust, 6),
            "p_value_robust": float(self.p_value_robust),
            "iterations": int(self.iterations),
            "clusters_used": int(self.clusters_used),
        }


def _ar1_inverse_matrix(m: int, rho: float) -> np.ndarray:
    """Exact closed-form inverse of m x m AR(1) correlation matrix R(rho)."""
    if m == 1 or abs(rho) < 1e-8:
        return np.eye(m, dtype=float)
    r = float(np.clip(rho, -0.92, 0.92))
    inv = np.zeros((m, m), dtype=float)
    denom = 1.0 - r * r
    for i in range(m):
        if i == 0 or i == m - 1:
            inv[i, i] = 1.0 / denom
        else:
            inv[i, i] = (1.0 + r * r) / denom
        if i + 1 < m:
            inv[i, i + 1] = -r / denom
            inv[i + 1, i] = -r / denom
    return inv


def fit_gee_ar1_poisson(
    years: Sequence[int],
    counts: Sequence[float],
    exposure: Sequence[float],
    max_block_len: int = 25,
    max_iter: int = 25,
) -> GeeAr1Result:
    """Fits quasi-Poisson GEE with AR(1) working correlation across contiguous year blocks."""
    y_arr = np.asarray(counts, dtype=float)
    exp_arr = np.maximum(np.asarray(exposure, dtype=float), 1.0)
    t_arr = np.asarray(years, dtype=int)
    n = len(t_arr)
    if n < 6:
        return GeeAr1Result(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0, 0)

    order = np.argsort(t_arr)
    t_arr = t_arr[order]
    y_arr = y_arr[order]
    exp_arr = exp_arr[order]
    t_dec = (t_arr.astype(float) - np.mean(t_arr)) / 10.0
    X = np.column_stack([np.ones(n), t_dec])
    log_exp = np.log(exp_arr)

    # Partition into contiguous gap-free year clusters bounded by max_block_len
    clusters: List[tuple[int, int]] = []
    start = 0
    for i in range(1, n):
        if t_arr[i] - t_arr[i - 1] > 1 or (i - start) >= max_block_len:
            clusters.append((start, i))
            start = i
    clusters.append((start, n))

    beta, mu = _fit_poisson_irls(X, y_arr, log_exp)
    rho = 0.0
    phi = 1.0
    iters = 0

    for it in range(max_iter):
        iters = it + 1
        mu = np.exp(np.clip(X @ beta + log_exp, -25.0, 25.0))
        pearson = (y_arr - mu) / np.sqrt(np.maximum(mu, 1e-8))
        phi = max(float(np.sum(pearson**2) / max(n - 2, 1)), 1e-3)

        # Estimate moment AR(1) parameter across contiguous lag-1 pairs inside clusters
        num = 0.0
        den = 0.0
        for a, b in clusters:
            if b - a >= 2:
                num += float(np.dot(pearson[a : b - 1], pearson[a + 1 : b]))
                den += float(np.dot(pearson[a:b], pearson[a:b]))
        rho = float(np.clip(num / max(den, 1e-9), -0.9, 0.9))

        bread = np.zeros((2, 2), dtype=float)
        grad = np.zeros(2, dtype=float)
        for a, b in clusters:
            m = b - a
            Xc = X[a:b]
            muc = np.maximum(mu[a:b], 1e-8)
            yc = y_arr[a:b]
            # D = diag(mu) @ X; V^(-1) = diag(mu^(-1/2)) @ R_inv @ diag(mu^(-1/2)) / phi
            sq_mu = np.sqrt(muc)
            # Scaled design: diag(sq_mu) @ Xc
            DX_scaled = Xc * sq_mu[:, None]
            R_inv = _ar1_inverse_matrix(m, rho)
            r_scaled = (yc - muc) / sq_mu
            bread += (DX_scaled.T @ R_inv @ DX_scaled) / phi
            grad += (DX_scaled.T @ R_inv @ r_scaled) / phi

        try:
            step = np.linalg.solve(bread + 1e-8 * np.eye(2), grad)
        except np.linalg.LinAlgError:
            break
        beta = beta + step
        if np.max(np.abs(step)) < 1e-6:
            break

    # Liang-Zeger cluster-robust sandwich variance
    mu = np.exp(np.clip(X @ beta + log_exp, -25.0, 25.0))
    bread = np.zeros((2, 2), dtype=float)
    meat = np.zeros((2, 2), dtype=float)
    for a, b in clusters:
        m = b - a
        Xc = X[a:b]
        muc = np.maximum(mu[a:b], 1e-8)
        sq_mu = np.sqrt(muc)
        DX_scaled = Xc * sq_mu[:, None]
        R_inv = _ar1_inverse_matrix(m, rho)
        u_c = (DX_scaled.T @ R_inv @ ((y_arr[a:b] - muc) / sq_mu)) / phi
        bread += (DX_scaled.T @ R_inv @ DX_scaled) / phi
        meat += np.outer(u_c, u_c)

    bread_inv = np.linalg.inv(bread + 1e-8 * np.eye(2))
    cov_rob = bread_inv @ meat @ bread_inv
    # Finite-cluster scale correction M / (M - 1) when M >= 4
    k = len(clusters)
    if k >= 4:
        cov_rob = cov_rob * (k / float(k - 1))
    se_rob = float(np.sqrt(max(cov_rob[1, 1], 1e-12)))
    slope = float(beta[1])
    return GeeAr1Result(
        intercept=float(beta[0]),
        slope_per_decade=slope,
        ar1_rho=rho,
        quasi_dispersion_phi=phi,
        se_robust=se_rob,
        p_value_robust=_normal_two_sided_p(slope / se_rob),
        iterations=iters,
        clusters_used=k,
    )
