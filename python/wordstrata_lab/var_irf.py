"""Structural Vector Autoregression (VAR), Cholesky Orthogonalized Impulse Response
Functions (IRFs), bootstrap 90% uncertainty bands, and Forecast Error Variance
Decomposition (FEVD) across regional and academic diachronic corpora."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class VarFitResult:
    """Estimated reduced-form VAR(p) system across K aligned corpus series."""

    order: int
    n_obs: int
    channel_names: tuple[str, ...]
    intercepts: np.ndarray
    coef_matrices: list[np.ndarray]
    sigma_u: np.ndarray
    cholesky_p: np.ndarray
    aic: float
    bic: float
    stable_max_eigen_mod: float


@dataclass(frozen=True)
class IrfSummary:
    """Impulse response trajectories and 90% residual bootstrap bands."""

    horizon: int
    shock_channel: str
    response_channel: str
    point_irf: list[float]
    cumulative_irf: list[float]
    ci90_low: list[float]
    ci90_high: list[float]
    peak_horizon: int
    peak_response: float


def _companion_max_mod(coef_matrices: Sequence[np.ndarray]) -> float:
    p = len(coef_matrices)
    k = coef_matrices[0].shape[0]
    dim = k * p
    comp = np.zeros((dim, dim), dtype=np.float64)
    for lag_idx, mat in enumerate(coef_matrices):
        comp[:k, lag_idx * k : (lag_idx + 1) * k] = mat
    if p > 1:
        comp[k:, : k * (p - 1)] = np.eye(k * (p - 1), dtype=np.float64)
    eigvals = np.linalg.eigvals(comp)
    return float(np.max(np.abs(eigvals))) if eigvals.size > 0 else 0.0


def fit_var_p(
    series_matrix: np.ndarray,
    channel_names: Sequence[str],
    lags: int = 2,
    ridge: float = 1e-4,
) -> VarFitResult:
    """Fits a stationary reduced-form VAR(p) system with light ridge stabilization.

    `series_matrix` has shape `(T, K)`. Rows containing non-finite values are masked
    from the lag design matrix rather than linearly fabricated.
    """
    arr = np.asarray(series_matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("series_matrix must be 2D with at least 2 channels")
    t_len, k = arr.shape
    p = max(1, min(int(lags), max(1, (t_len - 4) // 3)))
    if len(channel_names) != k:
        raise ValueError("channel_names length mismatch")

    y_rows: list[np.ndarray] = []
    x_rows: list[np.ndarray] = []
    for t in range(p, t_len):
        window = arr[t - p : t + 1]
        if not np.all(np.isfinite(window)):
            continue
        y_rows.append(arr[t])
        lag_vec = [1.0]
        for l_idx in range(1, p + 1):
            lag_vec.extend(arr[t - l_idx].tolist())
        x_rows.append(np.asarray(lag_vec, dtype=np.float64))

    if len(y_rows) < k * p + 4:
        raise ValueError("insufficient contiguous valid observations for VAR estimation")

    y_mat = np.vstack(y_rows)
    x_mat = np.vstack(x_rows)
    n_eff = y_mat.shape[0]
    m = x_mat.shape[1]

    reg = np.eye(m, dtype=np.float64) * float(ridge)
    reg[0, 0] = 0.0
    xtx = x_mat.T @ x_mat + reg
    beta = np.linalg.solve(xtx, x_mat.T @ y_mat)  # (1 + K*p, K)
    resid = y_mat - x_mat @ beta

    dof = max(1, n_eff - m)
    sigma_u = (resid.T @ resid) / float(dof)
    sigma_u = 0.5 * (sigma_u + sigma_u.T) + np.eye(k, dtype=np.float64) * 1e-10
    chol_p = np.linalg.cholesky(sigma_u)

    intercepts = beta[0].copy()
    coef_matrices: list[np.ndarray] = []
    for l_idx in range(p):
        block = beta[1 + l_idx * k : 1 + (l_idx + 1) * k, :]
        coef_matrices.append(block.T.copy())

    sign, logdet = np.linalg.slogdet(sigma_u)
    safe_logdet = float(logdet) if sign > 0 else float(np.sum(np.log(np.maximum(1e-12, np.diag(sigma_u)))))
    n_params = k * m
    aic = safe_logdet + (2.0 * n_params) / float(n_eff)
    bic = safe_logdet + (np.log(float(n_eff)) * n_params) / float(n_eff)

    return VarFitResult(
        order=p,
        n_obs=n_eff,
        channel_names=tuple(channel_names),
        intercepts=intercepts,
        coef_matrices=coef_matrices,
        sigma_u=sigma_u,
        cholesky_p=chol_p,
        aic=float(aic),
        bic=float(bic),
        stable_max_eigen_mod=_companion_max_mod(coef_matrices),
    )


def compute_ma_matrices(coef_matrices: Sequence[np.ndarray], horizon: int) -> list[np.ndarray]:
    """Computes Wold MA moving-average coefficient matrices Phi_0 .. Phi_h."""
    p = len(coef_matrices)
    k = coef_matrices[0].shape[0]
    phis: list[np.ndarray] = [np.eye(k, dtype=np.float64)]
    for h in range(1, horizon + 1):
        mat = np.zeros((k, k), dtype=np.float64)
        for i in range(1, min(p, h) + 1):
            mat += coef_matrices[i - 1] @ phis[h - i]
        phis.append(mat)
    return phis


def compute_orthogonal_irf(
    fit: VarFitResult,
    shock_idx: int,
    response_idx: int,
    horizon: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes one-standard-deviation Cholesky orthogonalized IRF and cumulative IRF."""
    phis = compute_ma_matrices(fit.coef_matrices, horizon)
    theta = [phi @ fit.cholesky_p for phi in phis]
    raw = np.array([float(mat[response_idx, shock_idx]) for mat in theta], dtype=np.float64)
    return raw, np.cumsum(raw)


def _contiguous_residuals(arr: np.ndarray, fit: VarFitResult) -> np.ndarray:
    """Use exactly the contiguous lag windows that define the reduced form."""
    p = fit.order
    residuals = []
    for t in range(p, len(arr)):
        if not np.isfinite(arr[t-p:t+1]).all():
            continue
        prediction = fit.intercepts.copy()
        for lag, coef in enumerate(fit.coef_matrices, 1):
            prediction += coef @ arr[t-lag]
        residuals.append(arr[t] - prediction)
    return np.asarray(residuals, dtype=np.float64)


def bootstrap_var_irf(
    series_matrix: np.ndarray,
    channel_names: Sequence[str],
    shock_channel: str,
    response_channel: str,
    lags: int = 2,
    horizon: int = 8,
    n_boot: int = 80,
    seed: int = 42,
) -> IrfSummary:
    """Computes point orthogonalized IRF alongside residual-bootstrap 90% intervals."""
    base = fit_var_p(series_matrix, channel_names, lags=lags)
    k = len(channel_names)
    p = base.order
    shock_idx = list(channel_names).index(shock_channel)
    resp_idx = list(channel_names).index(response_channel)

    point_raw, cum_raw = compute_orthogonal_irf(base, shock_idx, resp_idx, horizon=horizon)

    # Do not compress gaps into false adjacent observations. Generate on
    # the original time axis, then reapply the original observation mask.
    arr = np.asarray(series_matrix, dtype=np.float64)
    mask = np.isfinite(arr)
    resid = _contiguous_residuals(arr, base)
    resid_centered = resid - np.mean(resid, axis=0, keepdims=True)
    first = next(t for t in range(p, len(arr)) if mask[t-p:t+1].all())
    initial = arr[first-p:first].copy()
    t_len = len(arr)

    rng = np.random.default_rng(seed)
    boot_curves = np.zeros((n_boot, horizon + 1), dtype=np.float64)
    for b in range(n_boot):
        sim = np.zeros_like(arr)
        sim[:p] = initial
        draw_idx = rng.integers(0, resid_centered.shape[0], size=t_len - p)
        for t in range(p, t_len):
            nxt = base.intercepts.copy()
            for l_idx in range(1, p + 1):
                nxt += base.coef_matrices[l_idx - 1] @ sim[t - l_idx]
            nxt += resid_centered[draw_idx[t - p]]
            sim[t] = nxt
        sim[~mask] = np.nan
        try:
            b_fit = fit_var_p(sim, channel_names, lags=p)
            b_irf, _ = compute_orthogonal_irf(b_fit, shock_idx, resp_idx, horizon=horizon)
            boot_curves[b] = b_irf
        except Exception:
            boot_curves[b] = point_raw

    lo = np.quantile(boot_curves, 0.05, axis=0)
    hi = np.quantile(boot_curves, 0.95, axis=0)
    peak_idx = int(np.argmax(np.abs(point_raw)))

    return IrfSummary(
        horizon=horizon,
        shock_channel=shock_channel,
        response_channel=response_channel,
        point_irf=[round(float(x), 6) for x in point_raw],
        cumulative_irf=[round(float(x), 6) for x in cum_raw],
        ci90_low=[round(float(x), 6) for x in lo],
        ci90_high=[round(float(x), 6) for x in hi],
        peak_horizon=peak_idx,
        peak_response=float(point_raw[peak_idx]),
    )


def forecast_error_variance_decomposition(fit: VarFitResult, horizon: int = 10) -> dict[str, Any]:
    """Computes h-step FEVD share explained by each structural Cholesky shock."""
    k = len(fit.channel_names)
    phis = compute_ma_matrices(fit.coef_matrices, horizon)
    shares = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        denom = 0.0
        numer = np.zeros(k, dtype=np.float64)
        for h in range(horizon):
            theta_h = phis[h] @ fit.cholesky_p
            row = theta_h[i, :] ** 2
            numer += row
            denom += float(np.sum(row))
        shares[i, :] = numer / max(1e-12, denom)

    return {
        "horizon": horizon,
        "channels": list(fit.channel_names),
        "fevd_matrix": [[round(float(v), 4) for v in row] for row in shares],
    }
