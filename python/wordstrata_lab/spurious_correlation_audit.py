"""Spurious regression and cointegration auditor for integrated diachronic series.

Raw historical frequency curves share secular trends (print expansion, literacy shifts,
corpus composition drift). Regressing two integrated I(1) series in levels can yield
R^2 > 0.7 even when year-to-year innovations are completely independent. This module
separates level correlation from stationary first-difference innovation correlation and
runs a two-step Engle-Granger Augmented Dickey-Fuller residual stationarity check.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np


@dataclass
class SpuriousRegressionReport:
    n_common: int
    levels_corr_r: float
    levels_r2: float
    diff_corr_r: float
    diff_p_value: float
    engle_granger_adf_t: float
    residual_durbin_watson: float
    spurious_risk_flag: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_common": int(self.n_common),
            "levels_corr_r": round(self.levels_corr_r, 4),
            "levels_r2": round(self.levels_r2, 4),
            "diff_corr_r": round(self.diff_corr_r, 4),
            "diff_p_value": float(self.diff_p_value),
            "engle_granger_adf_t": round(self.engle_granger_adf_t, 4),
            "residual_durbin_watson": round(self.residual_durbin_watson, 4),
            "spurious_risk_flag": bool(self.spurious_risk_flag),
        }


def _pearson_and_p(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from math import erfc, sqrt

    n = len(x)
    if n < 4 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0, 1.0
    r = float(np.corrcoef(x, y)[0, 1])
    t_stat = abs(r) * sqrt(max(n - 2, 1) / max(1.0 - r * r, 1e-12))
    p = float(erfc(t_stat / sqrt(2.0)))
    return r, p


def audit_spurious_pair(
    years: Sequence[int],
    ppm_a: Sequence[float],
    ppm_b: Sequence[float],
    mask_a: Sequence[bool] | None = None,
    mask_b: Sequence[bool] | None = None,
) -> SpuriousRegressionReport:
    """Tests whether correlation between `ppm_a` and `ppm_b` survives first-differencing."""
    yr = np.asarray(years, dtype=int)
    xa = np.asarray(ppm_a, dtype=float)
    xb = np.asarray(ppm_b, dtype=float)
    valid = np.isfinite(xa) & np.isfinite(xb)
    if mask_a is not None:
        valid &= np.asarray(mask_a, dtype=bool)
    if mask_b is not None:
        valid &= np.asarray(mask_b, dtype=bool)

    idx = np.where(valid)[0]
    order = idx[np.argsort(yr[idx])]
    yr_v = yr[order]
    va = np.log1p(np.maximum(xa[order], 0.0))
    vb = np.log1p(np.maximum(xb[order], 0.0))
    n = len(yr_v)
    if n < 10:
        return SpuriousRegressionReport(n, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, False)

    r_lvl, _ = _pearson_and_p(va, vb)

    # First-differences strictly across consecutive calendar years
    diffs_a = []
    diffs_b = []
    for i in range(1, n):
        if yr_v[i] - yr_v[i - 1] == 1:
            diffs_a.append(va[i] - va[i - 1])
            diffs_b.append(vb[i] - vb[i - 1])
    da = np.asarray(diffs_a, dtype=float)
    db = np.asarray(diffs_b, dtype=float)
    r_diff, p_diff = _pearson_and_p(da, db)

    # Engle-Granger cointegration check: OLS va ~ c + b * vb, then ADF(1) on residual e_t
    X_eg = np.column_stack([np.ones(n), vb])
    beta_eg, _, _, _ = np.linalg.lstsq(X_eg, va, rcond=None)
    resid = va - X_eg @ beta_eg
    r_diff_res = np.diff(resid)
    dw_num = float(np.sum(r_diff_res**2))
    dw_den = max(float(np.sum(resid**2)), 1e-12)
    dw = dw_num / dw_den

    # ADF(1): d_resid_t = gamma * resid_{t-1} + phi * d_resid_{t-1} + err
    adf_t = 0.0
    if len(r_diff_res) >= 6:
        y_adf = r_diff_res[1:]
        x_lag = resid[1:-1]
        x_d1 = r_diff_res[:-1]
        Z = np.column_stack([x_lag, x_d1])
        coef, _, _, _ = np.linalg.lstsq(Z, y_adf, rcond=None)
        e_adf = y_adf - Z @ coef
        sigma2 = float(np.sum(e_adf**2) / max(len(y_adf) - 2, 1))
        cov_z = sigma2 * np.linalg.pinv(Z.T @ Z)
        se_gamma = float(np.sqrt(max(cov_z[0, 0], 1e-12)))
        adf_t = float(coef[0] / se_gamma)

    # Granger-Newbold rule (R^2 > DW with weak first-diff innovation agreement) or non-cointegrated I(1) levels
    granger_newbold = (r_lvl * r_lvl >= 0.45) and (r_lvl * r_lvl > dw) and (abs(r_diff) < 0.40)
    non_cointegrated = (r_lvl * r_lvl >= 0.45) and (abs(r_diff) < 0.20 or p_diff > 0.05) and (adf_t > -3.0)
    spurious = granger_newbold or non_cointegrated
    return SpuriousRegressionReport(
        n_common=n,
        levels_corr_r=r_lvl,
        levels_r2=r_lvl * r_lvl,
        diff_corr_r=r_diff,
        diff_p_value=p_diff,
        engle_granger_adf_t=adf_t,
        residual_durbin_watson=dw,
        spurious_risk_flag=bool(spurious),
    )
