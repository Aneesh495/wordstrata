"""DerSimonian-Laird random-effects meta-analysis, I^2 heterogeneity, and Egger's test.

Synthesizes effect estimates (log-rate slopes or regional log-odds gaps) across distinct
lexical items, decades, or disjoint corpora without conflating within-series precision
with between-item heterogeneity tau^2.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erfc, sqrt
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class MetaAnalysisResult:
    k_studies: int
    fixed_effect_estimate: float
    fixed_se: float
    random_effect_estimate: float
    random_se: float
    random_ci95_low: float
    random_ci95_high: float
    tau2_dersimonian_laird: float
    cochran_q: float
    q_p_value: float
    i_squared_pct: float
    egger_intercept: float
    egger_p_value: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "k_studies": int(self.k_studies),
            "fixed_effect_estimate": round(self.fixed_effect_estimate, 5),
            "fixed_se": round(self.fixed_se, 5),
            "random_effect_estimate": round(self.random_effect_estimate, 5),
            "random_se": round(self.random_se, 5),
            "random_ci95": [round(self.random_ci95_low, 5), round(self.random_ci95_high, 5)],
            "tau2_dersimonian_laird": round(self.tau2_dersimonian_laird, 6),
            "cochran_q": round(self.cochran_q, 4),
            "q_p_value": float(self.q_p_value),
            "i_squared_pct": round(self.i_squared_pct, 2),
            "egger_intercept": round(self.egger_intercept, 4),
            "egger_p_value": float(self.egger_p_value),
        }


def run_random_effects_meta_analysis(
    effects: Sequence[float],
    standard_errors: Sequence[float],
) -> MetaAnalysisResult:
    """Computes DerSimonian-Laird random-effects synthesis and Egger asymmetry check."""
    from scipy.stats import chi2

    y = np.asarray(effects, dtype=float)
    raw_se = np.asarray(standard_errors, dtype=float)
    if y.ndim != 1 or raw_se.ndim != 1 or y.shape != raw_se.shape:
        raise ValueError("meta-analysis requires one standard error per effect")
    # Filter invalid studies before flooring the valid, nonnegative errors.
    # Otherwise np.maximum promotes a negative input to maximal precision.
    valid = np.isfinite(y) & np.isfinite(raw_se) & (raw_se >= 0)
    y, se = y[valid], np.maximum(raw_se[valid], 1e-6)
    k = len(y)
    if k < 2:
        val = float(y[0]) if k == 1 else 0.0
        s0 = float(se[0]) if k == 1 else 1.0
        return MetaAnalysisResult(k, val, s0, val, s0, val - 1.96 * s0, val + 1.96 * s0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)

    w_fe = 1.0 / (se * se)
    sum_w = float(np.sum(w_fe))
    mu_fe = float(np.sum(w_fe * y) / sum_w)
    se_fe = float(sqrt(1.0 / sum_w))

    q_stat = float(np.sum(w_fe * ((y - mu_fe) ** 2)))
    df = k - 1
    q_p = float(1.0 - chi2.cdf(q_stat, df))
    i2 = max(0.0, ((q_stat - df) / max(q_stat, 1e-12)) * 100.0) if q_stat > df else 0.0

    # DerSimonian-Laird moment estimator of between-study variance tau^2
    c_denom = sum_w - float(np.sum(w_fe * w_fe)) / sum_w
    tau2 = max(0.0, (q_stat - df) / max(c_denom, 1e-12))

    w_re = 1.0 / (se * se + tau2)
    sum_wre = float(np.sum(w_re))
    mu_re = float(np.sum(w_re * y) / sum_wre)
    se_re = float(sqrt(1.0 / sum_wre))

    # Egger's regression: standardized effect y_i / se_i ~ alpha + beta * (1 / se_i)
    egger_int = 0.0
    egger_p = 1.0
    if k >= 3:
        prec = 1.0 / se
        z_eff = y / se
        X = np.column_stack([np.ones(k), prec])
        beta_e, _, _, _ = np.linalg.lstsq(X, z_eff, rcond=None)
        res_e = z_eff - X @ beta_e
        sigma2_e = float(np.sum(res_e**2) / max(k - 2, 1))
        cov_e = sigma2_e * np.linalg.pinv(X.T @ X)
        se_int = float(sqrt(max(cov_e[0, 0], 1e-12)))
        egger_int = float(beta_e[0])
        egger_p = float(erfc(abs(egger_int / se_int) / sqrt(2.0)))

    return MetaAnalysisResult(
        k_studies=k,
        fixed_effect_estimate=mu_fe,
        fixed_se=se_fe,
        random_effect_estimate=mu_re,
        random_se=se_re,
        random_ci95_low=mu_re - 1.95996 * se_re,
        random_ci95_high=mu_re + 1.95996 * se_re,
        tau2_dersimonian_laird=tau2,
        cochran_q=q_stat,
        q_p_value=q_p,
        i_squared_pct=i2,
        egger_intercept=egger_int,
        egger_p_value=egger_p,
    )


def leave_one_out_sensitivity(effects: Sequence[float], standard_errors: Sequence[float], labels: Sequence[str]) -> List[Dict[str, object]]:
    """Checks sensitivity of pooled random-effects estimate to leaving out any single stratum."""
    out: List[Dict[str, object]] = []
    for idx in range(len(effects)):
        sub_e = [effects[j] for j in range(len(effects)) if j != idx]
        sub_s = [standard_errors[j] for j in range(len(effects)) if j != idx]
        res = run_random_effects_meta_analysis(sub_e, sub_s)
        out.append(
            {
                "omitted": labels[idx] if idx < len(labels) else f"item_{idx}",
                "pooled_estimate": round(res.random_effect_estimate, 5),
                "i_squared_pct": round(res.i_squared_pct, 2),
            }
        )
    return out
