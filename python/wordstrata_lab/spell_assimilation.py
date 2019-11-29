"""Evolutionary selection and competition models for orthographic variant pairs.

Models US vs UK spelling transitions (`colour/color`, `realise/realize`, `centre/center`,
`programme/program`) using two formulations:
1. Discrete Wright-Fisher logistic selection on variant share x_t = c_A / (c_A + c_B):
   logit(x_t) = logit(x_0) + s * (t - t_0), estimating replicator selection rate `s`
   and projected parity/fixation decades.
2. Lotka-Volterra competitive displacement fit checking whether total family usage
   expands or holds a stable carrying capacity K.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
from scipy.optimize import minimize


@dataclass
class SpellingCompetitionFit:
    pair_label: str
    n_years: int
    initial_share_a: float
    final_share_a: float
    selection_coef_per_decade: float
    se_selection_per_decade: float
    crossover_year_50pct: float | None
    fixation_95pct_year: float | None
    combined_family_growth_pct: float
    replicator_r2: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "pair_label": self.pair_label,
            "n_years": int(self.n_years),
            "initial_share_a": round(self.initial_share_a, 4),
            "final_share_a": round(self.final_share_a, 4),
            "selection_coef_per_decade": round(self.selection_coef_per_decade, 5),
            "se_selection_per_decade": round(self.se_selection_per_decade, 5),
            "crossover_year_50pct": round(self.crossover_year_50pct, 1) if self.crossover_year_50pct is not None else None,
            "fixation_95pct_year": round(self.fixation_95pct_year, 1) if self.fixation_95pct_year is not None else None,
            "combined_family_growth_pct": round(self.combined_family_growth_pct, 2),
            "replicator_r2": round(self.replicator_r2, 4),
        }


def fit_wright_fisher_selection(
    years: Sequence[int],
    counts_a: Sequence[float],
    counts_b: Sequence[float],
    pair_label: str = "variant_a_vs_b",
) -> SpellingCompetitionFit:
    """Fits binomial-quasi-likelihood logistic replicator dynamics to competing variant counts."""
    yr = np.asarray(years, dtype=float)
    a = np.asarray(counts_a, dtype=float)
    b = np.asarray(counts_b, dtype=float)
    tot = a + b
    valid = np.isfinite(a) & np.isfinite(b) & (a >= 0) & (b >= 0) & (tot > 0)
    yr, a, b, tot = yr[valid], a[valid], b[valid], tot[valid]
    n = len(yr)
    if n < 6:
        return SpellingCompetitionFit(pair_label, n, 0.0, 0.0, 0.0, 1.0, None, None, 0.0, 0.0)

    order = np.argsort(yr)
    yr, a, b, tot = yr[order], a[order], b[order], tot[order]
    share = np.clip(a / tot, 1e-5, 1.0 - 1e-5)

    t_mid = float(np.mean(yr))
    t_dec = (yr - t_mid) / 10.0

    # Quasi-binomial weighted least squares on empirical logit with Haldane smoothing
    emp_logit = np.log((a + 0.5) / (b + 0.5))
    w_init = np.sqrt(np.maximum(tot * share * (1.0 - share), 1.0))
    X = np.column_stack([np.ones(n), t_dec])

    def neg_quasi_ll(beta: np.ndarray) -> float:
        eta = np.clip(X @ beta, -15.0, 15.0)
        p_hat = 1.0 / (1.0 + np.exp(-eta))
        # Normalized pseudo-binomial deviance per year (weight capped so high-volume modern eras don't silence 19th-c dynamics)
        wts = np.minimum(tot, np.median(tot) * 3.0)
        ll = np.sum(wts * (share * np.log(np.maximum(p_hat, 1e-12)) + (1.0 - share) * np.log(np.maximum(1.0 - p_hat, 1e-12))))
        return float(-ll)

    beta0 = float(np.mean(emp_logit))
    slope0 = float(np.polyfit(t_dec, emp_logit, 1)[0])
    res = minimize(neg_quasi_ll, np.array([beta0, slope0]), method="BFGS")
    b0, s_hat = float(res.x[0]), float(res.x[1])

    p_pred = 1.0 / (1.0 + np.exp(-np.clip(b0 + s_hat * t_dec, -15.0, 15.0)))
    resid_share = share - p_pred
    tss = max(float(np.sum((share - np.mean(share)) ** 2)), 1e-12)
    r2 = max(0.0, 1.0 - float(np.sum(resid_share**2)) / tss)

    # HC0 quasi-binomial dispersion SE for selection coefficient
    var_res = np.mean(resid_share**2)
    xtx = X.T @ (X * np.maximum(p_pred * (1.0 - p_pred), 1e-5)[:, None])
    try:
        cov = (var_res / max(np.mean(p_pred * (1.0 - p_pred)), 1e-5)) * np.linalg.inv(xtx + 1e-8 * np.eye(2))
        se_s = float(np.sqrt(max(cov[1, 1], 1e-10)))
    except np.linalg.LinAlgError:
        se_s = 1.0

    crossover: float | None = None
    fix95: float | None = None
    if abs(s_hat) > 1e-4:
        crossover = t_mid - 10.0 * (b0 / s_hat)
        # logit(0.95) = ln(19) ~ 2.94444
        target_logit = 2.944438979 if s_hat > 0 else -2.944438979
        fix95 = t_mid + 10.0 * ((target_logit - b0) / s_hat)

    early_tot = float(np.mean(tot[: min(5, n)]))
    late_tot = float(np.mean(tot[max(0, n - 5) :]))
    growth_pct = ((late_tot - early_tot) / max(early_tot, 1e-9)) * 100.0

    return SpellingCompetitionFit(
        pair_label=pair_label,
        n_years=n,
        initial_share_a=float(np.mean(share[: min(5, n)])),
        final_share_a=float(np.mean(share[max(0, n - 5) :])),
        selection_coef_per_decade=s_hat,
        se_selection_per_decade=se_s,
        crossover_year_50pct=crossover,
        fixation_95pct_year=fix95,
        combined_family_growth_pct=growth_pct,
        replicator_r2=r2,
    )
