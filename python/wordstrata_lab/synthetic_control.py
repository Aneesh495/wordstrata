"""Abadie-Diamond-Hainmueller Synthetic Control estimator for lexical shock evaluation.

Given a treated word exposed to a historical shock at year `t_event` and a pool of
untreated control words from the same corpus/stratum, constructs a non-negative convex
donor combination (`sum w_j = 1, w_j >= 0`) matching the treated pre-event trajectory,
then quantifies post-event divergence and post/pre RMSPE ratio against placebo donors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from scipy.optimize import minimize


@dataclass
class SyntheticControlResult:
    treated_label: str
    event_year: int
    n_pre_years: int
    n_post_years: int
    donor_weights: Dict[str, float]
    pre_rmspe: float
    post_rmspe: float
    post_to_pre_rmspe_ratio: float
    mean_post_treatment_gap: float
    placebo_rank_p_value: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "treated_label": self.treated_label,
            "event_year": int(self.event_year),
            "n_pre_years": int(self.n_pre_years),
            "n_post_years": int(self.n_post_years),
            "top_donor_weights": {
                k: round(v, 4)
                for k, v in sorted(self.donor_weights.items(), key=lambda kv: kv[1], reverse=True)
                if v >= 0.01
            },
            "pre_rmspe": round(self.pre_rmspe, 5),
            "post_rmspe": round(self.post_rmspe, 5),
            "post_to_pre_rmspe_ratio": round(self.post_to_pre_rmspe_ratio, 3),
            "mean_post_treatment_gap": round(self.mean_post_treatment_gap, 5),
            "placebo_rank_p_value": round(self.placebo_rank_p_value, 4),
        }


def _solve_simplex_weights(Y_pre_donors: np.ndarray, y_pre_treated: np.ndarray) -> np.ndarray:
    """Solves min_w || Y_pre_donors @ w - y_pre_treated ||^2 + 1e-4 ||w||^2 s.t. simplex."""
    j = Y_pre_donors.shape[1]
    if j == 0:
        return np.zeros(0, dtype=float)
    w0 = np.full(j, 1.0 / j, dtype=float)

    def obj(w: np.ndarray) -> float:
        diff = Y_pre_donors @ w - y_pre_treated
        return float(np.dot(diff, diff) + 1e-4 * np.dot(w, w))

    cons = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}
    bounds = [(0.0, 1.0)] * j
    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 250})
    w_hat = np.maximum(res.x, 0.0)
    s = float(np.sum(w_hat))
    return w_hat / s if s > 1e-12 else w0


def fit_synthetic_control(
    years: Sequence[int],
    treated_series: Sequence[float],
    donor_matrix: np.ndarray,  # shape (T, J)
    donor_labels: Sequence[str],
    event_year: int,
    treated_label: str = "target",
    run_placebo: bool = True,
) -> SyntheticControlResult:
    """Fits convex donor weights on `years < event_year` and evaluates post-event gap & placebo rank."""
    yr = np.asarray(years, dtype=int)
    y1 = np.asarray(treated_series, dtype=float)
    D = np.asarray(donor_matrix, dtype=float)
    order = np.argsort(yr)
    yr, y1, D = yr[order], y1[order], D[order]

    pre = yr < event_year
    post = yr >= event_year
    n_pre = int(np.sum(pre))
    n_post = int(np.sum(post))
    j = D.shape[1]
    if n_pre < 4 or n_post < 2 or j < 2:
        return SyntheticControlResult(treated_label, event_year, n_pre, n_post, {}, 0.0, 0.0, 1.0, 0.0, 1.0)

    w_hat = _solve_simplex_weights(D[pre], y1[pre])
    y_synth = D @ w_hat
    gaps = y1 - y_synth

    pre_rmspe = float(np.sqrt(np.mean(gaps[pre] ** 2)))
    post_rmspe = float(np.sqrt(np.mean(gaps[post] ** 2)))
    ratio = post_rmspe / max(pre_rmspe, 1e-6)
    mean_gap = float(np.mean(gaps[post]))

    # In-space placebo permutation p-value across each donor treated hypothetically
    p_rank = 1.0
    if run_placebo:
        ratios = [ratio]
        for idx in range(j):
            other_cols = [c for c in range(j) if c != idx]
            y_p = D[:, idx]
            D_p = D[:, other_cols]
            wp = _solve_simplex_weights(D_p[pre], y_p[pre])
            gp = y_p - (D_p @ wp)
            pr = float(np.sqrt(np.mean(gp[pre] ** 2)))
            po = float(np.sqrt(np.mean(gp[post] ** 2)))
            ratios.append(po / max(pr, 1e-6))
        exceed = sum(1 for r in ratios if r >= ratio)
        p_rank = exceed / float(len(ratios))

    weight_map = {str(lbl): float(w) for lbl, w in zip(donor_labels, w_hat)}
    return SyntheticControlResult(
        treated_label=treated_label,
        event_year=event_year,
        n_pre_years=n_pre,
        n_post_years=n_post,
        donor_weights=weight_map,
        pre_rmspe=pre_rmspe,
        post_rmspe=post_rmspe,
        post_to_pre_rmspe_ratio=ratio,
        mean_post_treatment_gap=mean_gap,
        placebo_rank_p_value=p_rank,
    )
