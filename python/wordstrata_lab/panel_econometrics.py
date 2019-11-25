"""Cross-corpus Two-Way Fixed Effects panel & Oaxaca-Blinder regional decomposition.

Quantifies systematic divergence between US and UK print corpora (or other paired
corpora) across multiple lexical items simultaneously while isolating item-level and
calendar-year shocks from regional regime effects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np


@dataclass
class PanelFixedEffectsResult:
    n_obs: int
    n_entities: int
    n_years: int
    treatment_effect_beta: float
    se_clustered_entity: float
    t_stat: float
    p_value: float
    within_r2: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_obs": int(self.n_obs),
            "n_entities": int(self.n_entities),
            "n_years": int(self.n_years),
            "treatment_effect_beta": round(self.treatment_effect_beta, 5),
            "se_clustered_entity": round(self.se_clustered_entity, 5),
            "t_stat": round(self.t_stat, 4),
            "p_value": float(self.p_value),
            "within_r2": round(self.within_r2, 4),
        }


@dataclass
class OaxacaBlinderResult:
    mean_group_a: float
    mean_group_b: float
    raw_gap_a_minus_b: float
    endowment_component: float
    coefficient_component: float
    unexplained_share: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "mean_group_a": round(self.mean_group_a, 5),
            "mean_group_b": round(self.mean_group_b, 5),
            "raw_gap_a_minus_b": round(self.raw_gap_a_minus_b, 5),
            "endowment_component": round(self.endowment_component, 5),
            "coefficient_component": round(self.coefficient_component, 5),
            "unexplained_share": round(self.unexplained_share, 4),
        }


def fit_twoway_within_fe(
    entity_ids: Sequence[int],
    year_ids: Sequence[int],
    y_outcome: Sequence[float],
    x_treat: Sequence[float],
) -> PanelFixedEffectsResult:
    """Fits two-way fixed effects y_{it} = alpha_i + gamma_t + beta * x_{it} + eps_{it}
    via iterative within-transformation (Frisch-Waugh-Lovell alternating projection)
    and entity-clustered Arellano sandwich variance."""
    ent = np.asarray(entity_ids, dtype=int)
    yr = np.asarray(year_ids, dtype=int)
    y = np.asarray(y_outcome, dtype=float)
    x = np.asarray(x_treat, dtype=float)
    valid = np.isfinite(y) & np.isfinite(x)
    ent, yr, y, x = ent[valid], yr[valid], y[valid], x[valid]
    n = len(y)
    uniq_ent = np.unique(ent)
    uniq_yr = np.unique(yr)
    if n < 8 or len(uniq_ent) < 2 or len(uniq_yr) < 2:
        return PanelFixedEffectsResult(n, len(uniq_ent), len(uniq_yr), 0.0, 1.0, 0.0, 1.0, 0.0)

    ent_map = {int(e): i for i, e in enumerate(uniq_ent)}
    yr_map = {int(t): j for j, t in enumerate(uniq_yr)}
    e_idx = np.array([ent_map[int(e)] for e in ent], dtype=int)
    t_idx = np.array([yr_map[int(t)] for t in yr], dtype=int)

    def twoway_demean(v: np.ndarray, n_iters: int = 20) -> np.ndarray:
        w = v.astype(float).copy()
        for _ in range(n_iters):
            e_sums = np.bincount(e_idx, weights=w, minlength=len(uniq_ent))
            e_cnts = np.maximum(np.bincount(e_idx, minlength=len(uniq_ent)), 1)
            w = w - (e_sums / e_cnts)[e_idx]
            t_sums = np.bincount(t_idx, weights=w, minlength=len(uniq_yr))
            t_cnts = np.maximum(np.bincount(t_idx, minlength=len(uniq_yr)), 1)
            w = w - (t_sums / t_cnts)[t_idx]
        return w

    y_til = twoway_demean(y)
    x_til = twoway_demean(x)
    denom = float(np.dot(x_til, x_til))
    if denom <= 1e-12:
        return PanelFixedEffectsResult(n, len(uniq_ent), len(uniq_yr), 0.0, 1.0, 0.0, 1.0, 0.0)

    beta = float(np.dot(x_til, y_til) / denom)
    resid = y_til - beta * x_til
    tss = max(float(np.dot(y_til, y_til)), 1e-12)
    rss = float(np.dot(resid, resid))
    within_r2 = max(0.0, 1.0 - rss / tss)

    # Entity-clustered sandwich SE: sum_g (x_g' u_g)^2 / (denom^2) * G/(G-1)
    score_g = np.bincount(e_idx, weights=x_til * resid, minlength=len(uniq_ent))
    meat = float(np.sum(score_g * score_g))
    g_count = len(uniq_ent)
    finite_corr = g_count / max(float(g_count - 1), 1.0)
    var_rob = finite_corr * meat / (denom * denom)
    se = float(np.sqrt(max(var_rob, 1e-12)))
    t_stat = beta / se
    from math import erfc, sqrt

    p_val = float(erfc(abs(t_stat) / sqrt(2.0)))
    return PanelFixedEffectsResult(
        n_obs=n,
        n_entities=g_count,
        n_years=len(uniq_yr),
        treatment_effect_beta=beta,
        se_clustered_entity=se,
        t_stat=t_stat,
        p_value=p_val,
        within_r2=within_r2,
    )


def oaxaca_blinder_twofold(
    X_a: np.ndarray,
    y_a: np.ndarray,
    X_b: np.ndarray,
    y_b: np.ndarray,
) -> OaxacaBlinderResult:
    """Runs Neumark pooled-reference Oaxaca-Blinder decomposition of mean outcomes E[y_a] - E[y_b]."""
    Xa = np.column_stack([np.ones(len(y_a)), np.asarray(X_a, dtype=float)])
    Xb = np.column_stack([np.ones(len(y_b)), np.asarray(X_b, dtype=float)])
    ya = np.asarray(y_a, dtype=float)
    yb = np.asarray(y_b, dtype=float)

    ba, _, _, _ = np.linalg.lstsq(Xa, ya, rcond=None)
    bb, _, _, _ = np.linalg.lstsq(Xb, yb, rcond=None)
    X_pool = np.vstack([Xa, Xb])
    y_pool = np.concatenate([ya, yb])
    bp, _, _, _ = np.linalg.lstsq(X_pool, y_pool, rcond=None)

    mean_xa = np.mean(Xa, axis=0)
    mean_xb = np.mean(Xb, axis=0)
    mean_ya = float(np.mean(ya))
    mean_yb = float(np.mean(yb))
    raw_gap = mean_ya - mean_yb

    endowment = float((mean_xa - mean_xb) @ bp)
    coeff_part = float(mean_xa @ (ba - bp) + mean_xb @ (bp - bb))
    unexp_share = abs(coeff_part) / max(abs(endowment) + abs(coeff_part), 1e-12)
    return OaxacaBlinderResult(
        mean_group_a=mean_ya,
        mean_group_b=mean_yb,
        raw_gap_a_minus_b=raw_gap,
        endowment_component=endowment,
        coefficient_component=coeff_part,
        unexplained_share=unexp_share,
    )
