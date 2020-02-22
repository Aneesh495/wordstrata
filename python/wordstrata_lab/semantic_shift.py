"""Law of semantic conformity vs word frequency & contextual dispersion diagnostics.

Tests Hamilton, Leskovec, & Jurafsky (2016) empirical predictions:
- Law of Conformity: higher-frequency common terms drift slower than rare polysemous words.
- Prototypicality & contextual breadth across reference genres (`Brown` genres or `OpenAlex` eras).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class ConformityRegressionResult:
    n_words: int
    frequency_elasticity_beta: float
    se_beta: float
    p_value: float
    pearson_r_logfreq_vs_drift: float
    r_squared: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_words": int(self.n_words),
            "frequency_elasticity_beta": round(self.frequency_elasticity_beta, 5),
            "se_beta": round(self.se_beta, 5),
            "p_value": float(self.p_value),
            "pearson_r_logfreq_vs_drift": round(self.pearson_r_logfreq_vs_drift, 4),
            "r_squared": round(self.r_squared, 4),
        }


def fit_law_of_conformity(
    mean_ppm_by_word: Sequence[float],
    cosine_drift_by_word: Sequence[float],
) -> ConformityRegressionResult:
    """Fits log(drift) ~ alpha + beta * log(freq_ppm) testing negative frequency elasticity."""
    from math import erfc, sqrt

    freq = np.asarray(mean_ppm_by_word, dtype=float)
    drift = np.asarray(cosine_drift_by_word, dtype=float)
    valid = np.isfinite(freq) & np.isfinite(drift) & (freq > 0.0) & (drift > 1e-6)
    freq, drift = freq[valid], drift[valid]
    n = len(freq)
    if n < 5:
        return ConformityRegressionResult(n, 0.0, 1.0, 1.0, 0.0, 0.0)

    x = np.log(freq)
    y = np.log(drift)
    X = np.column_stack([np.ones(n), x])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    tss = max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)
    rss = float(np.sum(resid**2))
    r2 = max(0.0, 1.0 - rss / tss)
    r = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 1e-12 and np.std(y) > 1e-12 else 0.0

    # HC1 heteroskedasticity-consistent SE
    s = (X * resid[:, None])
    bread_inv = np.linalg.pinv(X.T @ X)
    hc1 = (n / max(n - 2, 1)) * (bread_inv @ (s.T @ s) @ bread_inv)
    se_b1 = float(np.sqrt(max(hc1[1, 1], 1e-12)))
    p_val = float(erfc(abs(float(beta[1]) / se_b1) / sqrt(2.0)))

    return ConformityRegressionResult(
        n_words=n,
        frequency_elasticity_beta=float(beta[1]),
        se_beta=se_b1,
        p_value=p_val,
        pearson_r_logfreq_vs_drift=r,
        r_squared=r2,
    )


def compute_genre_dispersion_dp(genre_counts: Sequence[float], genre_sizes: Sequence[float]) -> float:
    """Computes Gries (2008) normalized Deviation of Proportions (DP_norm in [0, 1]):
    0 = maximally evenly dispersed across genres, 1 = strictly concentrated in one genre."""
    v = np.maximum(np.asarray(genre_counts, dtype=float), 0.0)
    s = np.maximum(np.asarray(genre_sizes, dtype=float), 0.0)
    tot_v = float(np.sum(v))
    tot_s = float(np.sum(s))
    if tot_v <= 0.0 or tot_s <= 0.0 or len(v) < 2:
        return 0.0

    obs_shares = v / tot_v
    exp_shares = s / tot_s
    dp = 0.5 * float(np.sum(np.abs(obs_shares - exp_shares)))
    min_exp = float(np.min(exp_shares))
    return float(np.clip(dp / max(1.0 - min_exp, 1e-9), 0.0, 1.0))
