"""NMF topic extraction and Monroe-Colaresi-Quinn informative Dirichlet log-odds.

Identifies partisan, genre, or temporal-era distinctive words without raw ratio collapse
using Bayesian Dirichlet-Multinomial weighted log-odds with informative background priors,
plus multiplicative-update Non-negative Matrix Factorization (NMF) across era-term matrices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class LogOddsTermScore:
    term: str
    count_a: float
    count_b: float
    log_odds_ratio: float
    z_score: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "term": self.term,
            "count_a": float(self.count_a),
            "count_b": float(self.count_b),
            "log_odds_ratio": round(self.log_odds_ratio, 5),
            "z_score": round(self.z_score, 4),
        }


def compute_dirichlet_log_odds(
    vocab: Sequence[str],
    counts_a: Sequence[float],
    counts_b: Sequence[float],
    prior_alpha: Sequence[float] | None = None,
    top_k: int = 12,
) -> Dict[str, List[Dict[str, object]]]:
    """Implements Monroe, Colaresi, & Quinn (2008) Fighting Words informative Dirichlet log-odds."""
    v = len(vocab)
    ya = np.maximum(np.asarray(counts_a, dtype=float), 0.0)
    yb = np.maximum(np.asarray(counts_b, dtype=float), 0.0)
    if v == 0:
        return {"enriched_a": [], "enriched_b": []}

    if prior_alpha is not None:
        alpha = np.maximum(np.asarray(prior_alpha, dtype=float), 1e-3)
    else:
        # Empirical Bayes informative prior anchored to pooled counts
        pooled = ya + yb
        alpha = np.maximum(0.25 * pooled, 1.0)

    alpha0 = float(np.sum(alpha))
    na = float(np.sum(ya))
    nb = float(np.sum(yb))

    rows: List[LogOddsTermScore] = []
    for i in range(v):
        num_a = ya[i] + alpha[i]
        den_a = max(na + alpha0 - num_a, 1e-6)
        num_b = yb[i] + alpha[i]
        den_b = max(nb + alpha0 - num_b, 1e-6)
        delta = float(np.log(num_a / den_a) - np.log(num_b / den_b))
        var_delta = 1.0 / max(num_a, 1e-6) + 1.0 / max(num_b, 1e-6)
        z = delta / float(np.sqrt(var_delta))
        rows.append(
            LogOddsTermScore(
                term=str(vocab[i]),
                count_a=float(ya[i]),
                count_b=float(yb[i]),
                log_odds_ratio=delta,
                z_score=z,
            )
        )

    rows_desc = sorted(rows, key=lambda r: r.z_score, reverse=True)
    rows_asc = sorted(rows, key=lambda r: r.z_score)
    return {
        "enriched_a": [r.to_dict() for r in rows_desc[:top_k]],
        "enriched_b": [r.to_dict() for r in rows_asc[:top_k]],
    }


def fit_nmf_multiplicative(
    matrix_v: np.ndarray,
    n_topics: int = 3,
    max_iter: int = 120,
    seed: int = 42,
) -> Dict[str, object]:
    """Fits V ~ W @ H with Lee & Seung multiplicative KL/Frobenius updates (`V >= 0`)."""
    V = np.maximum(np.asarray(matrix_v, dtype=float), 0.0)
    m, n = V.shape
    k = max(1, min(n_topics, m, n))
    rng = np.random.default_rng(seed)

    scale = np.sqrt(max(float(np.mean(V)), 1e-6) / float(k))
    W = np.maximum(rng.uniform(0.1, 1.0, size=(m, k)) * scale, 1e-6)
    H = np.maximum(rng.uniform(0.1, 1.0, size=(k, n)) * scale, 1e-6)

    v_norm = max(float(np.linalg.norm(V)), 1e-12)
    rel_err = 1.0
    for _ in range(max_iter):
        # Update H
        num_h = W.T @ V
        den_h = np.maximum((W.T @ W) @ H, 1e-12)
        H *= num_h / den_h
        # Update W
        num_w = V @ H.T
        den_w = np.maximum(W @ (H @ H.T), 1e-12)
        W *= num_w / den_w

    recon = W @ H
    rel_err = float(np.linalg.norm(V - recon) / v_norm)
    # Normalize columns of W (topic distributions)
    col_sums = np.maximum(np.sum(W, axis=0, keepdims=True), 1e-12)
    W_norm = W / col_sums
    H_scaled = H * col_sums.T
    return {
        "W": W_norm,
        "H": H_scaled,
        "relative_frobenius_error": round(rel_err, 5),
        "explained_variance_r2": round(max(0.0, 1.0 - rel_err * rel_err), 5),
        "n_topics": int(k),
    }
