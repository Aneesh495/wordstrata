"""Multi-corpus VAR(p), Orthogonalized IRF, FEVD, and Diebold-Yilmaz spillover network.

Quantifies directional diffusion across multiple print and scholarly corpora simultaneously
(e.g. US Books, British Books, Fiction, OpenAlex scholarly abstracts) on stationary
year-to-year log-rate innovations without assuming contemporaneous independence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class SpilloverTableResult:
    corpus_names: List[str]
    horizon_h: int
    lag_p: int
    fevd_matrix: np.ndarray  # rows sum to 1.0: fevd[i, j] = share of i's H-step forecast error variance from j
    to_others_pct: Dict[str, float]
    from_others_pct: Dict[str, float]
    net_transmitter_pct: Dict[str, float]
    total_spillover_index_pct: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "corpus_names": self.corpus_names,
            "horizon_h": int(self.horizon_h),
            "lag_p": int(self.lag_p),
            "to_others_pct": {k: round(v, 2) for k, v in self.to_others_pct.items()},
            "from_others_pct": {k: round(v, 2) for k, v in self.from_others_pct.items()},
            "net_transmitter_pct": {k: round(v, 2) for k, v in self.net_transmitter_pct.items()},
            "total_spillover_index_pct": round(self.total_spillover_index_pct, 2),
        }


def fit_var_spillover_network(
    corpus_names: Sequence[str],
    diff_log_matrix: np.ndarray,  # shape (T, K) stationary differenced log-rates
    lag_p: int = 2,
    horizon_h: int = 8,
    ridge: float = 1e-4,
) -> SpilloverTableResult:
    """Fits K-variable VAR(p) by ridge OLS and computes Generalized FEVD (Pesaran-Shin)."""
    Y = np.asarray(diff_log_matrix, dtype=float)
    T, K = Y.shape
    names = list(corpus_names)
    if T <= lag_p + 5 or K < 2:
        eye = np.eye(K, dtype=float)
        return SpilloverTableResult(names, horizon_h, lag_p, eye, {}, {}, {}, 0.0)

    # Demean columns cleanly
    Yc = Y - np.mean(Y, axis=0, keepdims=True)
    rows = T - lag_p
    target = Yc[lag_p:]
    lag_blocks = [Yc[lag_p - l : T - l] for l in range(1, lag_p + 1)]
    Z = np.hstack(lag_blocks)  # (rows, K * lag_p)

    # Solve B = (Z'Z + ridge*I)^(-1) Z' target -> shape (K * p, K)
    reg = ridge * np.eye(Z.shape[1], dtype=float)
    B = np.linalg.solve(Z.T @ Z + reg, Z.T @ target)
    resid = target - Z @ B
    dof = max(rows - Z.shape[1], 1)
    Sigma = (resid.T @ resid) / float(dof) + 1e-8 * np.eye(K)

    # Extract lag matrices A_1..A_p (each K x K: A_l = B[(l-1)*K : l*K, :].T)
    A_mats = [B[(l * K) : ((l + 1) * K), :].T for l in range(lag_p)]

    # Compute VMA(infinity) coefficient matrices Phi_0 = I, Phi_h = sum_{l=1..min(h,p)} A_l @ Phi_{h-l}
    Phi: List[np.ndarray] = [np.eye(K, dtype=float)]
    for h in range(1, horizon_h):
        acc = np.zeros((K, K), dtype=float)
        for l in range(1, min(h, lag_p) + 1):
            acc += A_mats[l - 1] @ Phi[h - l]
        Phi.append(acc)

    # Generalized Pesaran-Shin FEVD (order-invariant across corpus ordering)
    sig_diag = np.maximum(np.diag(Sigma), 1e-12)
    fevd_raw = np.zeros((K, K), dtype=float)
    for i in range(K):
        denom = 0.0
        for h in range(horizon_h):
            ei_phi = Phi[h][i, :]
            denom += float(ei_phi @ Sigma @ ei_phi)
        denom = max(denom, 1e-12)
        for j in range(K):
            num = 0.0
            for h in range(horizon_h):
                cov_col = Phi[h][i, :] @ Sigma[:, j]
                num += float(cov_col * cov_col) / sig_diag[j]
            fevd_raw[i, j] = num / denom

    # Row-normalize so FEVD[i, :] sums cleanly to 1.0
    row_sums = np.maximum(np.sum(fevd_raw, axis=1, keepdims=True), 1e-12)
    fevd = fevd_raw / row_sums

    to_oth: Dict[str, float] = {}
    from_oth: Dict[str, float] = {}
    net_tr: Dict[str, float] = {}
    off_diag_sum = 0.0
    for idx, nm in enumerate(names):
        from_val = (float(np.sum(fevd[idx, :])) - float(fevd[idx, idx])) * 100.0
        to_val = (float(np.sum(fevd[:, idx])) - float(fevd[idx, idx])) * 100.0
        from_oth[nm] = from_val
        to_oth[nm] = to_val
        net_tr[nm] = to_val - from_val
        off_diag_sum += from_val

    tot_spill = off_diag_sum / float(K)
    return SpilloverTableResult(
        corpus_names=names,
        horizon_h=horizon_h,
        lag_p=lag_p,
        fevd_matrix=fevd,
        to_others_pct=to_oth,
        from_others_pct=from_oth,
        net_transmitter_pct=net_tr,
        total_spillover_index_pct=tot_spill,
    )
