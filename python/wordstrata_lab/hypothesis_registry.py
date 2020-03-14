"""Multiple-testing control suite: Holm-Bonferroni FWER, BY-FDR, Storey pi0, and HMP.

Provides conservative family-wise error rate and arbitrary-dependence FDR procedures
complementing standard Benjamini-Hochberg q-values when tests share correlated corpora
or overlapping lexical series.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm adjusted p-values controlling Family-Wise Error Rate (FWER)."""
    p = np.clip(np.asarray(p_values, dtype=float), 0.0, 1.0)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        cand = min(1.0, float(p[idx]) * float(m - rank))
        running_max = max(running_max, cand)
        adj[idx] = running_max
    return [float(x) for x in adj]


def benjamini_yekutieli_qvalues(p_values: Sequence[float]) -> List[float]:
    """BY step-up q-values valid under arbitrary positive or negative correlation."""
    p = np.clip(np.asarray(p_values, dtype=float), 0.0, 1.0)
    m = len(p)
    if m == 0:
        return []
    c_m = sum(1.0 / float(i) for i in range(1, m + 1))
    order = np.argsort(p)
    q = np.empty(m, dtype=float)
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        idx = order[rev_rank]
        cand = min(1.0, float(p[idx]) * (m * c_m) / float(rev_rank + 1))
        running_min = min(running_min, cand)
        q[idx] = running_min
    return [float(x) for x in q]


def storey_pi0_and_qvalues(p_values: Sequence[float], lam: float = 0.5) -> Dict[str, object]:
    """Computes Storey adaptive null-proportion pi0_hat and BH-Storey q-values."""
    p = np.clip(np.asarray(p_values, dtype=float), 0.0, 1.0)
    m = len(p)
    if m == 0:
        return {"pi0_hat": 1.0, "q_values": []}

    pi0 = min(1.0, max(0.05, float(np.mean(p > lam)) / max(1.0 - lam, 1e-6)))
    order = np.argsort(p)
    q = np.empty(m, dtype=float)
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        idx = order[rev_rank]
        cand = min(1.0, (pi0 * m * float(p[idx])) / float(rev_rank + 1))
        running_min = min(running_min, cand)
        q[idx] = running_min
    return {"pi0_hat": round(pi0, 4), "q_values": [float(x) for x in q]}


def harmonic_mean_pvalue(p_values: Sequence[float], weights: Sequence[float] | None = None) -> float:
    """Computes Wilson (2019) Harmonic Mean P-Value robust to arbitrary dependence."""
    p = np.clip(np.asarray(p_values, dtype=float), 1e-300, 1.0)
    m = len(p)
    if m == 0:
        return 1.0
    if weights is None:
        w = np.full(m, 1.0 / float(m), dtype=float)
    else:
        w = np.maximum(np.asarray(weights, dtype=float), 0.0)
        w = w / max(float(np.sum(w)), 1e-12)
    hmp = float(np.sum(w)) / float(np.sum(w / p))
    return float(min(1.0, hmp))
