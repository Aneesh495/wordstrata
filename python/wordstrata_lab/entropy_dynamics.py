"""Bandt-Pompe permutation entropy, LZ76 complexity, and regime predictability bounds."""

from __future__ import annotations

from collections import Counter
from math import factorial, log2
from typing import Dict, Sequence

import numpy as np


def permutation_entropy(values: Sequence[float], order_m: int = 3, delay_tau: int = 1) -> float:
    """Computes normalized Bandt-Pompe ordinal permutation entropy in [0.0, 1.0]."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    span = (order_m - 1) * delay_tau
    n = len(x)
    if n <= span or order_m < 2:
        return 0.0

    counts: Counter = Counter()
    for t in range(n - span):
        sub = x[t : t + span + 1 : delay_tau]
        # Deterministic ordinal permutation key (stable tie breaking via index)
        perm = tuple(sorted(range(order_m), key=lambda k: (float(sub[k]), k)))
        counts[perm] += 1

    tot = float(sum(counts.values()))
    h = 0.0
    for c in counts.values():
        p = c / tot
        if p > 0.0:
            h -= p * log2(p)
    h_max = log2(float(factorial(order_m)))
    return float(np.clip(h / max(h_max, 1e-12), 0.0, 1.0))


def lempel_ziv_76_complexity(binary_or_ternary_seq: Sequence[int]) -> float:
    """Computes normalized Lempel-Ziv 1976 phrase complexity of a quantized symbol sequence."""
    s = [str(int(v)) for v in binary_or_ternary_seq]
    n = len(s)
    if n < 2:
        return 0.0
    seen = set()
    w = ""
    c = 0
    for ch in s:
        wc = w + ch
        if wc in seen:
            w = wc
        else:
            seen.add(wc)
            c += 1
            w = ""
    if w:
        c += 1
    alpha_sz = max(len(set(s)), 2)
    denom = float(n) / max(log2(float(n)) / log2(float(alpha_sz)), 1e-9)
    return float(c / max(denom, 1e-9))


def analyze_trajectory_complexity(values: Sequence[float]) -> Dict[str, float]:
    """Combines Bandt-Pompe m=3/4 permutation entropies with ternary diff LZ76 complexity."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 10:
        return {"perm_entropy_m3": 0.0, "perm_entropy_m4": 0.0, "lz76_norm_complexity": 0.0}

    pe3 = permutation_entropy(arr, order_m=3)
    pe4 = permutation_entropy(arr, order_m=4)
    diffs = np.diff(arr)
    sd = max(float(np.std(diffs)), 1e-9)
    # Quantize first differences into {-1: drop, 0: flat, +1: surge}
    quant = [2 if d > 0.35 * sd else (0 if d < -0.35 * sd else 1) for d in diffs]
    lz = lempel_ziv_76_complexity(quant)
    return {
        "perm_entropy_m3": round(pe3, 4),
        "perm_entropy_m4": round(pe4, 4),
        "lz76_norm_complexity": round(lz, 4),
    }
