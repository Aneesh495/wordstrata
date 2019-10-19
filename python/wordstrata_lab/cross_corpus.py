"""Cross-corpus concordance (Lin's CCC), Jensen-Shannon divergence, and Kitagawa
genre-composition vs within-genre rate shift decomposition."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CrossCorpusConcordance:
    corpus_a: str
    corpus_b: str
    overlap_years: int
    pearson_r: float
    lins_ccc: float
    median_log_ratio: float
    mean_abs_ppm_diff: float


@dataclass(frozen=True)
class KitagawaDecomposition:
    total_rate_change_ppm: float
    within_genre_rate_effect: float
    genre_composition_effect: float
    composition_share_of_change: float


def lins_concordance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Computes Lin's Concordance Correlation Coefficient measuring both correlation
    and 45-degree identity agreement between two corpus series."""
    valid = np.isfinite(x) & np.isfinite(y)
    vx, vy = x[valid], y[valid]
    if len(vx) < 3:
        return 0.0
    mx, my = float(np.mean(vx)), float(np.mean(vy))
    sx2, sy2 = float(np.var(vx)), float(np.var(vy))
    cov = float(np.mean((vx - mx) * (vy - my)))
    denom = sx2 + sy2 + (mx - my) ** 2
    return (2.0 * cov / denom) if denom > 1e-12 else 0.0


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Computes base-2 Jensen-Shannon divergence in [0, 1] between two non-negative
    lexical probability distributions."""
    ps = np.maximum(np.asarray(p, dtype=np.float64), 0.0)
    qs = np.maximum(np.asarray(q, dtype=np.float64), 0.0)
    sp, sq = float(np.sum(ps)), float(np.sum(qs))
    if sp <= 0 or sq <= 0:
        return 0.0
    pn = ps / sp
    qn = qs / sq
    m = 0.5 * (pn + qn)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_pm = np.where(pn > 0, pn * np.log2(pn / np.maximum(m, 1e-15)), 0.0)
        kl_qm = np.where(qn > 0, qn * np.log2(qn / np.maximum(m, 1e-15)), 0.0)
    return float(0.5 * np.sum(kl_pm + kl_qm))


def compare_corpus_pair(
    corpus_a: str,
    years_a: np.ndarray,
    ppm_a: np.ndarray,
    mask_a: np.ndarray,
    corpus_b: str,
    years_b: np.ndarray,
    ppm_b: np.ndarray,
    mask_b: np.ndarray,
) -> CrossCorpusConcordance:
    map_a = {int(y): float(p) for y, p, m in zip(years_a, ppm_a, mask_a) if m and np.isfinite(p)}
    map_b = {int(y): float(p) for y, p, m in zip(years_b, ppm_b, mask_b) if m and np.isfinite(p)}
    common = sorted(set(map_a) & set(map_b))
    if len(common) < 3:
        return CrossCorpusConcordance(corpus_a, corpus_b, len(common), 0.0, 0.0, 0.0, 0.0)

    va = np.array([map_a[y] for y in common], dtype=np.float64)
    vb = np.array([map_b[y] for y in common], dtype=np.float64)
    r = float(np.corrcoef(va, vb)[0, 1]) if np.std(va) > 0 and np.std(vb) > 0 else 0.0
    ccc = lins_concordance_correlation(np.log1p(va), np.log1p(vb))
    med_lr = float(np.median(np.log((va + 1e-3) / (vb + 1e-3))))
    mad = float(np.mean(np.abs(va - vb)))
    return CrossCorpusConcordance(corpus_a, corpus_b, len(common), r, ccc, med_lr, mad)


def kitagawa_composition_decomposition(
    weights_era1: np.ndarray,
    rates_era1: np.ndarray,
    weights_era2: np.ndarray,
    rates_era2: np.ndarray,
) -> KitagawaDecomposition:
    """Decomposes aggregate rate shift `R2 - R1` into:
    (1) within-genre lexical rate change holding genre shares at midpoint
    (2) genre-composition shift holding within-genre rates at midpoint.
    Essential for checking Simpson's paradox in changing book/genre mixes."""
    w1 = np.asarray(weights_era1, dtype=np.float64)
    w2 = np.asarray(weights_era2, dtype=np.float64)
    w1 = w1 / max(1e-12, float(np.sum(w1)))
    w2 = w2 / max(1e-12, float(np.sum(w2)))
    r1 = np.asarray(rates_era1, dtype=np.float64)
    r2 = np.asarray(rates_era2, dtype=np.float64)

    total_change = float(np.sum(w2 * r2) - np.sum(w1 * r1))
    rate_eff = float(np.sum(0.5 * (w1 + w2) * (r2 - r1)))
    comp_eff = float(np.sum((w2 - w1) * 0.5 * (r1 + r2)))
    comp_share = abs(comp_eff) / max(1e-9, abs(rate_eff) + abs(comp_eff))
    return KitagawaDecomposition(total_change, rate_eff, comp_eff, float(comp_share))
