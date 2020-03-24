"""Cross-corpus Rank-Biased Overlap (RBO), lexical turnover dynamics, and
marginal Heaps saturation velocity models across diachronic strata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class RankBiasedOverlapMetrics:
    """Webber-Moffat-Zobel extrapolated Rank-Biased Overlap and overlap diagnostics."""

    depth: int
    persistence_p: float
    rbo_ext: float
    jaccard: float
    spearman_on_shared: float | None
    shared_terms: int


@dataclass(frozen=True)
class VocabularyChurnTrajectory:
    """Sequential turnover profile over consecutive temporal strata."""

    era_labels: list[str]
    jaccard_similarities: list[float]
    birth_rates: list[float]
    death_rates: list[float]
    net_churn_rates: list[float]
    mean_turnover_rate: float


def compute_rbo_extrapolated(
    ranked_a: Sequence[str],
    ranked_b: Sequence[str],
    persistence_p: float = 0.90,
) -> RankBiasedOverlapMetrics:
    """Computes extrapolated RBO in `[0, 1]` between two ordered token rankings."""
    p = float(np.clip(persistence_p, 0.1, 0.99))
    d_max = min(len(ranked_a), len(ranked_b))
    if d_max == 0:
        return RankBiasedOverlapMetrics(0, p, 0.0, 0.0, None, 0)

    seen_a: set[str] = set()
    seen_b: set[str] = set()
    rbo_sum = 0.0
    for d in range(1, d_max + 1):
        seen_a.add(ranked_a[d - 1])
        seen_b.add(ranked_b[d - 1])
        ov = len(seen_a & seen_b)
        rbo_sum += (p ** (d - 1)) * (ov / float(d))

    final_ov = len(seen_a & seen_b) / float(d_max)
    rbo_ext = float(np.clip((1.0 - p) * rbo_sum + (p ** d_max) * final_ov, 0.0, 1.0))

    full_a = set(ranked_a)
    full_b = set(ranked_b)
    shared = full_a & full_b
    union = full_a | full_b
    jacc = len(shared) / float(max(1, len(union)))

    sp: float | None = None
    if len(shared) >= 4:
        pos_a = {t: i + 1 for i, t in enumerate(ranked_a) if t in shared}
        pos_b = {t: i + 1 for i, t in enumerate(ranked_b) if t in shared}
        keys = sorted(shared)
        ra = np.array([pos_a[k] for k in keys], dtype=np.float64)
        rb = np.array([pos_b[k] for k in keys], dtype=np.float64)
        da = ra - np.mean(ra)
        db = rb - np.mean(rb)
        den = float(np.sqrt(np.sum(da ** 2) * np.sum(db ** 2)))
        if den > 1e-12:
            sp = round(float(np.sum(da * db) / den), 4)

    return RankBiasedOverlapMetrics(
        depth=d_max,
        persistence_p=p,
        rbo_ext=round(rbo_ext, 5),
        jaccard=round(jacc, 5),
        spearman_on_shared=sp,
        shared_terms=len(shared),
    )


def compute_era_churn_trajectory(
    era_labels: Sequence[str],
    era_vocabularies: Sequence[set[str]],
) -> VocabularyChurnTrajectory:
    """Measures decade-to-decade vocabulary births, deaths, and turnover speed."""
    if len(era_vocabularies) < 2 or len(era_labels) != len(era_vocabularies):
        return VocabularyChurnTrajectory([], [], [], [], [], 0.0)

    labels_out: list[str] = []
    jaccs: list[float] = []
    births: list[float] = []
    deaths: list[float] = []
    churns: list[float] = []

    for i in range(1, len(era_vocabularies)):
        prev_v = era_vocabularies[i - 1]
        cur_v = era_vocabularies[i]
        union_n = max(1, len(prev_v | cur_v))
        inter_n = len(prev_v & cur_v)
        b_cnt = len(cur_v - prev_v)
        d_cnt = len(prev_v - cur_v)
        labels_out.append(f"{era_labels[i - 1]}->{era_labels[i]}")
        jaccs.append(round(inter_n / float(union_n), 4))
        births.append(round(b_cnt / float(max(1, len(cur_v))), 4))
        deaths.append(round(d_cnt / float(max(1, len(prev_v))), 4))
        churns.append(round((b_cnt + d_cnt) / float(max(1, len(prev_v) + len(cur_v))), 4))

    return VocabularyChurnTrajectory(
        era_labels=labels_out,
        jaccard_similarities=jaccs,
        birth_rates=births,
        death_rates=deaths,
        net_churn_rates=churns,
        mean_turnover_rate=round(float(np.mean(churns)), 4),
    )
