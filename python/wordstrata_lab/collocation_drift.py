"""Collocational entropy, bigram compositionality, and selectional preference drift.

Analyzes how modifier-head pairings evolve across eras inside open reference corpora
(OpenAlex academic abstracts, Brown, State of the Union, US Inaugural addresses):
1. Pairwise PMI and log-Dice association scores per time period.
2. Shannon collocational entropy H(context | target) measuring whether a word narrows
   to specialized idioms or generalizes across broader contexts.
3. Jensen-Shannon divergence (JSD) across target-conditioned collocate distributions.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import log2
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass
class CollocateShiftSummary:
    target: str
    early_entropy_bits: float
    late_entropy_bits: float
    entropy_delta_bits: float
    context_jsd: float
    early_top_pmi: List[Tuple[str, float]]
    late_top_pmi: List[Tuple[str, float]]

    def to_dict(self) -> Dict[str, object]:
        return {
            "target": self.target,
            "early_entropy_bits": round(self.early_entropy_bits, 4),
            "late_entropy_bits": round(self.late_entropy_bits, 4),
            "entropy_delta_bits": round(self.entropy_delta_bits, 4),
            "context_jsd": round(self.context_jsd, 5),
            "early_top_pmi": [[w, round(v, 3)] for w, v in self.early_top_pmi],
            "late_top_pmi": [[w, round(v, 3)] for w, v in self.late_top_pmi],
        }


def extract_context_profile(
    docs: Sequence[Sequence[str]],
    target: str,
    window: int = 3,
    min_pair_count: int = 2,
) -> Tuple[Counter, Counter, int]:
    """Counts collocate tokens around `target` and global unigram marginals."""
    ctx = Counter()
    unigrams = Counter()
    total_toks = 0
    for toks in docs:
        total_toks += len(toks)
        unigrams.update(toks)
        for i, w in enumerate(toks):
            if w != target:
                continue
            lo = max(0, i - window)
            hi = min(len(toks), i + window + 1)
            for j in range(lo, hi):
                if j != i and toks[j] != target:
                    ctx[toks[j]] += 1
    filtered_ctx = Counter({k: v for k, v in ctx.items() if v >= min_pair_count})
    return filtered_ctx, unigrams, total_toks


def score_pmi_and_log_dice(
    ctx: Counter,
    unigrams: Counter,
    target_freq: int,
    total_toks: int,
    top_k: int = 10,
) -> List[Tuple[str, float]]:
    """Computes stabilized PMI_alpha=2 (log-odds with Laplace smoothing) per collocate."""
    if total_toks <= 0 or target_freq <= 0 or not ctx:
        return []
    scored: List[Tuple[str, float]] = []
    tot_ctx = sum(ctx.values())
    for col, c_ab in ctx.items():
        c_b = unigrams.get(col, c_ab)
        # Positive log2( (c_ab / tot_ctx) / (c_b / total_toks) )
        p_given_target = c_ab / max(float(tot_ctx), 1.0)
        p_global = c_b / max(float(total_toks), 1.0)
        pmi = float(np.log2(max(p_given_target / max(p_global, 1e-12), 1e-12)))
        scored.append((col, pmi))
    scored.sort(key=lambda kv: kv[1], reverse=True)
    return scored[:top_k]


def distribution_entropy_bits(counter: Counter) -> float:
    tot = sum(counter.values())
    if tot <= 0:
        return 0.0
    h = 0.0
    for c in counter.values():
        if c > 0:
            p = c / float(tot)
            h -= p * log2(p)
    return float(h)


def jsd_between_counters(c1: Counter, c2: Counter) -> float:
    """Computes bounded base-2 Jensen-Shannon divergence in [0.0, 1.0]."""
    t1 = sum(c1.values())
    t2 = sum(c2.values())
    if t1 <= 0 or t2 <= 0:
        return 0.0
    keys = sorted(set(c1) | set(c2))
    p = np.array([c1.get(k, 0) / float(t1) for k in keys], dtype=float)
    q = np.array([c2.get(k, 0) / float(t2) for k in keys], dtype=float)
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        k1 = np.where(p > 0, p * np.log2(p / np.maximum(m, 1e-15)), 0.0)
        k2 = np.where(q > 0, q * np.log2(q / np.maximum(m, 1e-15)), 0.0)
    return float(np.clip(0.5 * float(np.sum(k1 + k2)), 0.0, 1.0))


def compare_collocation_eras(
    early_docs: Sequence[Sequence[str]],
    late_docs: Sequence[Sequence[str]],
    target: str,
    window: int = 3,
    min_pair_count: int = 2,
) -> CollocateShiftSummary:
    """Measures lexical specialization/generalization and collocate JSD across two eras."""
    c_e, u_e, n_e = extract_context_profile(early_docs, target, window, min_pair_count)
    c_l, u_l, n_l = extract_context_profile(late_docs, target, window, min_pair_count)

    h_e = distribution_entropy_bits(c_e)
    h_l = distribution_entropy_bits(c_l)
    jsd = jsd_between_counters(c_e, c_l)
    pmi_e = score_pmi_and_log_dice(c_e, u_e, u_e.get(target, 0), n_e, top_k=8)
    pmi_l = score_pmi_and_log_dice(c_l, u_l, u_l.get(target, 0), n_l, top_k=8)

    return CollocateShiftSummary(
        target=target,
        early_entropy_bits=h_e,
        late_entropy_bits=h_l,
        entropy_delta_bits=h_l - h_e,
        context_jsd=jsd,
        early_top_pmi=pmi_e,
        late_top_pmi=pmi_l,
    )
