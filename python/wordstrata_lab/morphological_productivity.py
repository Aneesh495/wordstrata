"""Morphological productivity and lexical richness indices across historical corpora.

Computes Yule's K repeat-rate characteristic (denominator-invariant vocabulary
concentration), Herdan's C, Guiraud's Root-TTR, Baayen's category-conditioned
potential productivity across derivational families, and cohort prefix/suffix trends.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import log, sqrt
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass
class LexicalRichnessSnapshot:
    era: str
    token_count_n: int
    vocab_size_v: int
    hapax_v1: int
    yules_k: float
    herdans_c: float
    guirauds_r: float
    baayen_productivity: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "era": self.era,
            "token_count_n": int(self.token_count_n),
            "vocab_size_v": int(self.vocab_size_v),
            "hapax_v1": int(self.hapax_v1),
            "yules_k": round(self.yules_k, 4),
            "herdans_c": round(self.herdans_c, 5),
            "guirauds_r": round(self.guirauds_r, 4),
            "baayen_productivity": round(self.baayen_productivity, 6),
        }


def compute_lexical_richness(tokens: Sequence[str], era: str = "era") -> LexicalRichnessSnapshot:
    """Computes Yule's K, Herdan's C, Guiraud's R, and Baayen P on a token stream."""
    n = len(tokens)
    if n == 0:
        return LexicalRichnessSnapshot(era, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
    counts = Counter(tokens)
    v = len(counts)
    freq_spectrum = Counter(counts.values())
    v1 = int(freq_spectrum.get(1, 0))

    # Yule's K = 10^4 * (sum_m m^2 * V_m - N) / N^2
    m2_vm = sum((m * m) * vm for m, vm in freq_spectrum.items())
    denom = float(n) * float(n)
    yules_k = 10000.0 * (m2_vm - n) / max(denom, 1.0)
    herdans_c = (log(max(v, 1)) / log(max(n, 2))) if n > 1 else 0.0
    guirauds_r = float(v) / sqrt(float(n))
    baayen_p = float(v1) / float(n)
    return LexicalRichnessSnapshot(
        era=era,
        token_count_n=n,
        vocab_size_v=v,
        hapax_v1=v1,
        yules_k=float(yules_k),
        herdans_c=float(herdans_c),
        guirauds_r=float(guirauds_r),
        baayen_productivity=float(baayen_p),
    )


def score_affix_family_productivity(
    term_totals: Dict[str, float],
    affixes: Sequence[Tuple[str, str]] = (
        ("suffix", "ization"),
        ("suffix", "ness"),
        ("suffix", "ity"),
        ("suffix", "wise"),
        ("prefix", "cyber"),
        ("prefix", "bio"),
        ("prefix", "micro"),
        ("prefix", "meta"),
    ),
) -> List[Dict[str, object]]:
    """Measures realized vocabulary, top-share concentration, and entropy per affix family."""
    rows: List[Dict[str, object]] = []
    for kind, morph in affixes:
        members = [
            (w, float(c))
            for w, c in term_totals.items()
            if c > 0.0 and (
                (kind == "suffix" and w.endswith(morph) and len(w) > len(morph) + 1)
                or (kind == "prefix" and w.startswith(morph) and len(w) > len(morph) + 1)
            )
        ]
        members.sort(key=lambda kv: kv[1], reverse=True)
        tot = sum(c for _, c in members)
        n_types = len(members)
        top1_share = (members[0][1] / tot) if (members and tot > 0.0) else 0.0
        # Shannon normalized diversity H / log(V) across affix family members
        entropy = 0.0
        if tot > 0.0 and n_types > 1:
            probs = np.array([c / tot for _, c in members], dtype=float)
            h_raw = -float(np.sum(probs * np.log(np.maximum(probs, 1e-12))))
            entropy = h_raw / log(float(n_types))
        rows.append(
            {
                "affix": f"-{morph}" if kind == "suffix" else f"{morph}-",
                "type_count": int(n_types),
                "total_mass": round(tot, 4),
                "top1_concentration": round(top1_share, 4),
                "normalized_entropy": round(entropy, 4),
                "top_exemplars": [w for w, _ in members[:5]],
            }
        )
    return rows


def subsampled_yule_stability(tokens: Sequence[str], sample_sizes: Sequence[int] = (500, 1000, 2000, 4000), seed: int = 19) -> List[Dict[str, object]]:
    """Evaluates invariance of Yule's K vs sample-size dependence of raw Type-Token Ratio."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(list(tokens), dtype=object)
    out: List[Dict[str, object]] = []
    for sz in sample_sizes:
        if len(arr) < sz:
            continue
        idx = rng.choice(len(arr), size=sz, replace=False)
        sub = arr[idx].tolist()
        snap = compute_lexical_richness(sub, era=f"n={sz}")
        out.append(
            {
                "sample_n": int(sz),
                "raw_ttr": round(snap.vocab_size_v / float(sz), 4),
                "yules_k": round(snap.yules_k, 4),
                "herdans_c": round(snap.herdans_c, 4),
            }
        )
    return out
