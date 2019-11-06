"""Temporal PPMI + orthogonal Procrustes distributional shift analyzer.

Constructs decade-binned Positive Pointwise Mutual Information (PPMI) co-occurrence
matrices directly from open reference document corpora (US Inaugural Addresses,
State of the Union, Brown Corpus, OpenAlex abstracts), extracts low-rank SVD
embeddings, aligns consecutive time-slices via orthogonal Procrustes rotation,
and quantifies independent semantic neighbor drift without relying on Google Books.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

TOKEN_RE = re.compile(r"[a-z]+(?:-[a-z]+)?")


@dataclass
class SemanticDriftResult:
    term: str
    era_early: str
    era_late: str
    cosine_drift: float
    early_top_neighbors: List[Tuple[str, float]]
    late_top_neighbors: List[Tuple[str, float]]
    jaccard_overlap_at_10: float
    early_token_count: int
    late_token_count: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "term": self.term,
            "era_early": self.era_early,
            "era_late": self.era_late,
            "cosine_drift": round(self.cosine_drift, 5),
            "jaccard_overlap_at_10": round(self.jaccard_overlap_at_10, 4),
            "early_token_count": int(self.early_token_count),
            "late_token_count": int(self.late_token_count),
            "early_top_neighbors": [[w, round(s, 4)] for w, s in self.early_top_neighbors],
            "late_top_neighbors": [[w, round(s, 4)] for w, s in self.late_top_neighbors],
        }


def iter_reference_docs(jsonl_paths: Sequence[Path], max_docs_per_file: int = 8000) -> Iterable[Tuple[int, List[str]]]:
    """Yields `(year, token_list)` pairs from ingested reference JSONL corpora."""
    for p in jsonl_paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if idx >= max_docs_per_file:
                    break
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                year = int(rec.get("year", 0))
                text = str(rec.get("text", "")).lower()
                toks = TOKEN_RE.findall(text)
                if year > 0 and len(toks) >= 5:
                    yield year, toks


def build_ppmi_svd_embeddings(
    docs: Sequence[Tuple[int, List[str]]],
    vocab_size: int = 600,
    embed_dim: int = 48,
    window: int = 4,
    year_min: int = 1789,
    year_max: int = 2025,
    extra_vocab: Sequence[str] = (),
) -> Tuple[List[str], np.ndarray, Counter]:
    """Builds smoothed PPMI matrix and top-k SVD embeddings for docs inside `[year_min, year_max]`."""
    counts: Counter = Counter()
    filtered_docs: List[List[str]] = []
    for yr, toks in docs:
        if year_min <= yr <= year_max:
            filtered_docs.append(toks)
            counts.update(toks)

    if not filtered_docs:
        return [], np.zeros((0, embed_dim), dtype=float), counts

    # Select top vocabulary tokens plus explicitly pinned target tokens
    top_words = [w for w, _ in counts.most_common(vocab_size)]
    vocab_set = list(dict.fromkeys(list(extra_vocab) + top_words))[:vocab_size]
    w2id: Dict[str, int] = {w: i for i, w in enumerate(vocab_set)}
    v = len(vocab_set)

    cooc = np.zeros((v, v), dtype=float)
    marginal = np.zeros(v, dtype=float)
    total_pairs = 0.0

    for toks in filtered_docs:
        ids = [w2id.get(t, -1) for t in toks]
        n = len(ids)
        for i, wi in enumerate(ids):
            if wi < 0:
                continue
            lo = max(0, i - window)
            hi = min(n, i + window + 1)
            for j in range(lo, hi):
                if j == i:
                    continue
                wj = ids[j]
                if wj >= 0:
                    weight = 1.0 / abs(j - i)
                    cooc[wi, wj] += weight
                    marginal[wi] += weight
                    total_pairs += weight

    if total_pairs <= 0.0:
        return vocab_set, np.zeros((v, min(embed_dim, max(v, 1))), dtype=float), counts

    # Context distribution smoothing alpha = 0.75 (Levy, Goldberg, Dagan 2015)
    col_marg = np.maximum(np.sum(cooc, axis=0), 1e-12) ** 0.75
    p_col = col_marg / max(float(np.sum(col_marg)), 1e-12)
    p_row = np.maximum(np.sum(cooc, axis=1), 1e-12) / total_pairs
    p_ij = cooc / total_pairs
    denom = np.outer(p_row, p_col)

    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.where((p_ij > 0) & (denom > 0), np.log(p_ij / denom), 0.0)
    ppmi = np.maximum(pmi, 0.0)

    k = min(embed_dim, max(v - 1, 1))
    u, s, _ = np.linalg.svd(ppmi, full_matrices=False)
    vecs = u[:, :k] * np.sqrt(np.maximum(s[:k], 1e-12))[None, :]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = np.where(norms > 1e-10, vecs / np.maximum(norms, 1e-10), 0.0)
    return vocab_set, vecs, counts


def align_and_measure_drift(
    vocab_a: Sequence[str],
    vecs_a: np.ndarray,
    counts_a: Counter,
    vocab_b: Sequence[str],
    vecs_b: np.ndarray,
    counts_b: Counter,
    target_terms: Sequence[str],
    era_early: str = "early",
    era_late: str = "late",
    top_n: int = 8,
) -> List[SemanticDriftResult]:
    """Orthogonally aligns `vecs_b` onto `vecs_a` via anchor SVD Procrustes and scores drift."""
    idx_a = {w: i for i, w in enumerate(vocab_a)}
    idx_b = {w: i for i, w in enumerate(vocab_b)}

    anchors = [
        w
        for w in vocab_a
        if w in idx_b and counts_a[w] >= 5 and counts_b[w] >= 5
    ]
    if len(anchors) < 4 or vecs_a.shape[1] == 0 or vecs_b.shape[1] == 0:
        return []

    k = min(vecs_a.shape[1], vecs_b.shape[1])
    A_anc = np.vstack([vecs_a[idx_a[w], :k] for w in anchors])
    B_anc = np.vstack([vecs_b[idx_b[w], :k] for w in anchors])
    # Solve min || B_anc @ Q - A_anc ||_F via SVD(B_anc^T A_anc)
    U_p, _, Vt_p = np.linalg.svd(B_anc.T @ A_anc, full_matrices=False)
    Q = U_p @ Vt_p
    B_aligned = vecs_b[:, :k] @ Q

    # Normalize aligned vectors
    norms = np.linalg.norm(B_aligned, axis=1, keepdims=True)
    B_aligned = np.where(norms > 1e-10, B_aligned / np.maximum(norms, 1e-10), 0.0)
    A_normed = vecs_a[:, :k]

    results: List[SemanticDriftResult] = []
    for term in target_terms:
        if term not in idx_a or term not in idx_b:
            continue
        va = A_normed[idx_a[term]]
        vb = B_aligned[idx_b[term]]
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na < 1e-8 or nb < 1e-8:
            continue
        cos_sim = float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))
        drift = 1.0 - cos_sim

        sims_a = A_normed @ va
        order_a = np.argsort(-sims_a)
        neigh_a: List[Tuple[str, float]] = [
            (vocab_a[j], float(sims_a[j])) for j in order_a if vocab_a[j] != term
        ][:top_n]

        sims_b = B_aligned @ vb
        order_b = np.argsort(-sims_b)
        neigh_b: List[Tuple[str, float]] = [
            (vocab_b[j], float(sims_b[j])) for j in order_b if vocab_b[j] != term
        ][:top_n]

        set_a = {w for w, _ in neigh_a}
        set_b = {w for w, _ in neigh_b}
        union = set_a | set_b
        jacc = len(set_a & set_b) / float(max(len(union), 1))
        results.append(
            SemanticDriftResult(
                term=term,
                era_early=era_early,
                era_late=era_late,
                cosine_drift=drift,
                early_top_neighbors=neigh_a,
                late_top_neighbors=neigh_b,
                jaccard_overlap_at_10=jacc,
                early_token_count=int(counts_a[term]),
                late_token_count=int(counts_b[term]),
            )
        )
    return results
