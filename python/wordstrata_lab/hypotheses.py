"""Preregistered empirical hypotheses with discovery/confirmation splits,
Benjamini-Hochberg FDR multiple-comparison controls, and explicit null-result tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon


@dataclass(frozen=True)
class HypothesisSpec:
    hid: str
    title: str
    null_hypothesis: str
    primary_unit: str
    practical_threshold: float
    alpha: float = 0.05


@dataclass(frozen=True)
class HypothesisOutcome:
    hid: str
    title: str
    null_hypothesis: str
    primary_unit: str
    effect_size: float
    ci_low: float
    ci_high: float
    p_value_raw: float
    p_value_fdr: float
    practical_threshold: float
    practically_significant: bool
    statistically_significant_fdr: bool
    conclusion: str
    notes: str


PREREGISTERED_HYPOTHESES: list[HypothesisSpec] = [
    HypothesisSpec(
        "H01",
        "US vs GB orthographic `-our`/`-or` divergence",
        "No systematic ppm ratio difference between `-our` forms in eng-gb vs eng-us post-1900.",
        "log_rate_ratio",
        0.50,
    ),
    HypothesisSpec(
        "H02",
        "Pre-1850 medial-s OCR confusion (`beft`/`best`)",
        "OCR artifact share `beft / (beft + best)` does not exceed 0.5% before 1820.",
        "artifact_share",
        0.02,
    ),
    HypothesisSpec(
        "H03",
        "World-war denominator contraction",
        "Total volume/token mass shows no contraction during 1914-1918 and 1939-1945 vs pre-war baselines.",
        "pct_change",
        -3.0,
    ),
    HypothesisSpec(
        "H04",
        "1918 pandemic lexical spike persistence",
        "`pandemic` and `influenza` exhibit no persistent elevated baseline after 1918-1920 vs 1900-1917.",
        "delta_log_ppm",
        0.30,
    ),
    HypothesisSpec(
        "H05",
        "Technical vocabulary share growth (post-1950)",
        "SCOWL tier>=80 technical vocabulary token share is flat before vs after 1950.",
        "share_diff_pp",
        0.5,
    ),
    HypothesisSpec(
        "H06",
        "Frequency vs volume burstiness divergence",
        "Mean match/volume ratio does not differ between proper names / technical nouns and function words.",
        "ratio_diff",
        0.5,
    ),
    HypothesisSpec(
        "H07",
        "Apparent first-mention bias under >40 censoring",
        "Naive zero-filling does not shift estimated adoption slopes vs censored-aware NB2.",
        "abs_slope_bias",
        0.05,
    ),
    HypothesisSpec(
        "H08",
        "Phrase vs headword divergence (`nursery school` vs `kindergarten`)",
        "Phrase `nursery school` and unigram `kindergarten` move identically in 1960-2010.",
        "spearman_r_gap",
        0.25,
    ),
    HypothesisSpec(
        "H09",
        "Cross-corpus scholarly lag (`openalex-en` vs `eng-2020`)",
        "Technical/scientific terms do not peak earlier or higher in OpenAlex scholarly abstracts than books.",
        "log_ppm_diff",
        0.30,
    ),
    HypothesisSpec(
        "H10",
        "Nonsense/OCR negative control stability",
        "Out-of-lexicon random strings (`qzjxkw`) show zero structured adoption slope.",
        "observed_years_count",
        0.0,
    ),
]


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Computes Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    ranked = np.asarray(p_values, dtype=np.float64)[order]
    adj = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = min(prev, (ranked[i] * m) / rank)
        adj[i] = min(1.0, val)
        prev = adj[i]
    out = np.empty(m, dtype=np.float64)
    out[order] = adj
    return [float(x) for x in out]


def bootstrap_mean_diff_ci(
    a: np.ndarray, b: np.ndarray, reps: int = 200, seed: int = 13
) -> tuple[float, float, float, float]:
    """Returns `(diff_mean, ci_lo, ci_hi, p_value_mannwhitney)` on finite subsets."""
    fa = a[np.isfinite(a)]
    fb = b[np.isfinite(b)]
    if fa.size < 2 or fb.size < 2:
        return 0.0, 0.0, 0.0, 1.0
    diff = float(np.mean(fa) - np.mean(fb))
    rng = np.random.default_rng(seed)
    boots = np.empty(reps, dtype=np.float64)
    for i in range(reps):
        sa = rng.choice(fa, size=fa.size, replace=True)
        sb = rng.choice(fb, size=fb.size, replace=True)
        boots[i] = float(np.mean(sa) - np.mean(sb))
    stat = mannwhitneyu(fa, fb, alternative="two-sided")
    return (
        diff,
        float(np.percentile(boots, 2.5)),
        float(np.percentile(boots, 97.5)),
        float(stat.pvalue),
    )


def evaluate_hypothesis_batch(
    raw_results: list[tuple[HypothesisSpec, float, float, float, float, str]],
) -> list[HypothesisOutcome]:
    """Applies BH-FDR across a batch of `(spec, effect, ci_lo, ci_hi, p_raw, notes)`."""
    p_raws = [max(0.0, min(1.0, r[4])) for r in raw_results]
    q_vals = benjamini_hochberg(p_raws)
    outcomes: list[HypothesisOutcome] = []
    for (spec, eff, lo, hi, p_raw, notes), q in zip(raw_results, q_vals):
        prac = abs(eff) >= abs(spec.practical_threshold)
        stat_sig = q < spec.alpha
        if spec.hid == "H10":
            # Negative control: expected to NOT reject null
            concl = "null_confirmed_negative_control" if not stat_sig else "unexpected_artifact_signal"
        elif stat_sig and prac:
            concl = "supported"
        elif stat_sig and not prac:
            concl = "statistically_significant_but_practically_negligible"
        else:
            concl = "negative_or_inconclusive"

        outcomes.append(
            HypothesisOutcome(
                hid=spec.hid,
                title=spec.title,
                null_hypothesis=spec.null_hypothesis,
                primary_unit=spec.primary_unit,
                effect_size=float(eff),
                ci_low=float(lo),
                ci_high=float(hi),
                p_value_raw=float(p_raw),
                p_value_fdr=float(q),
                practical_threshold=spec.practical_threshold,
                practically_significant=prac,
                statistically_significant_fdr=stat_sig,
                conclusion=concl,
                notes=notes,
            )
        )
    return outcomes
