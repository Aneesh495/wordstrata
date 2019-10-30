"""Lexical diversity scaling (Yule's K, Shannon entropy, Herdan's C), cohort age
stratification, apparent first-mention censoring bias, and phrase-headword PMI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln


@dataclass(frozen=True)
class DiversityProfile:
    year: int
    total_tokens: int
    active_types: int
    ttr: float
    herdan_c: float
    shannon_entropy_bits: float
    yules_k: float


@dataclass(frozen=True)
class FirstMentionBiasAnalysis:
    true_rate_ppm: float
    apparent_first_year: int | None
    expected_crossing_year: int | None
    lag_years_due_to_censoring: float | None
    censor_floor: int


@dataclass(frozen=True)
class PhraseAmbiguityProfile:
    phrase: str
    headword_a: str
    headword_b: str
    mean_phrase_share_of_a: float
    mean_pmi_bits: float
    correlation_phrase_vs_a: float


def compute_lexical_diversity(year: int, counts: np.ndarray, total_corpus_tokens: int) -> DiversityProfile:
    """Computes vocabulary diversity indices at fixed year given observed positive counts
    over the pinned lexicon. Explicitly notes that Yule's K and entropy are computed over
    surviving (>40) lexicon types and vary with corpus exposure."""
    c = counts[counts > 0].astype(np.float64)
    n_obs = float(np.sum(c))
    v_types = int(c.size)
    if n_obs <= 1.0 or v_types == 0:
        return DiversityProfile(year, total_corpus_tokens, v_types, 0.0, 0.0, 0.0, 0.0)

    probs = c / n_obs
    entropy = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-15))))
    ttr = float(v_types / n_obs)
    herdan_c = float(np.log(v_types) / np.log(n_obs)) if n_obs > 1.0 else 0.0

    # Yule's K = 10^4 * (sum(m_i^2) - N) / N^2 (invariant to sample size under stationary multinomial)
    s2 = float(np.sum(c * c))
    yules_k = float(1e4 * (s2 - n_obs) / (n_obs * n_obs))
    return DiversityProfile(
        year=year,
        total_tokens=total_corpus_tokens,
        active_types=v_types,
        ttr=ttr,
        herdan_c=herdan_c,
        shannon_entropy_bits=entropy,
        yules_k=yules_k,
    )


def analyze_apparent_first_mention_bias(
    years: np.ndarray,
    denominators: np.ndarray,
    observed_years: np.ndarray,
    true_rate_ppm: float,
    censor_floor: int = 40,
) -> FirstMentionBiasAnalysis:
    """Computes when a constant-rate word at `true_rate_ppm` would first accumulate enough
    corpus-wide occurrences to clear Google Books' >40 export floor, quantifying how
    expanding book volume creates illusory 19th/20th-century 'coinages'."""
    apparent_first = int(observed_years.min()) if observed_years.size else None
    if denominators.size == 0 or true_rate_ppm <= 0:
        return FirstMentionBiasAnalysis(true_rate_ppm, apparent_first, None, None, censor_floor)

    expected_annual = (true_rate_ppm * 1e-6) * denominators.astype(np.float64)
    cum_expected = np.cumsum(expected_annual)
    crossed = np.where(cum_expected > float(censor_floor))[0]
    expected_cross = int(years[crossed[0]]) if crossed.size else None

    lag = None
    if apparent_first is not None and expected_cross is not None:
        lag = float(apparent_first - int(years[0]))
    return FirstMentionBiasAnalysis(
        true_rate_ppm=true_rate_ppm,
        apparent_first_year=apparent_first,
        expected_crossing_year=expected_cross,
        lag_years_due_to_censoring=lag,
        censor_floor=censor_floor,
    )


def analyze_phrase_vs_headword_ambiguity(
    phrase: str,
    headword_a: str,
    headword_b: str,
    ppm_phrase: np.ndarray,
    ppm_a: np.ndarray,
    ppm_b: np.ndarray,
    mask: np.ndarray,
) -> PhraseAmbiguityProfile:
    """Measures how much of headword_a's apparent trajectory is absorbed by the multiword
    collocation `phrase = headword_a + headword_b` and computes annual Pointwise Mutual Information."""
    valid = mask & (ppm_phrase > 0) & (ppm_a > 0) & (ppm_b > 0)
    if np.sum(valid) < 4:
        return PhraseAmbiguityProfile(phrase, headword_a, headword_b, 0.0, 0.0, 0.0)

    vp = ppm_phrase[valid]
    va = ppm_a[valid]
    vb = ppm_b[valid]
    share = float(np.mean(np.minimum(1.0, vp / va)))
    # P(a, b) = ppm_phrase * 1e-6; P(a) = ppm_a * 1e-6; P(b) = ppm_b * 1e-6
    pmi = np.log2((vp * 1e-6) / np.maximum(1e-18, (va * 1e-6) * (vb * 1e-6)))
    corr = float(np.corrcoef(vp, va)[0, 1]) if np.std(vp) > 0 and np.std(va) > 0 else 0.0
    return PhraseAmbiguityProfile(
        phrase=phrase,
        headword_a=headword_a,
        headword_b=headword_b,
        mean_phrase_share_of_a=share,
        mean_pmi_bits=float(np.mean(pmi)),
        correlation_phrase_vs_a=corr,
    )


def age_stratify_cohort(
    term_first_years: dict[str, int],
    term_slopes: dict[str, float],
) -> dict[str, dict[str, float]]:
    """Stratifies word trajectories by apparent birth/entry era into pre-1850, 1850-1949, and >=1950."""
    bins: dict[str, list[float]] = {
        "early_pre_1850": [],
        "industrial_1850_1949": [],
        "modern_post_1950": [],
    }
    for term, fy in term_first_years.items():
        if term not in term_slopes or not np.isfinite(term_slopes[term]):
            continue
        if fy < 1850:
            bins["early_pre_1850"].append(term_slopes[term])
        elif fy < 1950:
            bins["industrial_1850_1949"].append(term_slopes[term])
        else:
            bins["modern_post_1950"].append(term_slopes[term])

    summary: dict[str, dict[str, float]] = {}
    for k, vals in bins.items():
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            summary[k] = {
                "count": float(len(arr)),
                "mean_slope": float(np.mean(arr)),
                "median_slope": float(np.median(arr)),
                "std_slope": float(np.std(arr)),
            }
        else:
            summary[k] = {"count": 0.0, "mean_slope": 0.0, "median_slope": 0.0, "std_slope": 0.0}
    return summary
