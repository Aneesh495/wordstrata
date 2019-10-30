"""Tests for cohort diversity, apparent first-mention bias, hierarchical GLMM, and sensitivity."""

from __future__ import annotations

import numpy as np

from wordstrata_lab.cohort_dynamics import (
    age_stratify_cohort,
    analyze_apparent_first_mention_bias,
    analyze_phrase_vs_headword_ambiguity,
    compute_lexical_diversity,
)
from wordstrata_lab.hierarchical_bayes import fit_hierarchical_poisson_cohort
from wordstrata_lab.sensitivity_matrix import run_window_sensitivity_grid


def test_diversity_first_mention_and_phrase_pmi() -> None:
    div = compute_lexical_diversity(1950, np.array([100, 50, 25, 10, 5]), 1_000_000)
    assert div.active_types == 5
    assert div.shannon_entropy_bits > 1.5
    assert div.yules_k > 0.0

    yrs = np.arange(1800, 1920, dtype=np.int32)
    denoms = (1_000_000 * np.exp(0.03 * (yrs - 1800))).astype(np.int64)
    obs_yrs = yrs[yrs >= 1845]
    fm = analyze_apparent_first_mention_bias(yrs, denoms, obs_yrs, true_rate_ppm=0.5, censor_floor=40)
    assert fm.expected_crossing_year is not None
    assert fm.lag_years_due_to_censoring == 45.0

    ph = analyze_phrase_vs_headword_ambiguity(
        "nursery school",
        "nursery",
        "school",
        np.full(20, 5.0),
        np.full(20, 20.0),
        np.full(20, 200.0),
        np.ones(20, dtype=bool),
    )
    assert abs(ph.mean_phrase_share_of_a - 0.25) < 1e-6
    assert ph.mean_pmi_bits > 5.0

    strat = age_stratify_cohort({"a": 1820, "b": 1910, "c": 1975}, {"a": -0.1, "b": 0.2, "c": 0.5})
    assert strat["early_pre_1850"]["count"] == 1.0
    assert strat["modern_post_1950"]["mean_slope"] == 0.5


def test_hierarchical_glmm_and_sensitivity_grid() -> None:
    rng = np.random.default_rng(10)
    yrs = np.arange(1900, 1980, dtype=np.int32)
    off = np.full(len(yrs), 2.0)
    cohort = []
    for i, b1 in enumerate([0.1, 0.2, 0.3, 0.4]):
        mu = np.exp(off + 1.0 + b1 * ((yrs - np.mean(yrs)) / 10.0))
        cnt = rng.poisson(mu).astype(np.float64)
        cohort.append((f"w_{i}", yrs, cnt, off, np.ones(len(yrs), dtype=bool)))

    fit = fit_hierarchical_poisson_cohort(cohort, em_iters=5)
    assert len(fit.term_estimates) == 4
    assert 0.1 <= fit.fixed_slope <= 0.4
    assert fit.ppc_dispersion_observed > 0.3

    sens = run_window_sensitivity_grid(yrs, cohort[2][2], off, np.ones(len(yrs), dtype=bool))
    assert len(sens) == 7
    assert not any(s.sign_flipped for s in sens)
