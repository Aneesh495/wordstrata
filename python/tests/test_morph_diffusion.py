"""Tests for morphological productivity, Bass/Gompertz diffusion, and spurious correlation audit."""

from __future__ import annotations

import numpy as np

from wordstrata_lab.diffusion_wave import bass_cdf, fit_bass_diffusion, fit_gompertz_adoption
from wordstrata_lab.morphological_productivity import (
    compute_lexical_richness,
    score_affix_family_productivity,
    subsampled_yule_stability,
)
from wordstrata_lab.spurious_correlation_audit import audit_spurious_pair


def test_lexical_richness_and_affix_productivity() -> None:
    toks = ["word", "word", "language", "model", "globalization", "modernization", "urbanization", "happiness", "darkness"] * 20
    snap = compute_lexical_richness(toks, era="test")
    assert snap.token_count_n == len(toks)
    assert snap.vocab_size_v == 8
    assert snap.yules_k > 0.0
    fam = score_affix_family_productivity({"globalization": 100.0, "modernization": 50.0, "urbanization": 25.0, "happiness": 80.0})
    by_aff = {r["affix"]: r for r in fam}
    assert by_aff["-ization"]["type_count"] == 3
    assert by_aff["-ization"]["normalized_entropy"] > 0.8
    assert len(subsampled_yule_stability(toks, sample_sizes=(50, 100))) == 2


def test_bass_and_gompertz_recover_synthetic_scurve() -> None:
    years = np.arange(1950, 2020)
    y_true = 40.0 * bass_cdf(years - 1962.0, 0.02, 0.22)
    bass = fit_bass_diffusion(years.tolist(), y_true.tolist())
    gomp = fit_gompertz_adoption(years.tolist(), y_true.tolist())
    assert bass.converged
    assert bass.rmse_ppm < 0.2
    assert abs(bass.ceiling_ppm - 40.0) < 2.0
    assert gomp.converged
    assert gomp.rmse_ppm < 2.5


def test_spurious_audit_flags_independent_random_walks_vs_cointegrated() -> None:
    rng = np.random.default_rng(77)
    n = 120
    years = list(range(1900, 1900 + n))
    # Two independent positive drift + random walk series (classic Granger-Newbold case)
    a = 10.0 + np.cumsum(0.35 + rng.normal(0.0, 0.2, n))
    b = 15.0 + np.cumsum(0.28 + rng.normal(0.0, 0.2, n))
    rep_spur = audit_spurious_pair(years, a.tolist(), b.tolist())
    assert rep_spur.levels_r2 > 0.85
    assert abs(rep_spur.diff_corr_r) < 0.30
    assert rep_spur.spurious_risk_flag

    # Strongly co-moving annual innovations
    shock = rng.normal(0.0, 1.5, n)
    c = 20.0 + 0.1 * np.arange(n) + shock
    d = 30.0 + 0.1 * np.arange(n) + 0.85 * shock + rng.normal(0.0, 0.1, n)
    rep_real = audit_spurious_pair(years, c.tolist(), d.tolist())
    assert rep_real.diff_corr_r > 0.70
    assert not rep_real.spurious_risk_flag
