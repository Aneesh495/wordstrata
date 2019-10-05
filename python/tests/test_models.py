"""Tests for denominator audits, count models, synthetic change-point recovery, and FDR."""

from __future__ import annotations

import numpy as np

from wordstrata_lab.denominators import audit_denominator_series, compute_log_exposure_offset
from wordstrata_lab.hypotheses import (
    PREREGISTERED_HYPOTHESES,
    benjamini_hochberg,
    evaluate_hypothesis_batch,
)
from wordstrata_lab.models_counts import (
    detect_poisson_changepoints,
    fit_negbin_censored_offset,
    fit_penalized_poisson_irls,
)


def test_synthetic_poisson_and_negbin_recovery() -> None:
    rng = np.random.default_rng(123)
    years = np.arange(1900, 2000, dtype=np.int32)
    denom = {int(y): int(1e8 * np.exp(0.01 * (y - 1900))) for y in years}
    log_exp = compute_log_exposure_offset(denom, years)

    true_b0 = 1.5
    true_b1 = 0.35  # +0.35 log per decade
    x = (years - np.mean(years)) / 10.0
    mu = np.exp(log_exp + true_b0 + true_b1 * x)
    counts = rng.poisson(mu).astype(np.float64)
    obs_mask = np.ones_like(years, dtype=bool)
    status = np.ones_like(years, dtype=np.int8)

    beta, _, phi, converged = fit_penalized_poisson_irls(years, counts, log_exp, obs_mask)
    assert converged
    assert abs(beta[1] - true_b1) < 0.03
    assert 0.5 <= phi <= 2.0

    nb = fit_negbin_censored_offset(years, counts, log_exp, status, bootstrap_reps=30, seed=42)
    assert nb.converged
    assert abs(nb.slope_per_decade - true_b1) < 0.04
    assert nb.slope_ci_low <= nb.slope_per_decade <= nb.slope_ci_high


def test_censored_likelihood_prevents_zero_fill_bias() -> None:
    rng = np.random.default_rng(7)
    years = np.arange(1880, 1980, dtype=np.int32)
    # Exposure grows 20x from 1880 to 1980; constant true rate (slope = 0.0)
    # Early years have tiny exposure so raw counts fall below 40 (censored!).
    denom = {int(y): int(1_000_000 * np.exp(0.03 * (y - 1880))) for y in years}
    log_exp = compute_log_exposure_offset(denom, years)
    mu = np.exp(log_exp + 2.2)  # ~9 tokens/million => ~9 tokens in 1880, ~180 in 1980
    raw = rng.poisson(mu).astype(np.float64)

    # Simulate >40 threshold censoring in early half (first 40 years dropped if <40)
    status = np.where((years < 1925) & (raw < 40), 0, 1).astype(np.int8)
    counts_cens = np.where(status == 1, raw, np.nan)
    counts_zero_filled = np.where(status == 1, raw, 0.0)

    naive_beta, _, _, _ = fit_penalized_poisson_irls(
        years, counts_zero_filled, log_exp, np.ones_like(years, dtype=bool)
    )
    cens_fit = fit_negbin_censored_offset(
        years, counts_cens, log_exp, status, bootstrap_reps=20, seed=7
    )
    # Naive zero-filling hallucinates a steeper positive slope than true 0.0;
    # censored NB2 models P(Y <= cap) rather than assuming Y=0.
    assert abs(cens_fit.slope_per_decade) < abs(naive_beta[1]) + 0.05
    assert cens_fit.censored_years_modeled == int(np.sum(status == 0))


def test_synthetic_changepoint_recovery() -> None:
    rng = np.random.default_rng(99)
    years = np.arange(1900, 1980, dtype=np.int32)
    denom = {int(y): 50_000_000 for y in years}
    log_exp = compute_log_exposure_offset(denom, years)

    # Known sharp jump in slope at year 1940
    mu = np.where(
        years < 1940,
        np.exp(log_exp + 1.0),
        np.exp(log_exp + 1.0 + 0.6 * ((years - 1940) / 10.0)),
    )
    counts = rng.poisson(mu).astype(np.float64)
    res = detect_poisson_changepoints(
        years, counts, log_exp, np.ones_like(years, dtype=bool), max_changepoints=1, bootstrap_reps=15
    )
    assert res.is_significant
    assert len(res.change_points) == 1
    assert abs(res.change_points[0] - 1940) <= 6


def test_denominator_audit_and_fdr() -> None:
    rows = [
        {"year": 1910, "match_count": 1000, "page_count": 10, "volume_count": 2},
        {"year": 1915, "match_count": 700, "page_count": 7, "volume_count": 2},
        {"year": 2005, "match_count": 5000, "page_count": 50, "volume_count": 10},
    ]
    aud = audit_denominator_series("test", rows)
    assert aud.war_dip_1914_1918_pct is not None and aud.war_dip_1914_1918_pct < 0

    q = benjamini_hochberg([0.001, 0.02, 0.8])
    assert q[0] <= q[1] <= q[2]
    assert abs(q[0] - 0.003) < 1e-9

    outcomes = evaluate_hypothesis_batch([
        (PREREGISTERED_HYPOTHESES[0], 1.2, 0.9, 1.5, 0.0001, "strong shift"),
        (PREREGISTERED_HYPOTHESES[-1], 0.0, 0.0, 0.0, 0.9, "null control"),
    ])
    assert outcomes[0].conclusion == "supported"
    assert outcomes[1].conclusion == "null_confirmed_negative_control"
