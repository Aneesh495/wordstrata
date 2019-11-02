"""Unit tests for autocorrelation GEE/HAC, Bayesian changepoint DP, and power grid."""

from __future__ import annotations

import numpy as np

from wordstrata_lab.autocorrelation_glm import fit_gee_ar1_poisson, fit_newey_west_poisson
from wordstrata_lab.bayesian_changepoint import detect_bayesian_changepoints
from wordstrata_lab.power_analysis import compute_mde_grid, simulate_censored_nb2_power


def test_hac_and_gee_ar1_widen_uncertainty_under_serial_correlation() -> None:
    rng = np.random.default_rng(42)
    n = 90
    years = list(range(1920, 1920 + n))
    exposure = np.full(n, 2e9)
    # AR(1) log-rate noise with rho = 0.75
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.75 * u[t - 1] + 0.15 * rng.normal()
    t_dec = (np.asarray(years) - 1965.0) / 10.0
    rate = np.exp(-12.5 + 0.06 * t_dec + u)
    counts = rng.poisson(rate * exposure).astype(float)

    hac = fit_newey_west_poisson(years, counts, exposure)
    gee = fit_gee_ar1_poisson(years, counts, exposure)

    assert hac.lag1_autocorr > 0.3
    assert hac.se_hac > hac.se_naive
    assert hac.variance_inflation_factor > 1.2
    assert gee.ar1_rho > 0.3
    assert abs(gee.slope_per_decade - hac.slope_per_decade) < 0.08


def test_bayesian_changepoint_recovers_planted_regime_shift() -> None:
    rng = np.random.default_rng(99)
    years = list(range(1940, 2000))
    exposure = np.full(len(years), 1e9)
    # 1940-1969 mean ~ 5 ppm; 1970-1999 mean ~ 18 ppm
    means = np.array([5000.0 if y < 1970 else 18000.0 for y in years])
    counts = rng.poisson(means).astype(float)

    res = detect_bayesian_changepoints(years, counts, exposure, hazard_prob=0.04, min_segment_len=5)
    assert len(res.map_changepoint_years) >= 1
    assert any(abs(cp - 1970) <= 2 for cp in res.map_changepoint_years)
    assert res.regimes[0].posterior_mean_ppm < 8.0
    assert res.regimes[-1].posterior_mean_ppm > 14.0
    assert max(res.annual_cp_posterior.get(y, 0.0) for y in range(1968, 1973)) > 0.25


def test_power_simulation_increases_with_effect_size() -> None:
    null_pt = simulate_censored_nb2_power(true_slope_per_decade=0.0, n_trials=20, seed=101)
    strong_pt = simulate_censored_nb2_power(true_slope_per_decade=0.22, n_trials=20, seed=102)
    assert null_pt.empirical_power < 0.25
    assert strong_pt.empirical_power > 0.70
    assert abs(strong_pt.bias) < 0.08

    grid = compute_mde_grid(slopes=(0.0, 0.20), censor_floors=(40,), n_trials=12)
    assert len(grid["power_grid"]) == 2
