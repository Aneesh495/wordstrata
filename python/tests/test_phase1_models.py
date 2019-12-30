"""Tests for state-space Kalman/Laplace filters, Transfer Entropy/Granger, and NMF/Log-Odds."""

from __future__ import annotations

import numpy as np

from wordstrata_lab.state_space_ssm import laplace_poisson_ssm_filter, run_kalman_rts_local_trend
from wordstrata_lab.topic_cohesion import compute_dirichlet_log_odds, fit_nmf_multiplicative
from wordstrata_lab.transfer_entropy import measure_directional_information_flow


def test_kalman_rts_handles_missing_gaps_and_tracks_slope() -> None:
    rng = np.random.default_rng(17)
    years = list(range(1900, 1980))
    true_lvl = np.array([1.0 + 0.04 * (y - 1900) for y in years])
    obs_mask = [not (1930 <= y <= 1938) for y in years]
    noisy = true_lvl + rng.normal(0.0, 0.15, size=len(years))

    sm = run_kalman_rts_local_trend(years, noisy.tolist(), obs_mask)
    assert len(sm.smoothed_level) == len(years)
    # Uncertainty widens inside missing/censored gap vs well-observed endpoints
    assert sm.level_se[34] > sm.level_se[15]
    assert abs(sm.smoothed_slope_per_decade[45] - 0.4) < 0.25

    lap = laplace_poisson_ssm_filter(years, np.exp(noisy + 6.0).tolist(), [1e8] * len(years), obs_mask)
    assert len(lap["latent_ppm"]) == len(years)


def test_transfer_entropy_and_granger_detect_directional_lead() -> None:
    rng = np.random.default_rng(202)
    n = 140
    years = list(range(1880, 1880 + n))
    # X is an exogenous shock process; Y tracks X with a 1-year lag
    x_innov = rng.normal(0.0, 1.0, n)
    y_innov = np.zeros(n)
    for t in range(1, n):
        y_innov[t] = 0.78 * x_innov[t - 1] + 0.35 * rng.normal()
    # Integrate to ppm levels (>1) so differenced log reproduces causal signal
    x_ppm = np.exp(np.cumsum(0.05 * x_innov) + 2.0)
    y_ppm = np.exp(np.cumsum(0.05 * y_innov) + 2.0)

    res = measure_directional_information_flow(years, x_ppm.tolist(), y_ppm.tolist(), lag_order=2)
    assert res.granger_p_x_to_y < 1e-4
    assert res.granger_f_x_to_y > res.granger_f_y_to_x * 2.0
    assert res.net_info_flow_x_to_y_bits > 0.03
    assert res.peak_lag_years == 1


def test_dirichlet_log_odds_and_nmf_factorization() -> None:
    vocab = ["freedom", "algorithm", "justice", "neural", "liberty", "silicon"]
    counts_a = [400, 12, 350, 8, 380, 5]
    counts_b = [50, 420, 40, 390, 60, 310]
    lo = compute_dirichlet_log_odds(vocab, counts_a, counts_b, top_k=3)
    assert lo["enriched_a"][0]["term"] in {"freedom", "liberty", "justice"}
    assert lo["enriched_b"][0]["term"] in {"algorithm", "neural", "silicon"}

    W_true = np.array([[0.8, 0.1], [0.7, 0.2], [0.1, 0.9], [0.2, 0.8]])
    H_true = np.array([[10.0, 2.0, 0.5], [1.0, 9.0, 12.0]])
    V = W_true @ H_true
    nmf = fit_nmf_multiplicative(V, n_topics=2, max_iter=150)
    assert nmf["explained_variance_r2"] > 0.98
