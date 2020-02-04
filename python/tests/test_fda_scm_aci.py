"""Tests for Functional PCA/P-splines, Synthetic Control, ACI coverage, and Entropy."""

from __future__ import annotations

import numpy as np

from wordstrata_lab.conformal_seq import run_adaptive_conformal_intervals
from wordstrata_lab.entropy_dynamics import analyze_trajectory_complexity, permutation_entropy
from wordstrata_lab.functional_pca import run_functional_pca_cohort
from wordstrata_lab.synthetic_control import fit_synthetic_control


def test_functional_pca_smooths_gaps_and_separates_rise_vs_fall() -> None:
    years = list(range(1900, 1980))
    t = np.linspace(0.0, 1.0, len(years))
    curves = [
        (1.0 + 3.0 * t).tolist(),
        (1.5 + 2.8 * t).tolist(),
        (4.0 - 2.5 * t).tolist(),
        (4.2 - 2.7 * t).tolist(),
        (2.0 + np.sin(2 * np.pi * t)).tolist(),
    ]
    masks = [[not (1930 <= y <= 1935) for y in years] for _ in curves]
    fpca = run_functional_pca_cohort(years, curves, masks, n_components=2, n_clusters=2)
    assert fpca.explained_variance_ratios[0] > 0.65
    # Rising pair shares cluster, falling pair shares opposite cluster
    assert fpca.cluster_assignments[0] == fpca.cluster_assignments[1]
    assert fpca.cluster_assignments[2] == fpca.cluster_assignments[3]
    assert fpca.cluster_assignments[0] != fpca.cluster_assignments[2]


def test_synthetic_control_recovers_donor_weights_and_post_shock() -> None:
    rng = np.random.default_rng(19)
    years = list(range(1960, 2010))
    t = np.arange(len(years), dtype=float)
    f1 = 5.0 + 0.1 * t + np.sin(t * 0.3)
    f2 = 3.0 + 0.05 * t + np.cos(t * 0.2)
    d1 = f1 + rng.normal(0.0, 0.05, len(years))
    d2 = f2 + rng.normal(0.0, 0.05, len(years))
    d3 = 0.5 * f1 + 0.5 * f2 + rng.normal(0.0, 0.05, len(years))
    donors = np.column_stack([d1, d2, d3])

    # Treated matches 0.7 * d1 + 0.3 * d2 pre-1990, then gets +4.5 ppm shock post-1990
    treated = 0.7 * d1 + 0.3 * d2 + np.where(np.asarray(years) >= 1990, 4.5, 0.0)
    sc = fit_synthetic_control(years, treated.tolist(), donors, ["d1", "d2", "d3"], event_year=1990, treated_label="shock_word")
    assert sc.pre_rmspe < 0.25
    assert abs(sc.mean_post_treatment_gap - 4.5) < 0.5
    assert sc.post_to_pre_rmspe_ratio > 15.0
    assert sc.placebo_rank_p_value <= 0.25


def test_adaptive_conformal_and_permutation_entropy() -> None:
    rng = np.random.default_rng(77)
    n = 120
    shift = np.concatenate([rng.normal(0.0, 0.5, 60), rng.normal(0.0, 2.2, 60)])
    yp = np.zeros(n)
    aci = run_adaptive_conformal_intervals(shift.tolist(), yp.tolist(), alpha_target=0.10, gamma=0.08, window_size=15)
    assert 0.80 <= aci.empirical_coverage <= 0.99

    mono = np.arange(50, dtype=float)
    assert permutation_entropy(mono.tolist(), order_m=3) < 0.05
    noise = rng.normal(0.0, 1.0, 120)
    cx = analyze_trajectory_complexity(noise.tolist())
    assert cx["perm_entropy_m3"] > 0.75
