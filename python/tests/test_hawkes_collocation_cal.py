"""Tests for collocation drift JSD, Poisson-Hawkes burst contagion, and DM/CRPS/PIT scoring."""

from __future__ import annotations

import numpy as np

from wordstrata_lab.calibration_diagnostics import (
    diebold_mariano_test,
    gaussian_crps,
    pit_uniformity_ks,
    winkler_interval_score,
)
from wordstrata_lab.collocation_drift import compare_collocation_eras
from wordstrata_lab.neural_hawkes import fit_discrete_hawkes, simulate_discrete_hawkes


def test_collocation_era_drift_detects_context_shift() -> None:
    early = [["heavy", "cloud", "rain", "storm", "wind", "sky"]] * 15
    late = [["distributed", "cloud", "compute", "server", "storage", "api"]] * 15
    rep = compare_collocation_eras(early, late, "cloud", window=2, min_pair_count=2)
    assert rep.context_jsd > 0.95
    assert rep.early_top_pmi[0][0] in {"heavy", "rain", "storm"}
    assert rep.late_top_pmi[0][0] in {"distributed", "compute", "server"}


def test_hawkes_recovers_self_exciting_burst_vs_poisson() -> None:
    counts = simulate_discrete_hawkes(n_years=110, mu=3.0, alpha=0.30, beta=0.45, seed=31)
    years = list(range(1900, 1900 + len(counts)))
    fit = fit_discrete_hawkes(years, counts)
    assert fit.converged
    assert fit.branching_ratio > 0.25
    assert fit.aic_improvement > 10.0


def test_diebold_mariano_winkler_crps_and_pit() -> None:
    rng = np.random.default_rng(707)
    y = rng.normal(10.0, 1.0, 80)
    good = y + rng.normal(0.0, 0.2, 80)
    bad = y + rng.normal(0.0, 1.5, 80)
    dm = diebold_mariano_test(y.tolist(), good.tolist(), bad.tolist(), horizon_h=1)
    assert dm.dm_stat < -3.0
    assert dm.skill_score > 0.7

    wk = winkler_interval_score(y.tolist(), (y - 1.0).tolist(), (y + 1.0).tolist(), alpha=0.2)
    assert wk["empirical_coverage"] == 1.0
    assert gaussian_crps(y.tolist(), good.tolist(), [0.2] * 80) < gaussian_crps(y.tolist(), bad.tolist(), [1.5] * 80)
    pit = pit_uniformity_ks(y.tolist(), np.full(80, 10.0).tolist(), np.full(80, 1.0).tolist())
    assert pit["pit_ks_p_value"] > 0.05


def test_winkler_rejects_malformed_intervals() -> None:
    bad = [
        ([0., 1.], [0.], [1., 2.], 0.2),
        ([0.], [2.], [1.], 0.2),
        ([float("nan")], [0.], [1.], 0.2),
        ([0.], [0.], [float("inf")], 0.2),
        ([[0.]], [[0.]], [[1.]], 0.2),
        ([0.], [0.], [1.], 0.0),
        ([0.], [0.], [1.], 1.0),
        ([0.], [0.], [1.], float("nan")),
        ([], [0.], [1.], 0.2),
    ]
    for args in bad:
        try:
            winkler_interval_score(*args)
        except ValueError:
            continue
        raise AssertionError(f"accepted malformed prediction interval: {args}")


def test_winkler_known_penalty_and_empty() -> None:
    assert winkler_interval_score([0., 2., 4.], [1., 1., 1.], [3., 3., 3.], 0.5) == {
        "winkler_score": 4.66667, "empirical_coverage": 0.3333, "mean_width": 2.0,
    }
    assert winkler_interval_score([], [], []) == {
        "winkler_score": 0.0, "empirical_coverage": 0.0, "mean_width": 0.0,
    }
