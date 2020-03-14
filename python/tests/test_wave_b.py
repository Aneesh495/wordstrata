"""Tests for Politis-Romano bootstrap, Causal ITS, multi-test FWER/FDR, and ablations."""

from __future__ import annotations

import numpy as np

from wordstrata_lab.bootstrap_ci import run_stationary_block_bootstrap
from wordstrata_lab.causal_its import fit_interrupted_time_series
from wordstrata_lab.hypothesis_registry import (
    benjamini_yekutieli_qvalues,
    harmonic_mean_pvalue,
    holm_bonferroni_adjust,
    storey_pi0_and_qvalues,
)
from wordstrata_lab.ml_ablation_suite import run_systematic_ablations


def test_stationary_block_bootstrap_and_bca_interval() -> None:
    rng = np.random.default_rng(77)
    x = 5.0 + np.cumsum(rng.normal(0.0, 0.08, 60))
    res = run_stationary_block_bootstrap(x, lambda a: float(np.mean(a)), mean_block_length=5.0, n_replicates=120)
    assert res.percentile_ci95[0] <= res.point_estimate <= res.percentile_ci95[1]
    assert res.bca_ci95[0] <= res.bca_ci95[1]
    assert res.bootstrap_se > 0.0


def test_causal_its_recovers_step_and_slope_shift() -> None:
    rng = np.random.default_rng(123)
    years = list(range(1920, 2000))
    t_dec = (np.asarray(years) - 1960.0) / 10.0
    post = (np.asarray(years) >= 1960).astype(float)
    y = 4.0 + 0.3 * t_dec + 2.5 * post + 0.8 * np.maximum(t_dec, 0.0) + rng.normal(0.0, 0.15, len(years))

    its = fit_interrupted_time_series(years, y.tolist(), intervention_year=1960)
    assert abs(its.level_shift_beta2 - 2.5) < 0.45
    assert abs(its.slope_change_beta3_per_dec - 0.8) < 0.35
    assert its.p_value_level < 1e-4
    assert its.cumulative_excess > 40.0


def test_multiple_testing_registry_and_ablations() -> None:
    raw = [0.001, 0.015, 0.04, 0.45, 0.82]
    hb = holm_bonferroni_adjust(raw)
    by = benjamini_yekutieli_qvalues(raw)
    st = storey_pi0_and_qvalues(raw)
    hmp = harmonic_mean_pvalue(raw)
    assert hb[0] <= hb[1] <= hb[4] <= 1.0
    assert by[0] >= st["q_values"][0]
    assert 0.0 < hmp < 0.05

    years = list(range(1920, 2000))
    ppm = [2.0 + 0.3 * (y - 1920) + np.sin(y * 0.25) * 0.4 for y in years]
    abl = run_systematic_ablations(years, ppm, [True] * len(years))
    assert len(abl["ablations"]) == 3
