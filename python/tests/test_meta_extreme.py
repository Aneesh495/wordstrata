"""Tests for DerSimonian-Laird meta-analysis and Peaks-Over-Threshold GPD tail fitting."""

from __future__ import annotations

import numpy as np

from wordstrata_lab.extreme_values import fit_peaks_over_threshold_gpd
from wordstrata_lab.meta_analysis import leave_one_out_sensitivity, run_random_effects_meta_analysis


def test_random_effects_meta_analysis_and_leave_one_out() -> None:
    effs = [0.22, 0.61, 0.45, 0.31]
    ses = [0.04, 0.05, 0.05, 0.06]
    res = run_random_effects_meta_analysis(effs, ses)
    assert res.cochran_q > 20.0
    assert res.i_squared_pct > 75.0
    assert res.random_se > res.fixed_se
    loo = leave_one_out_sensitivity(effs, ses, ["a", "b", "c", "d"])
    assert len(loo) == 4


def test_gpd_peaks_over_threshold_return_levels() -> None:
    rng = np.random.default_rng(88)
    # Heavy-tailed Pareto mixture simulating occasional lexical bursts
    bulk = rng.exponential(scale=1.0, size=140)
    tail_bursts = rng.pareto(a=2.5, size=25) * 4.0 + 3.0
    vals = np.concatenate([bulk, tail_bursts])
    gpd = fit_peaks_over_threshold_gpd(vals.tolist(), threshold_quantile=0.80)
    assert gpd.n_exceedances >= 25
    assert gpd.return_level_100yr > gpd.return_level_25yr > gpd.threshold_u


def test_meta_analysis_does_not_turn_invalid_errors_into_high_precision() -> None:
    valid = run_random_effects_meta_analysis([0.25, 0.35], [0.04, 0.06])
    mixed = run_random_effects_meta_analysis(
        [0.25, 30.0, -50.0, 0.35, 20.0, float("nan")],
        [0.04, -0.1, float("-inf"), 0.06, float("inf"), 0.05],
    )
    assert mixed.to_dict() == valid.to_dict()
    assert run_random_effects_meta_analysis([0.25], [0.0]).fixed_se == 1e-6


def test_meta_analysis_rejects_unaligned_effects_and_errors() -> None:
    import pytest

    with pytest.raises(ValueError, match="one standard error per effect"):
        run_random_effects_meta_analysis([0.1, 0.2, 0.3], [0.2])
