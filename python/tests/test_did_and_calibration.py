"""Unit tests for TWFE Difference-in-Differences Event Study and MDE/BFDP null calibration."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wordstrata_lab.did_panel import fit_twfe_event_study
from wordstrata_lab.power_calibration import (
    audit_null_p_calibration,
    compute_mde_rate_shift,
    wakefield_bfdp,
)


def test_twfe_event_study_recovers_post_shock_and_parallel_pretrends() -> None:
    rng = np.random.default_rng(19)
    n_units = 10
    years = list(range(1980, 2005))
    treated = np.array([i < 5 for i in range(n_units)], dtype=bool)
    alpha_u = rng.normal(0.0, 0.5, size=n_units)
    gamma_t = np.linspace(0.0, 0.6, len(years))

    y = np.zeros((n_units, len(years)), dtype=np.float64)
    for u in range(n_units):
        for t_idx, yr in enumerate(years):
            eff = 1.4 if (treated[u] and yr >= 1995) else 0.0
            y[u, t_idx] = alpha_u[u] + gamma_t[t_idx] + eff + rng.normal(0.0, 0.08)

    res = fit_twfe_event_study(y, treated, years, treatment_year=1995, n_boot=60)
    assert res.parallel_trends_plausible
    assert abs(res.att_post_mean - 1.4) < 0.25
    assert res.wild_cluster_p_value < 0.05


def test_mde_shrinks_with_exposure_and_bfdp_calibration() -> None:
    m1 = compute_mde_rate_shift(baseline_ppm=1.0, denominator_tokens=1e7)
    m2 = compute_mde_rate_shift(baseline_ppm=1.0, denominator_tokens=1e9)
    assert m2.mde_log_rate < m1.mde_log_rate

    bf = wakefield_bfdp("H_strong", log_effect=0.6, se=0.08, prior_prob_true=0.3)
    assert bf.bfdp < 0.01

    rng = np.random.default_rng(101)
    unif = rng.uniform(0.0, 1.0, size=200)
    audit = audit_null_p_calibration(unif)
    assert audit.calibrated
    assert audit.genomic_inflation_lambda < 1.35
