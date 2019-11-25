"""Tests for Bai-Perron structural breaks, spectral periodogram/SSA, and panel FE."""

from __future__ import annotations

import numpy as np

from wordstrata_lab.panel_econometrics import fit_twoway_within_fe, oaxaca_blinder_twofold
from wordstrata_lab.seasonal_spectral import analyze_periodogram_and_ssa
from wordstrata_lab.structural_breaks import detect_bai_perron_breaks


def test_bai_perron_recovers_multiple_planted_breaks() -> None:
    rng = np.random.default_rng(14)
    years = list(range(1900, 1990))
    vals = []
    for y in years:
        if y < 1930:
            vals.append(4.0 + rng.normal(0.0, 0.25))
        elif y < 1960:
            vals.append(12.0 + rng.normal(0.0, 0.25))
        else:
            vals.append(22.0 + rng.normal(0.0, 0.25))

    res = detect_bai_perron_breaks(years, vals, max_breaks=3, min_segment_len=8)
    assert res.sup_f_stat > 50.0
    assert len(res.optimal_breaks) == 2
    assert any(abs(b - 1930) <= 2 for b in res.optimal_breaks)
    assert any(abs(b - 1960) <= 2 for b in res.optimal_breaks)
    assert res.max_cusum_abs > 0.5


def test_spectral_periodogram_identifies_quadrennial_election_cycle() -> None:
    rng = np.random.default_rng(55)
    years = list(range(1900, 2000))
    t = np.arange(len(years), dtype=float)
    # 4-year electoral rhythm superposed on slow linear trend
    y = 10.0 + 0.05 * t + 3.2 * np.sin(2.0 * np.pi * t / 4.0) + rng.normal(0.0, 0.25, len(t))
    spec = analyze_periodogram_and_ssa(years, y.tolist())
    assert spec.dominant_period_years is not None
    assert abs(spec.dominant_period_years - 4.0) < 0.35
    assert spec.fishers_g_p_approx < 0.05
    assert spec.ssa_first_component_r2 > 0.45


def test_twoway_panel_fe_and_oaxaca_blinder() -> None:
    rng = np.random.default_rng(108)
    ents, yrs, x_tr, y_out = [], [], [], []
    ent_fe = np.linspace(-1.5, 1.5, 10)
    yr_fe = np.linspace(0.0, 1.0, 20)
    for i in range(10):
        for t in range(20):
            tr = 1.0 if (i >= 5 and t >= 10) else 0.0
            ents.append(i)
            yrs.append(1980 + t)
            x_tr.append(tr)
            y_out.append(ent_fe[i] + yr_fe[t] + 1.8 * tr + rng.normal(0.0, 0.08))

    fe = fit_twoway_within_fe(ents, yrs, y_out, x_tr)
    assert abs(fe.treatment_effect_beta - 1.8) < 0.1
    assert fe.within_r2 > 0.85

    Xa = rng.normal(1.0, 0.5, (60, 2))
    Xb = rng.normal(0.0, 0.5, (60, 2))
    ya = 2.0 + 1.5 * Xa[:, 0] + 0.5 * Xa[:, 1] + rng.normal(0.0, 0.1, 60)
    yb = 1.0 + 1.5 * Xb[:, 0] + 0.5 * Xb[:, 1] + rng.normal(0.0, 0.1, 60)
    ob = oaxaca_blinder_twofold(Xa, ya, Xb, yb)
    assert ob.raw_gap_a_minus_b > 2.0
    assert ob.endowment_component > 1.5
    assert ob.coefficient_component > 0.20
