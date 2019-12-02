"""Tests for scaling laws, Wright-Fisher spelling competition, and spike attribution."""

from __future__ import annotations

import numpy as np

from wordstrata_lab.anomaly_attribution import detect_and_attribute_spikes
from wordstrata_lab.distribution_laws import (
    compute_renyi_entropy_spectrum,
    fit_heaps_law,
    fit_zipf_mandelbrot_and_vuong,
)
from wordstrata_lab.spell_assimilation import fit_wright_fisher_selection


def test_zipf_mandelbrot_and_heaps_law_recovery() -> None:
    ranks = np.arange(1, 201, dtype=float)
    counts = 100000.0 / ((ranks + 3.5) ** 1.05)
    zm = fit_zipf_mandelbrot_and_vuong(counts.tolist())
    assert zm.aic_mandelbrot < zm.aic_pure_zipf
    assert abs(zm.mandelbrot_alpha - 1.05) < 0.15

    ns = [1e4, 1e5, 1e6, 1e7]
    vs = [12.0 * (n ** 0.54) for n in ns]
    hl = fit_heaps_law(ns, vs)
    assert abs(hl["beta_exponent"] - 0.54) < 0.01
    ent = compute_renyi_entropy_spectrum(counts.tolist())
    assert ent["q_0.0"] > ent["q_1.0"] > ent["q_2.0"] > ent["q_inf"]


def test_wright_fisher_spelling_selection_recovers_crossover() -> None:
    years = list(range(1850, 2000))
    t_dec = (np.asarray(years, dtype=float) - 1925.0) / 10.0
    # True crossover around 1925 with selection +0.35 / decade
    p_a = 1.0 / (1.0 + np.exp(-0.35 * t_dec))
    tot = np.full(len(years), 2000.0)
    fit = fit_wright_fisher_selection(years, (tot * p_a).tolist(), (tot * (1.0 - p_a)).tolist(), "color_vs_colour")
    assert abs(fit.selection_coef_per_decade - 0.35) < 0.03
    assert fit.crossover_year_50pct is not None
    assert abs(fit.crossover_year_50pct - 1925.0) < 2.0
    assert fit.replicator_r2 > 0.98


def test_anomaly_attribution_separates_diffuse_vs_concentrated_spikes() -> None:
    years = list(range(1900, 1960))
    ppm = np.full(len(years), 10.0)
    vc = np.full(len(years), 500.0)
    mc = np.full(len(years), 1500.0)  # mv = 3.0

    # Concentrated 1-year catalog spike (few volumes, huge match/volume jump)
    ppm[20] = 45.0
    mc[20] = 25000.0
    vc[20] = 520.0

    # Sustained diffuse multi-year cultural surge across many books
    for idx in (42, 43, 44):
        ppm[idx] = 42.0
        mc[idx] = 12000.0
        vc[idx] = 4000.0

    rep = detect_and_attribute_spikes(years, ppm.tolist(), mc.tolist(), vc.tolist())
    by_yr = {ev["year"]: ev for ev in rep["events"]}
    assert by_yr[1920]["attribution"] == "concentrated_reprint_or_ocr_spike"
    assert by_yr[1942]["attribution"] == "broad_volume_surge"
