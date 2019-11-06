"""Unit tests for temporal PPMI/Procrustes embeddings, bias simulator, and calibration SVGs."""

from __future__ import annotations

from pathlib import Path

from wordstrata_lab.bias_reprint_sim import simulate_corpus_artifacts
from wordstrata_lab.calibration_plots import (
    render_changepoint_posterior_svg,
    render_conformal_calibration_svg,
)
from wordstrata_lab.lexical_embeddings import align_and_measure_drift, build_ppmi_svd_embeddings


def test_ppmi_procrustes_detects_higher_drift_for_shifted_target() -> None:
    early_docs = []
    late_docs = []
    for i in range(30):
        early_docs.append((1900 + i, ["the", "royal", "carriage", "road", "horse", "cloud", "rain", "wind"]))
        early_docs.append((1900 + i, ["the", "steam", "engine", "coal", "rail", "science", "method", "data"]))
        late_docs.append((1980 + i, ["the", "royal", "carriage", "road", "horse", "science", "method", "data"]))
        late_docs.append((1980 + i, ["the", "distributed", "cloud", "server", "network", "compute", "storage", "data"]))

    va, vecs_a, ca = build_ppmi_svd_embeddings(early_docs, vocab_size=40, embed_dim=8, year_min=1890, year_max=1940, extra_vocab=("cloud", "royal"))
    vb, vecs_b, cb = build_ppmi_svd_embeddings(late_docs, vocab_size=40, embed_dim=8, year_min=1970, year_max=2020, extra_vocab=("cloud", "royal"))

    res = align_and_measure_drift(va, vecs_a, ca, vb, vecs_b, cb, target_terms=("cloud", "royal"))
    by_term = {r.term: r for r in res}
    assert "cloud" in by_term and "royal" in by_term
    assert by_term["cloud"].cosine_drift > by_term["royal"].cosine_drift


def test_bias_reprint_sim_debiased_recovers_slope() -> None:
    rep = simulate_corpus_artifacts(true_rate_ppm=28.0, true_slope_ppm_per_yr=0.09, seed=123)
    assert abs(rep.debiased_slope_ppm_per_year - rep.true_latent_slope_ppm_per_year) < abs(
        rep.naive_observed_slope_ppm_per_year - rep.true_latent_slope_ppm_per_year
    )
    assert rep.ocr_leakage_bias_fraction > 0.05


def test_calibration_svgs_render_valid_xml(tmp_path: Path) -> None:
    cp_svg = render_changepoint_posterior_svg(
        {1960: 0.02, 1968: 0.15, 1970: 0.62, 1975: 0.03},
        "Posterior Break Mass",
        tmp_path / "cp.svg",
    )
    cal_svg = render_conformal_calibration_svg(
        [0.5, 0.8, 0.9, 0.95],
        [0.48, 0.81, 0.88, 0.94],
        "Conformal Reliability",
        tmp_path / "cal.svg",
    )
    assert "<rect" in cp_svg.read_text(encoding="utf-8")
    assert "<polyline" in cal_svg.read_text(encoding="utf-8")
