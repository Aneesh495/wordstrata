"""Tests for time-series diagnostics, survival/S-curve models, cross-corpus concordance, and charts."""

from __future__ import annotations

import pathlib
import tempfile

import numpy as np

from wordstrata_lab.cross_corpus import (
    jensen_shannon_divergence,
    kitagawa_composition_decomposition,
    lins_concordance_correlation,
)
from wordstrata_lab.report_charts import generate_study_figures
from wordstrata_lab.survival_adoption import (
    fit_logistic_adoption_scurve,
    kaplan_meier_estimator,
)
from wordstrata_lab.time_series_diag import mann_kendall_sen, run_serial_diagnostics


def test_mann_kendall_sen_and_serial_diag() -> None:
    years = np.arange(1900, 1960, dtype=np.int32)
    vals = 10.0 + 0.5 * (years - 1900)  # +5.0 per decade exact
    mk = mann_kendall_sen(years, vals, np.ones(len(years), dtype=bool))
    assert mk.p_value < 1e-6
    assert abs(mk.sen_slope_per_decade - 5.0) < 1e-6

    # Regime shift residual step at 1930
    resids = np.where(years < 1930, -1.0, 1.0)
    sd = run_serial_diagnostics(years, resids)
    assert sd.pettitt_cp_year is not None
    assert abs(sd.pettitt_cp_year - 1930) <= 3
    assert sd.ljung_box_p < 0.01


def test_kaplan_meier_and_logistic_scurve() -> None:
    km = kaplan_meier_estimator(np.array([5, 10, 10, 15, 20]), np.array([1, 1, 0, 1, 0]))
    assert km.events_observed == 3
    assert km.right_censored == 2
    assert km.median_survival_time == 15.0

    yrs = np.arange(1850, 2000, dtype=np.float64)
    y = 0.95 / (1.0 + np.exp(-0.08 * (yrs - 1920.0)))
    fit = fit_logistic_adoption_scurve(yrs, y, np.ones(len(yrs), dtype=bool))
    assert fit.converged
    assert abs(fit.midpoint_year_t0 - 1920.0) < 1.0
    assert fit.r_squared > 0.99


def test_concordance_jsd_kitagawa_and_svg_charts() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert abs(lins_concordance_correlation(x, x) - 1.0) < 1e-9
    assert jensen_shannon_divergence(x, x) < 1e-12

    kit = kitagawa_composition_decomposition(
        weights_era1=np.array([0.8, 0.2]),
        rates_era1=np.array([10.0, 50.0]),
        weights_era2=np.array([0.2, 0.8]),
        rates_era2=np.array([10.0, 50.0]),
    )
    assert abs(kit.within_genre_rate_effect) < 1e-9
    assert abs(kit.genre_composition_effect - 24.0) < 1e-9

    with tempfile.TemporaryDirectory() as td:
        bundle = {
            "run_id": "test-run",
            "spelling_pairs": [{"us_form": "color", "gb_form": "colour", "us_share_in_eng_us": 0.95, "gb_share_in_eng_gb": 0.92}],
            "ocr_medial_s_reports": [{"artifact_term": "beft", "clean_term": "best", "pre_1820_artifact_share": 0.12, "mid_1850_artifact_share": 0.01, "post_1900_artifact_share": 0.0001}],
            "count_models": [{"term": "pandemic", "corpus": "eng-gb-2020", "slope_per_decade": 0.2, "naive_zerofill_slope": 0.4}],
            "sequence_learning": {"ablations": [{"name": "primary_seed101", "evaluations": {"temporal_holdout": {"auroc": 0.81}}}]},
        }
        paths = generate_study_figures(bundle, pathlib.Path(td))
        assert len(paths) == 4
        assert all(p.read_text(encoding="utf-8").startswith("<svg") for p in paths)
