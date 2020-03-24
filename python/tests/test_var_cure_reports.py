"""Unit tests for VAR/IRF/FEVD, Kaplan-Meier Mixture-Cure survival, and thesis report builder."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wordstrata_lab.report_builder import write_extended_study_reports
from wordstrata_lab.survival_cure import (
    cohort_persistence_from_series,
    fit_weibull_mixture_cure,
    kaplan_meier_censored,
)
from wordstrata_lab.var_irf import (
    bootstrap_var_irf,
    compute_orthogonal_irf,
    fit_var_p,
    forecast_error_variance_decomposition,
)


def test_var_irf_and_fevd_stability() -> None:
    rng = np.random.default_rng(12)
    t_len = 80
    x = np.zeros((t_len, 2), dtype=np.float64)
    for t in range(1, t_len):
        eps = rng.normal(0.0, 0.25, size=2)
        x[t, 0] = 0.55 * x[t - 1, 0] + eps[0]
        x[t, 1] = 0.35 * x[t - 1, 0] + 0.45 * x[t - 1, 1] + eps[1]
    fit = fit_var_p(x, ["us", "gb"], lags=2)
    assert fit.stable_max_eigen_mod < 1.0
    raw, cum = compute_orthogonal_irf(fit, 0, 1, horizon=6)
    assert raw.shape == (7,)
    assert cum[-1] > 0.0
    fevd = forecast_error_variance_decomposition(fit, horizon=6)
    row_sums = [sum(r) for r in fevd["fevd_matrix"]]
    assert all(abs(s - 1.0) < 1e-3 for s in row_sums)
    irf_summary = bootstrap_var_irf(x, ["us", "gb"], "us", "gb", lags=1, horizon=4, n_boot=20)
    assert len(irf_summary.point_irf) == 5
    assert all(lo <= hi for lo, hi in zip(irf_summary.ci90_low, irf_summary.ci90_high))


def test_kaplan_meier_and_mixture_cure_separation() -> None:
    durations = [3, 5, 7, 10, 40, 40, 42, 45, 50, 55]
    events = [True, True, True, True, False, False, False, False, False, False]
    steps = kaplan_meier_censored(durations, events)
    assert steps[0].survival_prob < 1.0
    assert steps[-1].survival_prob == 0.6

    cure = fit_weibull_mixture_cure(durations, events)
    assert 0.3 <= cure.cured_fraction <= 0.85
    assert cure.median_susceptible_half_life > 0.0

    # Series payload wrapper
    fake_series = []
    for idx in range(6):
        pts = [{"year": y, "status": "observed", "ppm": 1.2} for y in range(1980, 1988 + idx * 3)]
        pts.extend({"year": y, "status": "censored_below_threshold"} for y in range(1988 + idx * 3, 2020))
        fake_series.append({"query": f"term_{idx}", "series": pts})
    out = cohort_persistence_from_series(fake_series, threshold_ppm=0.5)
    assert out["n_subjects"] == 6
    assert out["cure_fit"] is not None


def test_extended_report_builder_writes_thesis_and_studies(tmp_path: pathlib.Path) -> None:
    bundle = {
        "run_id": "unit-01",
        "profile": "smoke",
        "executable_commit": "deadbeef",
        "lexicon_manifest": {"lexicon_sha256": "a" * 64, "manifest": {"entry_count": 260030}},
        "available_corpora": ["eng-us-2020", "eng-gb-2020"],
        "hypotheses_fdr": [
            {
                "hypothesis_id": "H01",
                "statement": "US vs GB divergence",
                "effect_size": 0.65,
                "ci95_low": 0.4,
                "ci95_high": 0.9,
                "raw_p_value": 1e-4,
                "bh_q_value": 2e-4,
                "rejected_bh_05": True,
            }
        ],
        "sequence_learning": {"ablations": []},
        "extended_studies": {
            "state_space_trends": [
                {
                    "term": "computer",
                    "corpus": "eng-gb-2020",
                    "observed_years": 60,
                    "log_likelihood": -120.5,
                    "final_smoothed_ppm": 45.2,
                    "final_slope_ppm_per_yr": 0.4,
                }
            ],
            "mixture_cure_survival": {
                "cure_fit": {
                    "cured_fraction": 0.72,
                    "n_subjects": 12,
                    "median_susceptible_half_life": 9.5,
                    "weibull_shape_k": 1.2,
                }
            },
        },
    }
    written = write_extended_study_reports(tmp_path, bundle)
    assert len(written) == 4
    thesis_text = (tmp_path / "docs" / "THESIS.md").read_text(encoding="utf-8")
    assert "Wordstrata Diachronic Corpus Thesis" in thesis_text
    assert "computer" in thesis_text
    assert "\u2014" not in thesis_text
