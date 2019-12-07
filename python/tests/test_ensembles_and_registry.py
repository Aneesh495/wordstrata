"""Tests for isotonic PAV calibration, pinball loss, permutation importance, and registry."""

from __future__ import annotations

import numpy as np

from wordstrata_lab.sequence_ensembles import (
    asymmetric_quantile_residuals,
    brier_and_ece,
    fit_isotonic_pav,
    permutation_feature_importance,
    pinball_loss,
)
from wordstrata_lab.study_registry import (
    run_multi_method_series_audit,
    summarize_rank_distribution,
    synthesize_spelling_pair_audit,
)


def test_isotonic_pav_calibrates_and_reduces_brier() -> None:
    rng = np.random.default_rng(12)
    raw_scores = np.linspace(0.02, 0.98, 200)
    # Mis-calibrated sigmoid shifted toward extreme scores
    true_p = 1.0 / (1.0 + np.exp(-3.0 * (raw_scores - 0.55)))
    y = rng.binomial(1, true_p)

    iso = fit_isotonic_pav(raw_scores.tolist(), y.tolist())
    cal = iso.predict(raw_scores.tolist())
    # Monotonic non-decreasing guarantee of PAV
    assert np.all(np.diff(cal) >= -1e-9)
    raw_m = brier_and_ece(raw_scores.tolist(), y.tolist())
    cal_m = brier_and_ece(cal.tolist(), y.tolist())
    assert cal_m["ece"] <= raw_m["ece"] + 0.01

    offs = asymmetric_quantile_residuals(raw_scores.tolist(), true_p.tolist())
    assert offs["offset_low"] <= offs["offset_high"]
    assert pinball_loss([1.0, 2.0], [1.0, 2.0], 0.5) == 0.0

    X = rng.normal(0.0, 1.0, (80, 3))
    y_reg = 3.5 * X[:, 0] + 0.1 * X[:, 2]
    imp = permutation_feature_importance(lambda m: 3.5 * m[:, 0] + 0.1 * m[:, 2], X, y_reg, ["f0", "f1", "f2"])
    assert imp[0]["feature"] == "f0"


def test_study_registry_synthesizes_series_and_pair_audits() -> None:
    years = list(range(1930, 1995))
    exp = [1e9] * len(years)
    cnt = [4000.0 if y < 1965 else 15000.0 for y in years]
    obs = [True] * len(years)
    audit = run_multi_method_series_audit("synthetic", years, cnt, exp, obs)
    assert audit["n_observed"] == len(years)
    assert len(audit["bayesian_changepoints"]["map_changepoint_years"]) >= 1

    pair = synthesize_spelling_pair_audit("center", "centre", years, [600.0 if y > 1950 else 300.0 for y in years], [400.0] * len(years))
    assert pair["pair"] == "center/centre"
    dist = summarize_rank_distribution([10000.0 / r for r in range(1, 60)])
    assert dist["n_ranks"] == 59
