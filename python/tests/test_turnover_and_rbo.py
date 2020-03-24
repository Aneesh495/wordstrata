"""Unit tests for Rank-Biased Overlap and vocabulary churn trajectories."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wordstrata_lab.dialect_divergence import (
    analyze_regional_convergence,
    hellinger_divergence,
)
from wordstrata_lab.turnover_rbo import (
    compute_era_churn_trajectory,
    compute_rbo_extrapolated,
)


def test_rbo_and_churn_trajectory() -> None:
    top_us = ["the", "of", "and", "computer", "program", "freedom"]
    top_gb = ["the", "of", "and", "programme", "freedom", "colour"]
    m_same = compute_rbo_extrapolated(top_us, top_us, persistence_p=0.85)
    m_diff = compute_rbo_extrapolated(top_us, top_gb, persistence_p=0.85)
    assert abs(m_same.rbo_ext - 1.0) < 1e-4
    assert 0.5 < m_diff.rbo_ext < 0.99

    churn = compute_era_churn_trajectory(
        ["1900", "1950", "2000"],
        [{"a", "b", "c"}, {"b", "c", "d", "e"}, {"c", "e", "f", "g"}],
    )
    assert len(churn.era_labels) == 2
    assert 0.0 < churn.mean_turnover_rate < 1.0

    assert hellinger_divergence([0.8, 0.2], [0.8, 0.2]) == 0.0
    yrs = list(range(1950, 2000))
    rep = analyze_regional_convergence(
        "color/colour",
        yrs,
        [95.0] * len(yrs),
        [5.0] * len(yrs),
        [10.0 + 0.8 * i for i in range(len(yrs))],
        [90.0 - 0.8 * i for i in range(len(yrs))],
    )
    assert rep.net_convergence_delta < 0.0
    assert rep.americanization_slope_per_decade > 0.05
