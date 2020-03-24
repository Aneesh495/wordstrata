"""Tests for capitalization-shift homograph modeling and denominator epoch QA."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wordstrata_lab.corpus_qa import audit_denominator_epochs
from wordstrata_lab.homograph_disambig import (
    evaluate_homograph_case_shift,
    fit_beta_binomial_dispersion,
)


def test_homograph_capitonym_detects_case_shift() -> None:
    years = list(range(1960, 2020))
    total = np.full(len(years), 1000.0)
    # Lowercase share drops sharply after 1980 (e.g., capitalized proper entity surge)
    low = np.array([920.0 if y < 1985 else 380.0 for y in years])
    phi = fit_beta_binomial_dispersion(low, total)
    assert phi > 0.05
    rep = evaluate_homograph_case_shift("apple", years, low, total)
    assert rep.severe_capitonym_drift
    assert rep.crossover_year_50pct is not None
    assert rep.min_lowercase_share < 0.45


def test_denominator_epoch_qa_measures_wartime_contraction() -> None:
    rows = []
    for y in range(1915, 2016):
        base = 1e8 * np.exp(0.03 * (y - 1915))
        if 1940 <= y <= 1945:
            base *= 0.72  # 28% WWII print contraction
        elif 1924 <= y <= 1928:
            base *= 1.18
        rows.append({"year": y, "match_count": base})
    card = audit_denominator_epochs("eng-gb-2020", rows)
    assert card.qa_passed
    assert card.wwii_contraction_pct is not None and card.wwii_contraction_pct < -10.0
    assert card.total_years == 101
