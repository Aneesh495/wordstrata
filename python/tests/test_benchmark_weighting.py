"""Literal grouped forecast controls and actual walk-forward report."""
from fractions import Fraction
from itertools import product
import numpy as np
import pytest
from wordstrata_lab.model_benchmarks import decade_weighted_error_contrast, run_walk_forward_benchmark


def test_decade_weighting_exact_reversal_and_literal_oracle():
    for sizes in product(range(1, 4), repeat=3):
        for ds in product(range(-2, 3), repeat=3):
            years, candidate, baseline, deltas = [], [], [], []
            for i, (n, d) in enumerate(zip(sizes, ds)):
                years.extend(range(1900 + i * 10, 1900 + i * 10 + n))
                candidate.extend([max(d, 0)] * n)
                baseline.extend([max(-d, 0)] * n)
                deltas.extend([d] * n)
            result = decade_weighted_error_contrast(years, [0] * len(years), candidate, baseline)
            pooled = Fraction(sum(deltas), len(deltas))
            equal = Fraction(sum(ds), 3)
            assert result["observed_year_weighted_mae_delta"] == float(pooled)
            assert result["equal_observed_decade_mae_delta"] == float(equal)
            assert result["strict_direction_reversal"] == (pooled * equal < 0)
            assert [g["observed_targets"] for g in result["by_decade"]] == list(sizes)


def test_actual_walk_forward_scores_include_paired_decade_contrasts():
    years = sorted(list(range(1900, 1920)) + list(range(1920, 1929))
                   + [1930, 1934] + list(range(1940, 1948)))
    values = [1 + 0.002 * (y - 1900) + 0.1 * np.sin(y / 5) for y in years]
    result = run_walk_forward_benchmark(years, values, [True] * len(years), min_train_len=20)
    assert len(result) == 4
    base = next(x for x in result if x["model_name"] == "persistence")
    assert base["mae_weighting_sensitivity"]["observed_year_weighted_mae_delta"] == 0
    assert base["mae_weighting_sensitivity"]["equal_observed_decade_mae_delta"] == 0
    for row in result:
        diagnostic = row["mae_weighting_sensitivity"]
        assert [g["observed_targets"] for g in diagnostic["by_decade"]] == [9, 2, 8]
        assert diagnostic["observed_year_weighted_mae_delta"] == pytest.approx(
            row["mae"] - base["mae"], abs=1.1e-5)
        assert diagnostic["equal_observed_decade_mae_delta"] == pytest.approx(
            sum(g["mean_absolute_error_delta"] for g in diagnostic["by_decade"]) / 3)
    with pytest.raises(ValueError):
        decade_weighted_error_contrast([1900], [0], [float("nan")], [1])
