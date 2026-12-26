"""Independent exact-score witnesses for binary forecast grouping."""
from fractions import Fraction
from itertools import product

import pathlib
import sys
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wordstrata_lab.calibration_diagnostics import binary_reliability_by_value


def test_equal_probability_groups_reconstruct_direct_rational_score():
    for rows in product(tuple(product(range(5), (0, 1))), repeat=3):
        p = [k/4 for k, _ in rows]
        y = [v for _, v in rows]
        exact = sum((Fraction(k, 4)-v)**2 for k, v in rows)/len(rows)
        report = binary_reliability_by_value(p, y)
        assert report.brier_score == pytest.approx(float(exact), abs=1e-14)
        assert report.reliability-report.resolution+report.uncertainty == pytest.approx(float(exact), abs=1e-14)
        assert report == binary_reliability_by_value(p[::-1], y[::-1])


def test_neighboring_values_remain_distinct_and_counts_preserved():
    p = [0.0, 0.0, 0.25, np.nextafter(0.25, 1.0)]
    r = binary_reliability_by_value(p, [0, 0, 0, 1])
    assert [g.observations for g in r.groups] == [2, 1, 1]
    assert [g.positive_count for g in r.groups] == [0, 0, 1]
    assert len(r.groups) == 3


@pytest.mark.parametrize("p,y", [([], []), ([0.5], []), ([float("nan")], [0]), ([0.5], [0.5]), ([1.1], [1])])
def test_rejects_invalid_probability_studies(p, y):
    with pytest.raises(ValueError):
        binary_reliability_by_value(p, y)
