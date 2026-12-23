"""Ensure trend inference depends on chronological order, not input row order."""
import unittest

import numpy as np

from wordstrata_lab.time_series_diag import mann_kendall_sen


class ChronologicalTrendTests(unittest.TestCase):
    def test_shuffled_observations_have_identical_trend(self):
        years = np.array([1900, 1901, 1902, 1903, 1904, 1905])
        values = np.array([1., 2., 3., 4., 5., 6.])
        mask = np.ones(6, dtype=bool)
        order = np.array([5, 3, 1, 4, 2, 0])
        expected = mann_kendall_sen(years, values, mask)
        actual = mann_kendall_sen(years[order], values[order], mask[order])
        self.assertEqual(actual, expected)
        self.assertEqual(actual.s_stat, 15.)
        self.assertEqual(actual.sen_slope_per_decade, 10.)

    def test_duplicate_valid_years_rejected(self):
        years = np.array([1900, 1901, 1901, 1902, 1903, 1904])
        values = np.arange(6, dtype=float)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            mann_kendall_sen(years, values, np.ones(6, dtype=bool))

    def test_excluded_duplicate_year_is_not_an_observation(self):
        years = np.array([1900, 1901, 1901, 1902, 1903, 1904])
        values = np.array([0., 1., 99., 2., 3., 4.])
        mask = np.array([True, True, False, True, True, True])
        self.assertEqual(mann_kendall_sen(years, values, mask).sen_slope_per_decade, 10.)
