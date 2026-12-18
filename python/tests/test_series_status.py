"""Do not silently add a fifth observation state at the Rust/Python boundary."""
import unittest

import numpy as np

from wordstrata_lab.denominators import parse_series_arrays


class SeriesStatusTest(unittest.TestCase):
    def test_typo_is_not_unavailable(self):
        item = {"series": [{"year": 1882, "status": {"status": "unavialable"}}]}
        with self.assertRaisesRegex(ValueError, "1882.*unavialable"):
            parse_series_arrays(item)

    def test_existing_four_states_have_distinct_count_and_mask_contracts(self):
        item = {"series": [
            {"year": 1880, "status": {"status": "observed", "match_count": 5,
                                       "volume_count": 2, "ppm": 1.25}},
            {"year": 1881, "status": {"status": "censored_below_threshold"}},
            {"year": 1882, "status": {"status": "unavailable"}},
            {"year": 1883, "status": {"status": "measurable_zero"}},
        ]}
        years, matches, volumes, ppm, codes = parse_series_arrays(item)
        np.testing.assert_equal(years, [1880, 1881, 1882, 1883])
        np.testing.assert_equal(codes, [1, 0, -1, 2])
        np.testing.assert_equal(matches, [5.0, np.nan, np.nan, 0.0])
        np.testing.assert_equal(volumes, [2.0, np.nan, np.nan, 0.0])
        np.testing.assert_equal(ppm, [1.25, np.nan, np.nan, 0.0])
