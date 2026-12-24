"""Audited corpus count totals must not round large integer exposures."""
import unittest
from wordstrata_lab.denominators import audit_denominator_series


class ExactDenominatorTests(unittest.TestCase):
    def test_counts_preserve_integer_precision(self):
        rows = [
            {"year": 1880, "match_count": 2**53 + 1, "volume_count": 2**53 + 3},
            {"year": 2000, "match_count": 2, "volume_count": 2},
        ]
        report = audit_denominator_series("large", rows)
        self.assertEqual(report.total_tokens_sum, 2**53 + 3)
        self.assertEqual(report.total_volumes_sum, 2**53 + 5)
        self.assertAlmostEqual(report.pre_1900_share + report.post_2000_share, 1.0)

    def test_empty_and_zero_counts(self):
        report = audit_denominator_series("empty", [])
        self.assertEqual((report.total_tokens_sum, report.total_volumes_sum), (0, 0))
        report = audit_denominator_series("zero", [
            {"year": 1900, "match_count": 0, "volume_count": 0}
        ])
        self.assertEqual((report.total_tokens_sum, report.total_volumes_sum), (0, 0))
        self.assertEqual(report.zero_denominator_years, [1900])
