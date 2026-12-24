"""Causal prediction-band and finite-rank support controls."""
import unittest
from wordstrata_lab.conformal_seq import run_adaptive_conformal_intervals

class AciSupportTests(unittest.TestCase):
    def test_first_band_does_not_use_unseen_outcome(self):
        a=run_adaptive_conformal_intervals([0.,1.,2.,3.,4.,5.],[0.]*6)
        b=run_adaptive_conformal_intervals([100.,1.,2.,3.,4.,5.],[0.]*6)
        self.assertEqual((a.lower_bounds[0],a.upper_bounds[0]),
                         (b.lower_bounds[0],b.upper_bounds[0]))
        self.assertFalse(a.finite_rank_supported_flags[0])
        self.assertFalse(b.finite_rank_supported_flags[0])

    def test_unsupported_windows_explicit_in_report(self):
        result=run_adaptive_conformal_intervals([0.]*15,[0.]*15,
                                                alpha_target=.05,gamma=.0001,window_size=4)
        summary=result.to_dict()
        self.assertEqual(summary["finite_rank_supported_steps"],0)
        self.assertEqual(summary["unsupported_steps"],15)
        self.assertIsNone(summary["supported_empirical_coverage"])
        self.assertEqual(len(result.covered_flags),15)

    def test_finite_rank_support_and_validation(self):
        result=run_adaptive_conformal_intervals([0.]*30,[0.]*30,
                                                alpha_target=.2,gamma=.0001,window_size=20)
        self.assertGreater(result.to_dict()["finite_rank_supported_steps"],0)
        for kwargs in ({"window_size":0},{"alpha_target":1},{"gamma":0}):
            with self.assertRaises(ValueError):
                run_adaptive_conformal_intervals([0.]*6,[0.]*6,**kwargs)
