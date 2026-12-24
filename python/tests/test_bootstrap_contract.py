import unittest

import numpy as np

from wordstrata_lab.bootstrap_ci import run_stationary_block_bootstrap


class BootstrapContract(unittest.TestCase):
    def test_replicate_count_requires_sample_variance(self):
        with self.assertRaisesRegex(ValueError, 'at least two replicates'):
            run_stationary_block_bootstrap(np.arange(8), np.mean, n_replicates=1)

    def test_finite_block_length(self):
        for length in (float('nan'), float('inf'), 0.5):
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, 'mean block length'):
                run_stationary_block_bootstrap(np.arange(8), np.mean, mean_block_length=length, n_replicates=4)

    def test_nonfinite_statistic_does_not_produce_report(self):
        with self.assertRaisesRegex(ValueError, 'finite statistic'):
            run_stationary_block_bootstrap(np.arange(8), lambda _: float('nan'), n_replicates=4)

    def test_two_replicates_remain_finite(self):
        result = run_stationary_block_bootstrap(np.arange(8), np.mean, n_replicates=2)
        self.assertTrue(np.isfinite(result.bootstrap_se))
        self.assertEqual(result.n_replicates, 2)
