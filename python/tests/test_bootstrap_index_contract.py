import unittest
import numpy as np
from wordstrata_lab.bootstrap_ci import stationary_bootstrap_indices,moving_block_bootstrap_indices

class BootstrapIndexContract(unittest.TestCase):
    def test_invalid_stationary_length_and_empty_series(self):
        for n,length in [(8,float("nan")),(8,float("inf")),(8,.5),(0,2),(True,2)]:
            with self.subTest(n=n,length=length), self.assertRaisesRegex(ValueError,"bootstrap"):
                stationary_bootstrap_indices(n,length,np.random.default_rng(1))
    def test_invalid_moving_block_length_and_empty_series(self):
        for n,length in [(8,0),(8,-1),(8,1.5),(0,2),(8,True)]:
            with self.subTest(n=n,length=length), self.assertRaisesRegex(ValueError,"bootstrap"):
                moving_block_bootstrap_indices(n,length,np.random.default_rng(1))
    def test_valid_integer_support_and_full_block(self):
        for method in (stationary_bootstrap_indices,moving_block_bootstrap_indices):
            idx=method(np.int64(8),np.int64(3),np.random.default_rng(1))
            self.assertEqual(len(idx),8)
            self.assertTrue(np.all((0<=idx)&(idx<8)))
        np.testing.assert_array_equal(moving_block_bootstrap_indices(8,12,np.random.default_rng(1)),np.arange(8))
