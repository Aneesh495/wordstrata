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

    def test_native_block_expansion_matches_literal_seeded_rng_state(self):
        for n in (1, 2, 7, 31, 128, 1025):
            for block in (1, 2, 3, 7, 32, 129, 2048):
                for seed in (0, 7, 2026):
                    old_rng = np.random.default_rng(seed)
                    new_rng = np.random.default_rng(seed)
                    L = min(n, block)
                    starts = old_rng.integers(0, max(1, n-L+1), size=int(np.ceil(n/float(L))))
                    expected = np.concatenate([np.arange(s,s+L,dtype=int) for s in starts])[:n]
                    got = moving_block_bootstrap_indices(n,block,new_rng)
                    np.testing.assert_array_equal(got, expected)
                    self.assertEqual(got.dtype, expected.dtype)
                    self.assertEqual(new_rng.bit_generator.state, old_rng.bit_generator.state)

    def test_paired_native_large_short_block_expansion(self):
        import time
        import statistics
        import tracemalloc
        n = 65536
        for block in (1, 8, 1024):
            def old():
                rng = np.random.default_rng(183)
                starts = rng.integers(0, n-block+1, size=int(np.ceil(n/float(block))))
                return np.concatenate([np.arange(s,s+block,dtype=int) for s in starts])[:n]
            def new():
                return moving_block_bootstrap_indices(n,block,np.random.default_rng(183))
            expected = old()
            np.testing.assert_array_equal(new(), expected)
            times, peaks = [[],[]], [[],[]]
            for rep in range(3):
                for side in ((0,1) if rep % 2 == 0 else (1,0)):
                    tracemalloc.start()
                    start = time.perf_counter()
                    got = (old,new)[side]()
                    times[side].append((time.perf_counter()-start)*1000)
                    peaks[side].append(tracemalloc.get_traced_memory()[1])
                    tracemalloc.stop()
                    np.testing.assert_array_equal(got, expected)
            print(f"BLOCK {n}/{block}: {int(np.ceil(n/float(block)))} per-block arrays -> 0, "
                  f"peak traced bytes {min(peaks[0])} -> {min(peaks[1])}; "
                  f"paired {statistics.median(times[0]):.3f} -> {statistics.median(times[1]):.3f} ms")
