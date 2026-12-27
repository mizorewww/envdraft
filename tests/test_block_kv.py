import unittest

import numpy as np

from tuning.block_kv import common, selection


class ArchiveTest(unittest.TestCase):
    def test_prefix_ends_before_first_mismatch_or_cache_limit(self):
        a = np.array([3, 5, 2, 9])
        b = np.array([3, 5, 3, 9])
        self.assertEqual(common(a, b, 4), 2)
        self.assertEqual(common(a, b, 1), 1)
        self.assertEqual(common(a, a[:2], 4), 2)

    def test_only_valid_past_blocks(self):
        valid = np.ones(4096, bool)
        valid[7] = False
        scores = np.arange(1024, dtype=float)
        scores[1] = 1e6
        scores[-1] = 1e5
        idx = selection(valid, scores, 4096, 2, None)
        self.assertEqual(len(idx), 2047)
        np.testing.assert_array_equal(idx[:8], np.arange(2040, 2048))
        self.assertEqual(idx[8], 2057)
        self.assertEqual(idx[-1], 4095)
        valid[-5] = False
        with self.assertRaises(ValueError):
            selection(valid, scores, 4096, 2, None)

    def test_missing_history_keeps_recent_window(self):
        mask = np.arange(6144) >= 4097
        idx = selection(mask, np.arange(1536), 6144, 128, None)
        np.testing.assert_array_equal(idx, np.arange(4097, 6144))
        with self.assertRaises(ValueError):
            selection(mask, np.arange(1537), 6144, 128, None)
