import unittest

import numpy as np

from tuning.short_view import allocations, compress


class ShortViewTest(unittest.TestCase):
    def test_allocation_chronology_with_missing_archive(self):
        end = 4097
        valid = np.ones(end, dtype=bool)
        valid[:19] = False
        scores = -np.arange(end // 4)
        selected = allocations(valid, scores, end, None)
        self.assertEqual(next(iter(selected)), "blocks383")
        for key, idx in selected.items():
            count = int(key.removeprefix("blocks"))
            self.assertEqual(len(idx), 2047)
            self.assertTrue(valid[idx].all())
            self.assertTrue((np.diff(idx) > 0).all())
            self.assertEqual(idx[0], 20)
            tail = 2047 - 4 * count
            np.testing.assert_array_equal(idx[-tail:], np.arange(end - tail, end))

    def test_window_limit_and_chronology(self):
        for end in (2047, 2048, 4095, 4096, 4097, 4098):
            valid = np.ones(end, dtype=bool)
            scores = -np.arange(end // 4)
            for width in (512, 1024):
                count = width * 3 // 16
                idx = compress(valid, scores, end, width, count)
                self.assertEqual(len(idx), width - 1)
                self.assertGreaterEqual(idx[0], end - 2047)
                self.assertTrue((np.diff(idx) > 0).all())
                tail = width - 1 - 4 * count
                np.testing.assert_array_equal(idx[-tail:], np.arange(end - tail, end))
                old = compress(valid, scores, end, width, count, archive=True)
                self.assertEqual(old[0], 0)

    def test_holes_or_uncommitted_positions(self):
        valid = np.ones(4101, dtype=bool)
        valid[:500] = False
        scores = -np.arange(len(valid) // 4)
        old = compress(valid, scores, len(valid), 1024, 192, archive=True)
        self.assertEqual(old[0], 500)
        valid[-1] = False
        with self.assertRaises(ValueError):
            compress(valid, scores, len(valid), 1024, 192)
        with self.assertRaises(ValueError):
            compress(valid, scores, len(valid) - 8, 1024, 192)
