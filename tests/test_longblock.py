import unittest

import numpy as np


class LongBlockTests(unittest.TestCase):
    def test_labels_are_after_anchor_and_end_at_eos(self):
        from tuning.longblock import targets

        y = targets([11, 12, 13, 14, 248044, 16], 1, 12)
        self.assertEqual(y.tolist(), [13, 14] + [-1] * 13)
        with self.assertRaises(ValueError):
            targets([1, 2], 0, 2)
        self.assertEqual(targets(range(22), 0, 0).tolist(), list(range(1, 16)))

    def test_extension_only_appends_masks_and_positions(self):
        import mlx.core as mx

        from tuning.longblock import extend

        x = mx.array([[[42]] + [[99]] * 7])
        kv = mx.zeros((1, 2))
        values, cache, positions = extend((x, kv, 100 + mx.arange(8)[None, :]))
        self.assertIs(kv, cache)
        self.assertEqual(values.tolist(), [[[42]] + [[99]] * 15])
        self.assertEqual(positions.tolist(), [list(range(100, 116))])

    def test_long_budget_requires_correct_prefix(self):
        from tuning.prefix import keep

        p = np.zeros((1, 15, 16, 16), dtype=np.float32)
        p[:, :, :, 0] = 1
        pool = np.arange(1, 241).reshape(1, 15, 16)
        truth = pool[..., 0].copy()
        self.assertEqual(keep(pool, p, truth).item(), 8)
        self.assertEqual(keep(pool, p, truth, slots=15).item(), 16)
        truth[0, 8] = -1
        self.assertEqual(keep(pool, p, truth, slots=15).item(), 9)
        with self.assertRaises(ValueError):
            keep(pool[:, :7], p[:, :7], truth, slots=15)
