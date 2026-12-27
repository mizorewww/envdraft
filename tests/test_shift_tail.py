import unittest

import mlx.core as mx
import numpy as np

from bench.lattice import EOS
from tuning.shift_tail import propose
from tuning.stack import causal_window


class ShiftTail(unittest.TestCase):
    def test_eviction_and_padding(self):
        for gap in (0, 5, 7):
            ends = np.array([0, 2, 9, 48])
            pos = ends[:, None] + gap + np.arange(8)
            mask = np.asarray(causal_window(mx.array(pos), 16, gap))[:, 0]
            for i, end in enumerate(ends):
                keys = np.r_[np.arange(end - 15, end), pos[i]]
                for r, t in enumerate(pos[i]):
                    np.testing.assert_array_equal(
                        mask[i, r], (keys >= 0) & (keys <= t) & (keys > t - 16)
                    )
        with self.assertRaises(ValueError):
            causal_window(mx.array(pos), 16, 16)

    def test_spine_and_eos(self):
        pool = np.tile(np.arange(16) + 10, (2, 7, 1))
        pool[1, 3, 0] = next(iter(EOS))
        prob = np.zeros((2, 7, 16, 16))
        prob[:, :, 0, 1] = 0.8
        prob[:, :, 1, 0] = 0.7
        spine, confidence = propose(pool, prob)
        np.testing.assert_array_equal(spine[0], [11, 10, 11, 10, 11, 10, 11])
        self.assertAlmostEqual(confidence[0], 0.8**4 * 0.7**3)
        self.assertEqual(confidence[1], 0)
