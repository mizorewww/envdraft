import unittest

import mlx.core as mx
import numpy as np

from tuning.session_head import Adapter, adjust, samples, visited


class SessionHeadTest(unittest.TestCase):
    def test_first_miss_and_full_block(self):
        a, mask = visited([8] + [1] * 7 + [2, 1, 1])
        self.assertEqual(a, [0, 8, 10])
        self.assertEqual(mask.tolist(), [[0, i] for i in range(7)] + [[8, 0], [8, 1]])
        with self.assertRaises(ValueError):
            visited([1, 2])

    def test_visited_labels_only(self):
        x = np.arange(21).reshape(3, 7, 1)
        y = np.full((3, 7), -1)
        y[0, :2] = [2, 3]
        subset, target = samples(x, y, np.array([1, 2, 3]), [2, 1, 1])
        self.assertEqual(target.tolist(), [2, 3])
        self.assertEqual(subset.tolist(), [[0], [1]])
        y[0, 1] = 4
        with self.assertRaises(ValueError):
            samples(x, y, np.array([1, 2, 3]), [2, 1, 1])

    def test_no_cross_session_mutation(self):
        a, b = Adapter(8, 318), Adapter(8, 318)
        z = mx.ones((2, 2048))
        np.testing.assert_array_equal(adjust(a.p, z), z)
        a.p["b"] = mx.ones_like(a.p["b"]) * 50
        self.assertLessEqual(float(mx.max(mx.abs(adjust(a.p, z) - z)).item()), 0.1501)
        np.testing.assert_array_equal(adjust(b.p, z), z)
        a.update(1, None, (np.empty(0), None), 0, 0)
        with self.assertRaises(ValueError):
            a.update(1, None, (np.empty(0), None), 0, 0)
