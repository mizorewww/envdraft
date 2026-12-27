import unittest

import mlx.core as mx
import numpy as np

from tuning.head_bound import mid, upper


class TestHeadBound(unittest.TestCase):
    def test_bound_with_negative_dot_and_scale(self):
        rng = np.random.default_rng(123)
        q = mx.array(rng.integers(0, 16, (37, 2, 64), dtype=np.uint32))
        scale = mx.array(rng.normal(0, 0.04, (37, 2, 1)).astype("f"))
        shift = mx.array(rng.normal(0, 0.13, (37, 2, 1)).astype("f"))

        def weight(k):
            return (mid(q, k) * scale + shift).reshape(37, 128)

        x = mx.array(rng.normal(0, 1, (9, 128)).astype("f"))
        exact = weight(4)
        dots = x @ exact.T
        for bits in range(5):
            coarse = weight(bits)
            bound = upper(x, coarse, exact - coarse)
            self.assertGreaterEqual((bound - dots).min().item(), -1e-4)
        self.assertEqual(mid(mx.array([0, 7, 15]), 2).tolist(), [1.5, 5.5, 13.5])
        with self.assertRaises(ValueError):
            mid(q, 5)
