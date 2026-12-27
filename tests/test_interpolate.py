import unittest

import mlx.core as mx
import numpy as np

from tuning.interpolate import mix


class InterpolationTests(unittest.TestCase):
    def test_mix_products_without_cross_terms(self):
        with mx.stream(mx.cpu):
            items = [
                {
                    "u.a": mx.array([[a], [b]]),
                    "v.a": mx.array([[b, a]]),
                    "bias": mx.array([a]),
                }
                for a, b in [(1.0, 4.0), (2.0, 5.0), (9.0, 8.0)]
            ]
            weights = [0.75, 0.25, 0.0]
            out = mix(items, weights)
            expected = sum(
                w * (t["u.a"] @ t["v.a"]) for t, w in zip(items, weights, strict=True)
            )
            np.testing.assert_array_equal(out["u.a"] @ out["v.a"], expected)
            self.assertEqual(out["bias"].item(), 1.25)
            self.assertEqual(out["u.a"].shape, (2, 3))

    def test_invalid_mixes(self):
        with mx.stream(mx.cpu):
            first = {"bias": mx.ones((2,))}
            for weights in ([1.25, -0.25], [0.5, 0.25], [1], [float("nan"), 0]):
                with self.assertRaises(ValueError):
                    mix([first, first], weights)
            for second in ({"bias": mx.ones((3,))}, {"other": mx.ones((2,))}):
                with self.assertRaises(ValueError):
                    mix([first, second], [0.5, 0.5])
