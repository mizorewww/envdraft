import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("mlx"), "Apple trainer")
class PrefixGainTests(unittest.TestCase):
    def test_partial_tails_floor_and_detached_weights(self):
        import mlx.core as mx
        import numpy as np

        from tuning.fit import prefix_gain

        edge = -mx.log(mx.array([[0.5, 0.25, 0.8], [0.04, 0.5, 0.9], [0.9, 0.6, 0.2]]))
        valid = mx.array([[True] * 3, [True, True, False], [False] * 3])
        w = prefix_gain(edge, valid)
        np.testing.assert_allclose(
            np.asarray(w), [[1.45, 0.9, 0.125], [1.5, 0.1, 0], [0, 0, 0]], atol=1e-6
        )
        gradient = mx.grad(lambda x: (prefix_gain(x, valid) * x).sum())(edge)
        np.testing.assert_array_equal(np.asarray(w), np.asarray(gradient))

    def test_local_derivative_matches_finite_difference(self):
        import mlx.core as mx
        import numpy as np

        from tuning.fit import prefix_gain

        p = np.random.default_rng(1).uniform(0.12, 0.99, (8, 7))
        mask = np.arange(7)[None, :] < np.arange(8)[:, None]
        obtained = prefix_gain(-mx.log(mx.array(p)), mx.array(mask))
        base = np.cumprod(p * mask, axis=1).sum(axis=1)
        for j in range(7):
            q = p.copy()
            q[:, j] += 1e-4
            gain = (np.cumprod(q * mask, axis=1).sum(axis=1) - base) / 1e-4
            np.testing.assert_allclose(np.asarray(obtained[:, j]), gain, atol=1e-6)
