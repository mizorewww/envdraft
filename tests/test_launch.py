import unittest

import numpy as np

from tuning.launch import fit, predict, targets


class LaunchTest(unittest.TestCase):
    def test_gain_priors(self):
        y = targets(np.array([3, 4, 8]), np.array([0, 2, 7]), np.array([5, 4, 8]))
        np.testing.assert_allclose(y[0], -2)
        np.testing.assert_allclose(y[1], [0.7 + 0.49, 0.85 + 0.85**2, 2])
        self.assertEqual(y[2, -1], 7)

    def test_standardization_on_training_only(self):
        rng = np.random.default_rng(7)
        x, h, y = [rng.normal(size=(200, d)).astype("f") for d in [4, 8, 3]]
        for kind in ("scores", "hidden", "shuffled"):
            model = fit(x, h, y, kind)
            p = predict(x, h, model)
            np.testing.assert_allclose(p[0], predict(x[:1], h[:1], model)[0], atol=1e-5)
            if kind == "scores":
                np.testing.assert_array_equal(p, predict(x, h[::-1], model))
        with self.assertRaises(ValueError):
            fit(x, h, y, "bad")
