import unittest

import numpy as np

from tuning.trajectories import cycle_values, priorities


class CycleCases(unittest.TestCase):
    def test_longer_can_cost_more(self):
        s = [[0.5, 0.25], [1, 1], [0, 0], [0, 0]]
        mu, v, delta = cycle_values(s, [0, 1, 1, 1])
        # Paths 0-1-4, 0-2-3-4 and 0-3-4 have masses .5, .25 and .25.
        np.testing.assert_allclose(v, [2.25, 1, 2, 1])
        np.testing.assert_allclose(mu, [1, 0.5, 0.25, 0.5])
        np.testing.assert_allclose(delta[0], [-1, 1])
        self.assertAlmostEqual(v[0], mu.sum())
        self.assertGreater(priorities(s, [0, 1, 1, 1]).min(), 0)

    def test_constant_at_cuts(self):
        for n in (1, 3, 12, 23):
            s = np.tile(np.arange(7, 0, -1) / 8, (n, 1))
            linked = [False] + [True] * (n - 1)
            mu, v, delta = cycle_values(s, linked, stationary=True)
            np.testing.assert_allclose(mu, 1 / 4.5)
            np.testing.assert_allclose(delta, 1 / 4.5)
            np.testing.assert_allclose(v, np.arange(n, 0, -1) / 4.5)
            np.testing.assert_allclose(priorities(s, linked), 1.0)

    def test_finite_difference(self):
        rng = np.random.default_rng(14)
        linked = np.ones(16, bool)
        linked[[0, 11]] = False
        s = np.cumprod(rng.uniform(0.3, 0.85, (16, 7)), axis=1)
        mu, v, delta = cycle_values(s, linked)
        self.assertAlmostEqual(mu.sum(), v[~linked].sum())
        for t in range(len(s)):
            for k in range(s.shape[1]):
                change = np.zeros_like(s)
                change[t, k] = 1e-6
                plus, minus = (
                    cycle_values(z, linked)[1][~linked].sum()
                    for z in (s + change, s - change)
                )
                self.assertAlmostEqual(
                    (plus - minus) / 2e-6, -mu[t] * delta[t, k], places=6
                )

    def test_increasing_survival_rejected(self):
        with self.assertRaises(ValueError):
            cycle_values([[0.4, 0.6]], [False])
