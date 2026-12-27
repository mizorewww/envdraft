import unittest

import numpy as np

from bench.suffix_paths import grow
from tuning.survival import BINS, fit, function, pava


class SurvivalTest(unittest.TestCase):
    def test_pool_violators_and_weighted_mean(self):
        got = pava([1.0, 8.0, 1.0, 4.0], [10.0, 10.0, 5.0, 5.0])
        np.testing.assert_allclose(got, [0.1, 0.6, 0.6, 0.8])
        np.testing.assert_allclose(
            pava([3.0, 0.0, 0.0], [3.0, 2.0, 5.0]), [0.3, 0.3, 0.3]
        )
        with self.assertRaises(ValueError):
            pava([1.0], [0.0])

    def test_shrinking_fits_only_rows_with_exposure(self):
        observations = np.zeros((7, 3, BINS))
        hits = observations.copy()
        observations[2, 1, 15] = 300
        hits[2, 1, 15] = 270
        original = fit(observations * 0, hits * 0)
        calibrated = fit(observations, hits)
        self.assertGreater(calibrated[2, 1, 15], original[2, 1, 15])
        np.testing.assert_array_equal(calibrated[2, 0], original[2, 0])
        self.assertGreaterEqual(np.diff(calibrated, axis=-1).min(), 0.0)

    def test_zero_closure_does_not_change_the_parent(self):
        rng = np.random.default_rng(318)
        ids = np.arange(7 * 16).reshape(7, 16).tolist()
        for _ in range(40):
            p = rng.dirichlet(np.arange(1, 17) * 0.05, size=(7, 16)).tolist()
            self.assertEqual(
                grow(ids, p, None, None),
                grow(ids, p, None, None, calibrate=function(None)),
            )
