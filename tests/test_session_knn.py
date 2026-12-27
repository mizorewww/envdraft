import unittest

import numpy as np

from tuning.session_knn import contexts, interpolate


class MemoryTest(unittest.TestCase):
    def test_anchor_boundary(self):
        a = contexts([1, 2, 3, 4], [5, 6, 7])
        b = contexts([7, 2, 3, 4], [5, 1, 5])
        self.assertEqual(a[0], b[0])
        self.assertNotEqual(a[1], b[1])

    def test_preserve_missing_and_low_similarity(self):
        prob = np.array([[[[0.7, 0.3], [0.2, 0.8]]]])
        ids = np.array([[[1, 2]]])
        for s, y in ((0.75, 2), (0.96, 4)):
            new, _ = interpolate(prob, ids, np.array([[[y]]]), np.array([[[s]]]))
            np.testing.assert_array_equal(new, prob)

    def test_bounded_mass(self):
        p = np.full((1, 1, 2, 2), 0.5)
        out, mass = interpolate(
            p, np.array([[[1, 2]]]), np.array([[[2, 7]]]), np.ones((1, 1, 2))
        )
        self.assertEqual(float(mass[0, 0]), 0.25)
        np.testing.assert_allclose(out.sum(-1), 1.0)
        np.testing.assert_allclose(out[..., 1], 0.5625)
