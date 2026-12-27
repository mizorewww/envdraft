import unittest

import numpy as np

from tuning.value import features, pairs


class ValueTests(unittest.TestCase):
    def setUp(self):
        self.prob = np.full((4, 7, 16, 16), 1 / 16)
        self.pool = np.broadcast_to(np.arange(16) + 100, (4, 7, 16))
        self.y = np.full((4, 7), 100)

    def test_signed_marginal_for_each_available_gold_child(self):
        x, delta = pairs(self.pool, self.prob, self.y, np.array([2, 8, 1, 1]))
        # Cost to go = [3,1,2,1,0]. A first child at t=0 costs an extra step.
        np.testing.assert_array_equal(delta, [-1, 1, 1, 1, 1, 1])
        self.assertEqual(x.shape, (6, 6))
        self.y[2, 2] = 101
        with self.assertRaises(ValueError):
            pairs(self.pool, self.prob, self.y, np.ones(4, dtype=int))

    def test_features_use_the_child_and_predicted_grandchild(self):
        self.prob[0, 1, 4] = np.eye(16)[3]
        self.prob[0, 2, 3] = np.eye(16)[7]
        x = features(self.prob)
        np.testing.assert_array_equal(x[0, 0, 4], [1, 1, 0, 1, 1, -1])
        self.assertEqual(x[0, 0, 0, 3], 1 / 16)
