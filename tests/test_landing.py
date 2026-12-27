import unittest

import numpy as np

from tuning.branch_replay import plan
from tuning.landing import advantage, cycles


class LandingTests(unittest.TestCase):
    def setUp(self):
        self.pool = np.arange(7 * 16).reshape(1, 7, 16) + 200
        self.prob = np.full((1, 7, 16, 16), 1 / 16)

    def test_value_uses_the_candidate_as_next_parent(self):
        np.testing.assert_array_equal(advantage(self.prob), 0)
        self.prob[0, 2, 0] = np.eye(16)[3]
        self.prob[0, 1, 5] = np.eye(16)[1]
        value = advantage(self.prob)
        self.assertEqual(value[0, 0, 5], 1 / 16 - 1)
        self.assertEqual(value[0, 0, 4], (1 - 1 / 16) / 16)
        np.testing.assert_array_equal(value[:, 5:], 0)
        with self.assertRaises(ValueError):
            advantage(self.prob[:, :6])

    def test_scale_does_not_multiply_down_the_path(self):
        prob = np.random.default_rng(56).dirichlet([0.04] * 16, (1, 7, 16))
        base = plan(self.pool, prob)
        for factor in (0.125, 1.0, 8.0):
            scaled = plan(self.pool, prob, utility=np.full(self.pool.shape, factor))
            np.testing.assert_array_equal(scaled, base)
        for factor in (0.0, np.nan, np.inf, -1.0):
            with self.assertRaises(ValueError):
                plan(self.pool, prob, utility=np.full(self.pool.shape, factor))

    def test_walk_skips_unvisited_anchors(self):
        self.assertEqual(cycles([3, 1, 1, 2, 1, 8]), 3)
        for bad in (0, 9):
            with self.assertRaises(ValueError):
                cycles([bad])
