import unittest

import numpy as np

from bench.fork_budget import SHORT, price, roots
from bench.lattice import EOS


class ForkBudget(unittest.TestCase):
    def test_pick_nonfirst(self):
        pool = np.array([[10, 11, 12], [10, 11, next(iter(EOS))]])
        prob = np.array([[0.1, 0.3, 0.6], [0.1, 0.3, 0.6]])
        valid, hit = roots(pool, prob, np.array([11, 10]))
        np.testing.assert_array_equal(valid, [True, False])
        np.testing.assert_array_equal(hit, [True, False])

    def test_hindsight_shorter(self):
        count = [1, 4, 1, 1, 1]
        cap = [2, 2, 2, 2, 1]
        cycles, calls, full, optimum = price(count, cap, [True] + [False] * 4, 21.0)
        self.assertEqual((cycles, calls), (4, 1))
        self.assertAlmostEqual(full, 21 + 3 * SHORT)
        self.assertAlmostEqual(optimum, 21 + SHORT)

    def test_no_future_at_boundary(self):
        cycles, calls, _, optimum = price([1], [1], [True], 21.0)
        self.assertEqual((cycles, calls, optimum), (1, 1, 21.0))
