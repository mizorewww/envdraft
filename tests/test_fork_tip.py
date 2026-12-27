import unittest

import numpy as np

from bench.first_slot import COST
from bench.fork_tip import advances, bound, budget, rewalk


class ForkTest(unittest.TestCase):
    def test_disjoint_prefixes_and_one_bonus(self):
        n = 21
        ids = np.arange(n)
        spine = ids[:, None] + np.arange(1, 8)
        spine[1:3, 2] = 100
        alternatives = ids + 3
        alternatives[2] = 1001
        count = np.minimum(np.arange(1, 9)[None, :], n - ids[:, None])
        normal, base, tip, fork = advances(
            ids, spine, np.full(n, 3), alternatives, count, np.full(n, 5)
        )
        self.assertEqual(normal[:3].tolist(), [13, 6, 3])
        self.assertEqual(base[:3].tolist(), [8, 4, 3])
        self.assertEqual(normal[-1], 1)
        self.assertFalse(np.any(tip & fork))
        with self.assertRaises(ValueError):
            advances(ids, spine, np.full(n, 3), alternatives, count, np.full(n, 8))

    def test_allocation_and_hindsight(self):
        self.assertEqual(budget(np.array([1, 0]), np.array([0, 1])).tolist(), [7, 0])
        # A shorter jump can land on a much stronger next step.
        base = np.array([1, 1, 6, 1, 1, 1, 1, 1])
        extra = np.array([3, 0, 0, 0, 0, 0, 0, 0])
        gate = np.arange(8) == 0
        prefix = np.ones(8, dtype=int)
        self.assertAlmostEqual(bound(base, prefix, extra, gate, 25), 25 + COST[8])
        zero = extra * 0
        self.assertAlmostEqual(
            bound(base, prefix, zero, gate, 25, forced=True),
            rewalk(base, prefix, gate, 25)["ms"],
        )
        with self.assertRaises(ValueError):
            bound(base, zero, extra, gate, 25)
