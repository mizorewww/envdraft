import unittest

import numpy as np

from tuning.walk import walk


class WalkTest(unittest.TestCase):
    def test_greedy_and_oracle(self):
        self.assertEqual(walk([2, 3, 1, 1]), ([0, 2, 3], 2))
        self.assertEqual(walk([8, 2, 1]), ([0], 1))
        self.assertEqual(walk([1, 1, 1]), ([0, 1, 2], 3))

    def test_against_enumeration(self):
        rng = np.random.default_rng(119)
        for n in range(1, 11):
            for _ in range(20):
                lengths = rng.integers(1, 9, size=n)
                active = {0}
                cycles = 0
                while max(active) < n:
                    active = {
                        t + delta for t in active for delta in range(1, lengths[t] + 1)
                    }
                    cycles += 1
                greedy, best = walk(lengths)
                self.assertEqual(cycles, best)
                self.assertGreaterEqual(len(greedy), best)

    def test_invalid(self):
        for bad in ([], [0], [-1, 1], [9], [[2]]):
            with self.assertRaises(ValueError):
                walk(bad)
