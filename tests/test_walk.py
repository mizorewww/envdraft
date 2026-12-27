import unittest

import numpy as np

from tuning.walk import frontiers, walk


class WalkTest(unittest.TestCase):
    def test_only_reachable_parents(self):
        ids = np.broadcast_to(np.arange(16), (3, 7, 16))
        probs = np.ones((3, 7, 16, 16), dtype=np.float32) / 16
        # Row zero has rank-2 gold, then a rank-1 child of that specific ID.
        probs[0, 1, 1, 11] += 1
        probs /= probs.sum(-1, keepdims=True)
        gold = np.full((3, 7), -1)
        gold[0, :3] = [1, 11, 12]
        gold[1, :3] = [0, 18, 0]
        gold[2, :3] = [0, 0, 0]
        f = frontiers(ids, probs, np.zeros(3), gold)
        np.testing.assert_array_equal(f["spine"], [1, 2, 4])
        np.testing.assert_array_equal(f["top4"], [3, 2, 4])
        np.testing.assert_array_equal(f["top16"], [4, 2, 4])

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
