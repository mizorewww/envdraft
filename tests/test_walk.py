import unittest

import mlx.core as mx
import numpy as np

from tuning.walk import REASONS, frontiers, priced, stopped, walk


class WalkTest(unittest.TestCase):
    def test_first_missing_edge_excludes_unavailable_continuations(self):
        pool = np.broadcast_to(np.arange(16), (7, 7, 16))
        logits = mx.broadcast_to(-mx.arange(300).astype(mx.float32), (7, 7, 300))
        gold = np.zeros((7, 7), dtype=int)
        gold[:, 1] = [0, -1, 2, 5, 63, 255, 256]
        r = np.array([8] + [2] * 6)
        k4 = np.array([8, 2, 8, 2, 2, 2, 2])
        k16 = np.array([8, 2, 8, 8, 2, 2, 2])
        np.testing.assert_array_equal(stopped(pool, gold, r, k4, k16, logits), REASONS)
        k16[4] = 8
        with self.assertRaises(ValueError):
            stopped(pool, gold, r, k4, k16, logits)

    def test_late_paths_and_causal_price(self):
        pool = np.broadcast_to(np.arange(16), (2, 15, 16))
        prob = np.full((2, 15, 16, 16), 1 / 16, dtype=np.float32)
        prob[0] = 0
        prob[0, :, :, 2] = 1
        gold = np.full((2, 15), 2)
        large, short, mixed, wide = priced(pool, prob, gold)
        np.testing.assert_array_equal(wide, [True, False])
        self.assertEqual((large[0], short[0], mixed[0]), (16, 8, 16))
        self.assertEqual(mixed[1], short[1])
        gold.fill(-1)
        missed, _, _, unchanged = priced(pool, prob, gold)
        np.testing.assert_array_equal(unchanged, wide)
        np.testing.assert_array_equal(missed, [1, 1])
        self.assertEqual(walk([16] + [1] * 16, width=16), ([0, 16], 2))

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
