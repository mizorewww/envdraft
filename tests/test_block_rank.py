import unittest

import numpy as np

from tuning.block_rank import features, lookup


class BlockRank(unittest.TestCase):
    def test_duplicates_choose_strongest(self):
        out = lookup(
            np.array([3, 9, 9, 2]),
            np.array([0.8, 0.6, 0.9, 1]),
            np.array([10, 3, 1, 9]),
        )
        np.testing.assert_allclose(out, [0, 0.8, 0, 0.9])

    def test_uses_true_adjacent_token_and_proposed_parent(self):
        past = np.arange(128, dtype=np.int64)
        scores = np.zeros(32)
        scores[5] = 4
        pool = np.array([[20, 14], [21, 5]])
        one, two = features(pool, 19, past, scores, False)
        self.assertEqual(one[0, 0, 0], 1)
        self.assertEqual(two[0, 0, 0], 1)
        self.assertEqual(two[1, 0, 0], 1)
        self.assertEqual(two[1, 1, 0], 0)
        self.assertEqual(two[1, 0, 1], 0)
        with self.assertRaises(ValueError):
            features(pool, 19, past, scores[:-1], False)
