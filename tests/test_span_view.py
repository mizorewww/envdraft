import unittest

import numpy as np

from tuning.span_view import spread


class SpanTest(unittest.TestCase):
    def test_stable_ties_and_order(self):
        valid = np.ones(555, dtype=bool)
        scores = np.zeros(138)
        scores[[3, 8]] = 1
        for back, expected in [(True, [3, 2, 1, 8, 7, 6]), (False, [3, 4, 5, 8, 9, 0])]:
            rank = spread(scores, valid, len(valid), 3, back)
            self.assertEqual(np.argsort(-rank)[:6].tolist(), expected)
            self.assertTrue(np.isneginf(rank[10:]).all())

    def test_not_across_gaps(self):
        valid = np.ones(555, dtype=bool)
        valid[4 * 4] = False
        scores = np.zeros(138)
        for source, back in [(3, False), (5, True)]:
            scores.fill(0)
            scores[source] = 1
            rank = spread(scores, valid, len(valid), 3, back)
            self.assertEqual(np.argsort(-rank)[:2].tolist(), [source, 0])
            self.assertTrue(np.isneginf(rank[4]))
        with self.assertRaises(ValueError):
            spread(scores, valid, len(valid), 0)
