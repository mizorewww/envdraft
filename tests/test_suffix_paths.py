import unittest
from collections import Counter

from bench.suffix_paths import History, grow, mix, score


class SuffixTests(unittest.TestCase):
    def test_query_is_read_only_and_does_not_share_siblings(self):
        h = History([1, 2, 3, 4, 1, 2, 6, 7, 1, 2])
        self.assertEqual(h.query(()), Counter({3: 1, 6: 1}))
        self.assertEqual(h.query((6,)), {7: 1})
        self.assertEqual(h.query((3,)), {4: 1})
        self.assertIsNone(h.query((3, 7)))
        self.assertEqual(h.query(()), Counter({3: 1, 6: 1}))
        self.assertEqual(h.end, 10)

    def test_ppm_escape(self):
        p = mix([1, 2], [0.75, 0.25], Counter([2, 2, 3]))
        self.assertAlmostEqual(sum(p.values()), 1)
        self.assertAlmostEqual(p[1], 0.375)
        self.assertAlmostEqual(p[3], 1 / 6)

    def test_off_pool_path_and_protection(self):
        h = History([71, 72, 73, 74] * 9 + [71, 72])
        pool = [list(range(64)) for _ in range(7)]
        row = [0.90] + [0.10 / 15] * 15
        prob = [[row] * 16 for _ in range(7)]
        unary = [row + [0] * 48 for _ in range(7)]
        paths = grow(pool, prob, unary, h)
        self.assertIn((73, 74), paths)
        self.assertGreaterEqual(score(paths, (73, 74)), 3)
        self.assertEqual(
            grow(pool, prob, unary, h, True), grow(pool, prob, unary, None)
        )
        self.assertEqual(len(set(paths)), 7)
        for j, path in enumerate(paths):
            if len(path) > 1:
                self.assertIn(path[:-1], paths[:j])
