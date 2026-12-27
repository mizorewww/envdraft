import unittest

from bench.first_slot import COST
from bench.lookup_walk import lookups, oracle, prepare, walk


class TestLookupWalk(unittest.TestCase):
    def test_suffix_and_tie(self):
        def match(p):
            return list(lookups(p, [3]))[-1]

        self.assertEqual(
            match([0, 1, 2, 3, 4, 5, 1, 2, 3, 6, 7, 1, 2]), (3, (6, 7, 1, 2, 3))
        )
        self.assertEqual(match([0, 1, 2, 3, 4, 5, 1, 2, 3, 6, 0, 1, 2])[0], 4)
        self.assertEqual(list(lookups([8] * 80, [8])), [(64, (8,))])
        self.assertEqual(list(lookups([], [1, 2, 3])), [(0, ())] * 3)

    def test_no_future(self):
        p = [0, 1, 2, 3, *range(4, 30), 0, 1, 2]
        prefix = list(lookups(p, [3, 4]))
        self.assertEqual(prefix[0], (4, tuple(range(4, 19))))
        self.assertEqual(prefix, list(lookups(p, [3, 4, 8, 7]))[:2])
        self.assertEqual(prepare(p, [3, 4], [2, 1])[0], (4, False, 2, 2))
        with self.assertRaises(ValueError):
            prepare(p, [3, 4], [2, 2])

    def test_path_oracle(self):
        # Taking the locally stronger copy skips a better neural continuation.
        rows = [(12, True, 1, 4), (0, False, 7, 0)] + [(0, False, 1, 0)] * 6
        self.assertAlmostEqual(oracle(rows), 2 * COST[8])
        self.assertEqual(walk(rows, "immediate_oracle")["steps"], 5)
        self.assertEqual(walk(rows, "feedback")["steps"], 5)
        self.assertEqual(walk(rows, "neural")["steps"], 2)
        self.assertEqual(walk(rows, "prior")["tokens"], 8)
