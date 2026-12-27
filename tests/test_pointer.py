import unittest

import numpy as np

from tuning.pointer import Pointer, bound


class PointerTests(unittest.TestCase):
    def test_prefer_longer_and_then_recent_no_crossing(self):
        p = Pointer([[4, 5, 6, 4, 5, 7], [1, 5, 8], [9, 5, 10]])
        p.append(4)
        p.append(5)
        self.assertEqual(list(p.propose(3)), [7, 6, 10])
        p.begin()
        p.append(7)
        self.assertFalse(p.propose())

    def test_no_future_continuations_and_no_duplicate_votes(self):
        p = Pointer([])
        for t in [11, 12, 13, 11, 12]:
            p.append(t)
        self.assertEqual(list(p.propose()), [13])
        p.append(14)
        p.append(12)
        self.assertEqual(list(p.propose()), [14, 13])
        p.append(13)
        p.append(12)
        self.assertEqual(list(p.propose()), [13, 14])

    def test_only_the_correct_prefix_counts(self):
        row = bound(np.array([[True, False, True], [True, True, True]]))
        self.assertEqual(row, {"total": 6, "mean": 3.0})
