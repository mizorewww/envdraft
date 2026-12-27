import unittest
from types import SimpleNamespace

import numpy as np

from tuning.graft import grade, offers, payoff


class GraftTests(unittest.TestCase):
    def test_only_visible_candidates_and_removal_cost(self):
        s = SimpleNamespace(
            tokens=np.array([5, 6, 7, 8, 16, 20, 42, 43]),
            parents=np.array([65535, 0, 1, 2, 1, 4, 0, 6]),
            chain=[],
            scores=np.ones((8, 2)),
            candidates=np.tile(np.arange(16), (7, 1)),
            prob=np.ones((7, 16, 16)) / 16,
        )
        history = np.arange(128)
        history[7] = 11
        # No retained count or future exists at proposal time.
        actions = list(offers(s, history, np.arange(32)[::-1], False))
        self.assertTrue(
            any(a == 1 and fragment == (11, 8, 9, 10) for a, fragment, _ in actions)
        )
        for i, fragment, _ in actions:
            self.assertLess(i + len(fragment), 8)
            self.assertFalse(
                any(
                    s.parents[j] == i and s.tokens[j] == fragment[0]
                    for j in range(1, 8)
                )
            )
        s.retained = 2
        s.future = [6, 11, 8, 9, 10]
        hit = np.array([True, True, False, False, False, False, False, False])
        self.assertEqual(payoff(s, hit, 1, (11, 8, 9, 10)), 4)
        self.assertEqual(payoff(s, hit, 2, (11, 8)), 0)
        s.retained = 8
        s.future = [6, 7, 8, 9, 10, 11, 12]
        self.assertEqual(payoff(s, np.ones(8, bool), 1, (11, 8, 9, 10)), -4)
        with self.assertRaises(ValueError):
            payoff(s, hit, 4, (11, 8, 9, 10))

    def test_negative_predicted_gain_abstains(self):
        data = (
            None,
            np.array([2, 4, -1]),
            np.array([0, 0, 1]),
            np.array([3, 3]),
            np.array([False, True]),
        )
        stats = grade(data, [1.0, -1.0, 0.0])
        self.assertEqual(stats["selected"], 1)
        self.assertEqual(stats["kept"], 8)
        self.assertEqual(stats["oracle_extra"], 4)
