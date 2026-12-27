import unittest

import numpy as np

from bench.fork_width import contexts, demote, features, walk
from bench.lookup_walk import lookups


class WidthModelTests(unittest.TestCase):
    def test_candidate_and_feature_prefix_stability(self):
        prompt = list(range(64)) + list(range(22)) + [99] * 8
        reply = list(range(50))
        choices = dict(contexts(prompt, reply))
        self.assertIn(7, choices)
        for i, (n, offer) in enumerate(lookups(prompt, reply)):
            if n >= 8 and len(offer) == 15:
                start, continuation, x = choices[i]
                self.assertEqual(offer, continuation)
                self.assertEqual(n, x[0])
                self.assertLessEqual(start + 15, len(prompt) + i + 1)
                self.assertEqual(choices[i], dict(contexts(prompt, reply[: i + 1]))[i])
            else:
                self.assertNotIn(i, choices)

    def test_fork_and_continuity(self):
        prefix = list(range(8))
        a = list(range(10, 25))
        b = a[:6] + list(range(27, 36))
        prompt = prefix + a + prefix + b
        choices = dict(contexts(prompt, prefix + b))
        self.assertEqual(choices[7][2][6], 6)
        self.assertEqual(features(choices[7], None, 16)[-2:], (8, 1))
        self.assertTrue(features(choices[8], choices[7], 1)[-3])

    def test_veto_and_new_landing(self):
        self.assertTrue(demote(np.array([[1.4], [1.9]]), ()))
        self.assertFalse(demote(np.array([[1.4], [2.0]]), ()))
        rows = [(8, True, 1, 3), (0, False, 1, 0), (0, False, 1, 0)]
        candidates = {0: (8, (), (8,))}
        self.assertEqual(walk(rows, candidates, None)["wide"], 1)
        self.assertEqual(walk(rows, candidates, np.zeros(5))["narrow"], 3)
