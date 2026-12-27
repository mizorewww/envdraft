import unittest

import numpy as np

from bench.first_slot import alternatives, steps, tree
from bench.lattice import EOS


class FirstSlot(unittest.TestCase):
    def test_stop_and_unit(self):
        # The wrong branch gets the first node, leaving just one more node.
        choices = [[(0.7, False), (0.3, True)], [(1.0, True)]]
        self.assertEqual(tree(choices, 0, 3, True), 1)
        self.assertEqual(tree(choices, 0, 3, 0.5), 1)
        self.assertEqual(tree(choices, 0, 3, 0.25), 2)
        self.assertEqual(tree(choices, 0, 3, False), 2)
        self.assertEqual(tree(choices, 0, 8, False), 3)
        self.assertEqual(tree(choices, 2, 8, False), 1)

    def test_eos_and_width(self):
        pool = np.array([next(iter(EOS)), 1, 2, 3, 4, 5])
        probs = np.array([0.5, 0.2, 0.15, 0.1, 0.04, 0.01])
        out = alternatives(pool, probs, 4, 1.0)
        self.assertEqual(len(out), 3)
        self.assertFalse(any(ok for _, ok in out))
        self.assertAlmostEqual(sum(p for p, _ in out), 0.45)

    def test_sequential(self):
        self.assertEqual(steps([3, 1, 1, 2, 1]), 2)
        with self.assertRaises(ValueError):
            steps([2, 1, 2])
