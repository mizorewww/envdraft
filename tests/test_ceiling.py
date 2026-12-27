import unittest

import numpy as np

from bench.lattice import EOS
from tuning.ceiling import cost, prefix


class CeilingTests(unittest.TestCase):
    def test_prefix_obeys_parent_rank_stable_ties_and_eos(self):
        pool = np.arange(7 * 16).reshape(1, 7, 16) + 100
        prob = np.ones((1, 7, 16, 16))
        labels = pool[:, :, 0].copy()
        labels[0, 0] = pool[0, 0, 2]
        prob[0, 1, 2, 1:7] = 3
        labels[0, 3] = pool[0, 3, 0] = min(EOS)
        np.testing.assert_array_equal(
            prefix(pool, prob, labels), [[3, 7, 7, 17, 17, 17, 17]]
        )

    def test_trimming_can_expose_a_longer_next_step(self):
        lengths = np.array([2, 8, 1, 1])
        np.testing.assert_array_equal(cost(lengths), [3, 1, 2, 1, 0])
        np.testing.assert_array_equal(cost(lengths, True), [2, 1, 2, 1, 0])
        with self.assertRaises(ValueError):
            cost(np.array([1, 0]))
