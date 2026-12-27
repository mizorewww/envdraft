import unittest

import numpy as np

from bench.first_slot import COST
from tuning.launch import WIDE
from tuning.launch_horizon import advantages


class HorizonTest(unittest.TestCase):
    def test_costs_and_terminal_bootstrap(self):
        base = np.array([2, 1, 2, 1])
        wide = np.array([3, 3, 2, 1])
        first, two, full = advantages(base, wide, (0, 2, None)).T
        np.testing.assert_allclose(first, (wide - base) / 0.34 + COST[8] - WIDE)
        np.testing.assert_allclose(two, full)
        # Two and three reach the end in one more call each.
        self.assertAlmostEqual(full[0], COST[8] - WIDE)
        self.assertAlmostEqual(full[1], 2 * COST[8] - WIDE)
        self.assertAlmostEqual(full[-1], COST[8] - WIDE)

    def test_no_crossing_intervals(self):
        base = np.ones(4, dtype=int)
        for invalid in ([1, 1, 1, 2], [1, 0, 1, 1], [1]):
            with self.assertRaises(ValueError):
                advantages(base, np.array(invalid))
