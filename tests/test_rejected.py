import unittest
from types import SimpleNamespace

import numpy as np

from tuning.rejected import opportunities, preorder


class RejectedTest(unittest.TestCase):
    def test_preorder(self):
        parents = [65535, 0, 1, 2, 0, 4, 1, 6]
        np.testing.assert_array_equal(preorder(parents), [0, 1, 2, 3, 6, 7, 4, 5])
        with self.assertRaises(ValueError):
            preorder([65535, 2, 1])

    def test_only_previous_rows_at_matching_depth(self):
        def row(offset, correct):
            return SimpleNamespace(
                offset=offset, retained=1, future=[correct], candidates=[[0, 1]]
            )

        one = (row(0, 7), np.array([2, 3]), np.array([[19, 5], [8, 7]]))
        two = (row(1, 5), np.array([3]), np.array([[7, 5]]))
        three = (row(2, 8), np.array([4]), np.array([[8, 5]]))
        summary = opportunities([one, two, three])
        self.assertEqual(summary["misses"], 3)
        self.assertEqual(summary["aligned"], 2)
        self.assertEqual(summary["new1"], 0)
        self.assertEqual(summary["new4"], 1)
        self.assertEqual(summary["new_any4"], 1)
        # The result on the current step is not a prediction of itself.
        self.assertEqual(opportunities([three])["new_any1"], 0)
        with self.assertRaises(ValueError):
            opportunities([one, three])
