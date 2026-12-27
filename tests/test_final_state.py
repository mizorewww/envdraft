import unittest
from types import SimpleNamespace

import numpy as np

from tuning.final_state import FINAL, align, check_order
from tuning.teacher import TOP


class FinalTests(unittest.TestCase):
    def setUp(self):
        self.top = np.zeros(3, TOP)
        self.top["ids"][:, 0] = [9, 12, 14]
        self.data = np.zeros(3, FINAL)
        self.data["header"][:] = [
            [0x45444631, i, t, j] for i, (t, j) in enumerate([(9, 0), (12, 1), (14, 3)])
        ]
        self.data["hidden"][:, 0] = [12, 13, 14]
        self.s = SimpleNamespace(
            rows=5,
            parents=np.array([65535, 0, 1, 0, 1]),
            labels=lambda: (None, np.array([1, 1, 0, 0, 1], bool)),
        )

    def test_row_order(self):
        check_order(self.data, self.top, [self.s])
        self.data["header"][2, 3] = 4
        with self.assertRaises(ValueError):
            check_order(self.data, self.top, [self.s])

    def test_previous_state_only(self):
        z, c = align(self.data, self.top, [1, 2], [9, 12])
        np.testing.assert_array_equal(z[:, 0], [12, 13])
        self.data["hidden"][2] = 31
        self.top["scores"][2, 0] = 100
        y, d = align(self.data, self.top, [1, 2], [9, 12])
        np.testing.assert_array_equal(z, y)
        np.testing.assert_array_equal(c, d)
        for off, anchor in [(0, 9), (2, 14), (4, 14)]:
            with self.assertRaises(ValueError):
                align(self.data, self.top, [off], [anchor])
