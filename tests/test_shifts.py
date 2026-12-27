import unittest

import mlx.core as mx
import numpy as np

from tuning.shifts import committed, interiors, route_weight, shifted_labels


class ShiftCases(unittest.TestCase):
    def test_copy_and_first_committed_miss(self):
        offer = np.arange(9)
        self.assertEqual(route_weight([], []), 1)
        self.assertEqual(route_weight(offer, []), 0.35)
        self.assertEqual(route_weight(offer, [0, 1]), 0.35)
        self.assertEqual(route_weight(offer, [0, 1, 2]), 1)
        self.assertEqual(route_weight(offer, [0, 7]), 1.4)
        self.assertEqual(route_weight(offer, [0, 7, 2]), 1)
        self.assertEqual(route_weight(offer[:1], [0, 7]), 1)
        self.assertEqual(route_weight(offer, [0, 1, 3]), 1.4)

    def test_boundaries(self):
        plan = interiors(
            [0, 4, 5, 0, 2],
            [145, 149, 150, 154, 156],
            [45, 49, 50, 4, 6],
            [4, 1, 2, 2, 3],
            ["first"] * 3 + ["second"] * 2,
        )
        self.assertEqual(list(plan), [(0, 1), (0, 2), (0, 3), (3, 1)])

    def test_missing_frame(self):
        self.assertFalse(list(interiors([3, 8], [10, 15], [10, 15], [2, 8], [0, 0])))

    def test_wrong_delta(self):
        for totals, ends in [([5, 7], [5, 8]), ([5, 8], [5, 7])]:
            with self.assertRaisesRegex(ValueError, "noncontiguous"):
                list(interiors([0, 3], totals, ends, [3, 4], [0, 0]))

    def test_only_before_anchor(self):
        # A prior request and a pending anchor must both be invisible.
        with mx.stream(mx.cpu):
            tape = mx.array([99, 98, 1, 2, 3, 4, 5])
            a, pos = committed(tape, mx.array([5]), mx.array([3]))
            changed, _ = committed(
                mx.array([-1, -1, 1, 2, 3, 77, 78]), mx.array([5]), mx.array([3])
            )
            np.testing.assert_array_equal(a, changed)
            np.testing.assert_array_equal(a[0, -4:], [1, 1, 2, 3])
            np.testing.assert_array_equal(pos[0], np.arange(3, 11))

    def test_wrapped_window(self):
        with mx.stream(mx.cpu):
            a, _ = committed(mx.arange(3100), mx.array([3099]), mx.array([4507]))
            np.testing.assert_array_equal(a[0], np.arange(1052, 3099))

    def test_padding_and_eos(self):
        for eos in (248044, 248046):
            label = shifted_labels([1, 2, 3, 4, eos, 5], 1)
            np.testing.assert_array_equal(label, [3, 4, -1, -1, -1, -1, -1])
            with self.assertRaises(ValueError):
                shifted_labels([1, eos], 1)
        np.testing.assert_array_equal(shifted_labels(range(12), 2), np.arange(3, 10))
