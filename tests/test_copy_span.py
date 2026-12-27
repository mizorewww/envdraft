import unittest

from bench.copy_span import coverage, price, reach


class CopySpanTest(unittest.TestCase):
    def test_committed_only_and_free_last_token(self):
        self.assertEqual(reach([8, 1, 2, 3], [8, 1, 2, 3, 9], 1), [4, 3, 2, 1])
        self.assertEqual(reach([], [8, 8, 8, 8, 8], 1), [1, 2, 2, 1])
        self.assertEqual(reach([8, 3, 1, 2], [3, 1, 2, 9], 2), [1, 2, 1])
        self.assertEqual(reach([8, 248046, 3], [8, 248046, 3], 1), [1, 1])

    def test_overlapping_sources(self):
        self.assertEqual(coverage([4, 2, 3, 1, 1], 3), (5, 4))
        self.assertEqual(coverage([4, 2, 3, 1, 1], 5), (0, 0))
        with self.assertRaises(ValueError):
            coverage([2], 1)

    def test_price_cannot_land_beyond_reached_anchor(self):
        rates = {8: 21, 16: 27}
        self.assertEqual(price([3, 1, 2, 1], [0, 2, 4], rates), 42)
        self.assertEqual(price([4, 1, 2, 1], [0, 2, 4], rates), 27)
        self.assertEqual(price([4, 1, 2, 1], [0, 4], rates), 21)
        with self.assertRaises(ValueError):
            price([2, 1], [0, 2, 2], rates)
