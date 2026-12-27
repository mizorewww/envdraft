import unittest

import numpy as np

from bench.expert_payload import bits
from bench.scale_pairs import encode


class AffinePairs(unittest.TestCase):
    def test_frequency_then_bits(self):
        scale = np.array([[0x8000, 0, 0], [0x8000, 0, 0xFFFF]], dtype="u2")
        bias = np.array([[0, 0x8000, 0], [0, 0x8000, 0xBF80]], dtype="u2")
        idx, table, count = encode(scale, bias)
        self.assertEqual(idx.dtype, np.uint16)
        self.assertEqual(table.dtype, np.uint32)
        np.testing.assert_array_equal(count, [2, 2, 1, 1])
        np.testing.assert_array_equal(table, [0x8000, 0x80000000, 0, 0xBF80FFFF])
        np.testing.assert_array_equal(table[idx] & 65535, scale)
        np.testing.assert_array_equal(table[idx] >> 16, bias)

    def test_overflow(self):
        values = np.arange(65537, dtype="u4")
        scale, bias = values.astype("u2"), (values >> 16).astype("u2")
        idx, table, _ = encode(scale[:-1], bias[:-1])
        np.testing.assert_array_equal(table[idx], values[:-1])
        with self.assertRaisesRegex(ValueError, "overflow"):
            encode(scale, bias)

    def test_invalid(self):
        scale = np.zeros(2, dtype="u2")
        for other in (scale[:1], scale.astype("i2")):
            with self.assertRaisesRegex(ValueError, "matching"):
                encode(scale, other)

    def test_entropy(self):
        self.assertEqual(bits(np.array([[0, 2], [2, 0]])), 1)
        self.assertEqual(bits(np.ones(16)), 4)
