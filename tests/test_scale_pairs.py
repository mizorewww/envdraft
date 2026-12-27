import unittest

import numpy as np

from bench.expert_payload import bits
from bench.scale_pairs import encode
from bench.scale_probe import planes, tile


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

    def test_packed_planes(self):
        q = np.random.default_rng(48).integers(0, 2**32, (128, 256), dtype="u4")
        packed = planes(q)
        for e in range(32):
            shift = (e % 2) * 16 + (e // 16) * 8 + (e % 4 // 2) * 4
            actual = (packed[..., (e % 16) // 4] >> shift) & 15
            original = (q[:, e // 8 :: 4] >> (4 * (e % 8))) & 15
            np.testing.assert_array_equal(
                actual.transpose(0, 2, 1).reshape(128, 64), original
            )
        m = np.arange(128 * 32, dtype="u2").reshape(128, 32)
        np.testing.assert_array_equal(tile(m)[1, 4], m[64:, 4])
