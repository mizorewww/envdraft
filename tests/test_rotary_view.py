import unittest

import mlx.core as mx
import numpy as np

from tuning.rotary_view import packed, relocate


class RotaryTest(unittest.TestCase):
    def test_pack_and_holes(self):
        end = 4000
        valid = np.ones(end, dtype=bool)
        valid[:24] = False
        scores = -np.arange(end // 4)
        got = packed(valid, scores, end)
        np.testing.assert_array_equal(got[:1532], np.arange(24, 24 + 1532))
        np.testing.assert_array_equal(got[1532:], np.arange(end - 515, end))
        valid[: end - 2047] = False
        np.testing.assert_array_equal(
            packed(valid, scores, end), np.arange(end - 2047, end)
        )
        valid[-3] = False
        with self.assertRaises(ValueError):
            packed(valid, scores, end)

    def test_rotation_and_phase(self):
        rng = np.random.default_rng(318)
        kv = rng.standard_normal((1, 8, 5, 2, 2, 128)).astype("f")
        d = np.array([[8, 7, 6, 5, 2, 1, 0, 0]], dtype=np.int32)
        got = np.asarray(relocate(mx.array(kv), mx.array(d)))
        np.testing.assert_array_equal(got[:, :, :, 1], kv[:, :, :, 1])
        np.testing.assert_array_equal(got[:, -2:], kv[:, -2:])
        x, y = np.split(kv[:, :, :, 0], 2, axis=-1)
        delta = d[..., None, None, None] * 1e7 ** (-np.arange(64) / 64)
        ref = (x + 1j * y) * np.exp(1j * delta)
        np.testing.assert_allclose(
            got[:, :, :, 0], np.concatenate([ref.real, ref.imag], -1), atol=3e-6
        )
