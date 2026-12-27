import unittest

import mlx.core as mx
import numpy as np

from tuning.bridge_replay import append, compatible_groups, lag_matrix
from tuning.rotary_view import relocate


class TestBridgeReplay(unittest.TestCase):
    def test_tail_groups_follow_the_second_origin_not_the_first(self):
        hit = np.array([0, 24, 25, 48, 56, 57, 60])
        groups = list(compatible_groups(hit, 68, 32))
        self.assertEqual(
            [(g.tolist(), n) for g, n in groups],
            [([0, 24, 25, 48, 56], 32), ([57, 60], 4)],
        )
        for total in (8, 10, 31, 32, 33, 65, 79, 121):
            ids = np.arange(total - 7)
            result = list(compatible_groups(ids, total, 32))
            np.testing.assert_array_equal(np.concatenate([g for g, _ in result]), ids)
            for g, n in result:
                self.assertTrue(len(g) <= n)
                self.assertTrue(
                    np.all(n == np.minimum(32, total - 32 * ((g + 7) // 32)))
                )
        with self.assertRaises(ValueError):
            list(compatible_groups(hit, 67, 32))
        with self.assertRaises(ValueError):
            list(compatible_groups(hit, 68, 16))

    def test_position_lag(self):
        ref = mx.random.normal((2, 8, 5, 2, 2, 128))
        correct = lag_matrix(ref[:, 1:], ref)
        np.testing.assert_array_equal(correct.argmax(1) - 1, np.arange(7))
        np.testing.assert_allclose(np.diag(correct[:, 1:]), 2, atol=0.004)
        np.testing.assert_array_equal(
            lag_matrix(ref[:, 7:0:-1], ref).argmax(1) - 1, np.arange(7)[::-1]
        )
        with self.assertRaises(ValueError):
            lag_matrix(ref, ref)

    def test_append_advances_position_and_preserves_real_suffix(self):
        vals = mx.random.normal((1, 7, 5, 2, 2, 128))
        old = mx.broadcast_to(
            mx.arange(2047, dtype=mx.bfloat16)[None, :, None, None, None, None],
            (1, 2047, 5, 2, 2, 128),
        )
        pos = mx.arange(8192, 8200)[None]
        result = append(old, vals, pos)
        self.assertEqual(result.shape, old.shape)
        self.assertTrue(mx.array_equal(result[:, :2040], old[:, 7:]).item())
        self.assertTrue(
            mx.array_equal(
                result[:, -7:], relocate(vals, pos[:, :7]).astype(mx.bfloat16)
            ).item()
        )
        self.assertTrue(
            mx.array_equal(
                result[:, -7:, :, 1], vals[:, :, :, 1].astype(mx.bfloat16)
            ).item()
        )
        with self.assertRaises(ValueError):
            append(old, vals[:, 1:], pos)
