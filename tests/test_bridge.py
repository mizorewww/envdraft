import unittest

import mlx.core as mx
import numpy as np

from tuning.bridge import forecast, init, objective, valid
from tuning.rotary_view import relocate


class TestBridge(unittest.TestCase):
    def test_windows(self):
        self.assertEqual(valid([2, 8, 7, 9]).tolist(), [2, 17, 18])
        with self.assertRaises(ValueError):
            valid([0, 10])

    def test_no_later_embedding_or_hidden(self):
        p = init(32)
        z = mx.random.normal((2, 7, 2048))
        emb = mx.random.normal(z.shape)
        prior = mx.random.normal((2, 5, 2, 2, 128))
        mask = mx.ones((2, 1))
        y = forecast(p, z, emb, prior, mask)
        replace = mx.arange(7)[None, :, None] >= 4
        changed = forecast(
            p, mx.where(replace, 0, z), mx.where(replace, 0, emb), prior, mask
        )
        self.assertTrue(mx.array_equal(y[:, :4], changed[:, :4]).item())
        self.assertFalse(mx.array_equal(y[:, 4:], changed[:, 4:]).item())
        with self.assertRaises(ValueError):
            forecast(p, z, emb, prior[:, None], mask)
        loss, grad = mx.value_and_grad(objective)(
            p, z, emb, prior, mask, mx.zeros_like(y)
        )
        self.assertTrue(np.isfinite(loss.item()))
        self.assertTrue(all(mx.all(mx.isfinite(g)).item() for g in grad.values()))

    def test_rerotate(self):
        state = mx.random.normal((3, 7, 5, 2, 2, 128))
        pos = mx.array([1, 2044, 16000])[:, None] + mx.arange(7)[None, :]
        back = relocate(relocate(state, -pos), pos)
        self.assertTrue(mx.array_equal(back[:, :, :, 1], state[:, :, :, 1]).item())
        self.assertLess(mx.max(mx.abs(state - back)).item(), 1.0e-6)
