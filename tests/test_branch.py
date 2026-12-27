import unittest
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from tuning.branch import branch_loss, init, objective, perpendicular
from tuning.branch_data import paths


class TestBranch(unittest.TestCase):
    def test_no_cross_interval_or_unseen_suffix(self):
        self.assertEqual(paths(np.arange(7)).shape, (0, 8))
        self.assertEqual(
            paths(np.arange(9)).tolist(), [list(range(8)), list(range(1, 9))]
        )
        hit = mx.array([[[1, 0], [0, 0], [0, 1]]], dtype=mx.bool_)
        base = mx.array([[[0.0, 1.0], [2.0, 1.0], [3.0, 0.0]]])
        grad = mx.grad(branch_loss)
        g = grad(base, base, hit)
        self.assertNotEqual(g[0, 0, 0].item(), 0.0)
        self.assertEqual(mx.abs(g[:, 1:]).max().item(), 0.0)
        self.assertEqual(mx.abs(grad(base, base, mx.zeros_like(hit))).max().item(), 0.0)

    def test_removes_scale_and_offset_at_flat_and_sharp_positions(self):
        base = mx.array([[0.0, 0.0, 0.0], [1.0, -4.0, 3.0]])
        residual = perpendicular(mx.array([[1.0, 2.0, 4.0], [5.0, 0.0, 0.0]]), base)
        self.assertLess(mx.abs(residual.sum(-1)).max().item(), 1e-5)
        self.assertLess(mx.abs((residual * base).sum(-1)).max().item(), 1e-5)
        self.assertGreater(mx.abs(residual).sum().item(), 1.0)

    def test_train_direction_is_finite_for_both_controls(self):
        model = SimpleNamespace(
            proj=mx.zeros((8, 2048), mx.float16),
            pred=mx.zeros((32, 8)),
            succ=mx.zeros((32, 8)),
            head=mx.random.normal((32, 2048)).astype(mx.float16),
        )
        b = {
            "z": mx.random.normal((2, 7, 2048)).astype(mx.float16),
            "path": mx.broadcast_to(mx.arange(8)[None], (2, 8)),
            "pool": mx.broadcast_to(mx.arange(16)[None, None], (2, 7, 16)),
            "unary": mx.zeros((2, 7, 16)),
        }
        params = init(32, 1)
        values = []
        for blind in (False, True):
            loss, g = mx.value_and_grad(objective)(params, model, b, blind)
            values.append(loss.item())
            self.assertTrue(all(mx.isfinite(v).all().item() for v in g.values()))
            self.assertGreater(mx.abs(g["out"]).max().item(), 0.0)
        self.assertEqual(values[0], values[1])
