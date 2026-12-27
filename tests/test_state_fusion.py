import unittest

import mlx.core as mx
import numpy as np

from tuning.state_fusion import initialize, inject


class FusionTest(unittest.TestCase):
    def test_training_identity_and_masked_input(self):
        with mx.stream(mx.cpu):
            mx.random.seed(2)
            p = initialize(hidden=16, rank=4)
            x = mx.random.normal((3, 8, 16)).astype(mx.bfloat16)
            h = mx.random.normal((3, 16)).astype(mx.bfloat16)
            c = mx.random.normal((3, 2))
            y, penalty = inject(p, x, h, c, False)
            self.assertTrue(mx.array_equal(x, y).item())
            self.assertEqual(penalty.item(), 0)

            def error(params):
                out, _ = inject(params, x, h, c, False)
                return out.astype(mx.float32).sum()

            g = mx.grad(error)(p)
            self.assertGreater(mx.abs(g["up"]).max().item(), 0)
            p["up"] = -0.02 * g["up"]
            after, _ = inject(p, x, h, c, False)
            self.assertTrue(mx.array_equal(after[:, 3:], x[:, 3:]).item())
            self.assertFalse(mx.array_equal(after[:, :3], x[:, :3]).item())
            for blind in [True, False]:
                a, _ = inject(p, x, h, c, blind)
                b, _ = inject(p, x, -h, -c, blind)
                self.assertEqual(mx.array_equal(a, b).item(), blind)
                self.assertTrue(np.isfinite(np.asarray(a.astype(mx.float32))).all())
