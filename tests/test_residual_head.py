import unittest
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from tuning.refiner import rollout
from tuning.residual_head import coefficients, initial, objective, predict
from tuning.residual_space import pairs


class ResidualTests(unittest.TestCase):
    def setUp(self):
        mx.random.seed(111)

        def rand(*shape):
            return (mx.random.normal(shape) / 3).astype(mx.float16)

        self.model = SimpleNamespace(
            head=rand(100, 16), pred=rand(100, 8), succ=rand(100, 8), proj=rand(8, 16)
        )
        self.table = rand(100, 4)
        self.p = initial(3, 4, 8, 16)
        z = rand(4, 7, 16)
        u = (z @ self.model.head.T).astype(mx.float32)
        ids = mx.argsort(-u, axis=-1)[..., :64]
        self.data = {
            "z": z,
            "pool": ids,
            "unary": mx.take_along_axis(u, ids, axis=-1),
            "anchor": mx.arange(4),
        }

    def test_displacement_boundaries(self):
        plan = np.zeros((7, 4), dtype=int)
        plan[:, 3] = [0, 1, 0, 1, 1, 1, 0]
        i, j = pairs(plan, 2)
        self.assertEqual(i.tolist(), [2, 3])
        self.assertEqual(j.tolist(), [4, 5])

    def test_zero_head_reproduces_parent(self):
        ids, prob, guess, novel = predict(self.model, self.table, self.p, self.data)
        ref = rollout(self.model, self.data)
        for a, b in zip([ids, prob, guess], ref, strict=True):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-5)
        self.assertFalse(mx.any(novel).item())

    def test_future_and_blind(self):
        self.p["out"] = mx.random.normal((8, 4))
        left = mx.zeros((4, 7), dtype=mx.int32)
        right = mx.broadcast_to(mx.arange(7) >= 3, (4, 7)).astype(mx.int32)

        def run(ids, blind):
            return np.asarray(coefficients(self.p, self.model, self.data, ids, blind))

        x, y = run(left, False), run(right, False)
        np.testing.assert_array_equal(x[:, :4], y[:, :4])
        self.assertGreater(np.max(abs(x[:, 4:] - y[:, 4:])), 1e-5)
        np.testing.assert_array_equal(run(left, True), run(right, True))
        with self.assertRaises(ValueError):
            predict(self.model, self.table, self.p, self.data | {"labels": right})

    def test_full_gradient_including_missing_label_and_padding(self):
        last = mx.argsort(self.data["z"] @ self.model.head.T, axis=-1)[..., 0]
        labels = mx.where(mx.arange(7) < 5, last.astype(mx.int32), -1)
        b = self.data | {"labels": labels, "guesses": self.data["pool"][..., 0]}
        v, g = mx.value_and_grad(objective)(
            self.p, self.model, self.table, b, mx.array(False), False
        )
        self.assertTrue(mx.isfinite(v).item())
        self.assertGreater(mx.linalg.norm(g["out"]).item(), 0)
