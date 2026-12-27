import unittest
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from tuning.prefix import distribution
from tuning.refiner import changes, expected, initialize, objective, residual, rollout


class RefinerTests(unittest.TestCase):
    def setUp(self):
        with mx.stream(mx.cpu):
            mx.random.seed(40)
            self.net = SimpleNamespace(
                head=mx.random.normal((96, 32)) * 0.15,
                pred=mx.random.normal((96, 8)) * 0.5,
                succ=mx.random.normal((96, 8)) * 0.5,
                proj=mx.random.normal((8, 32)) * 0.2,
            )
            z = mx.random.normal((4, 7, 32))
            logits = z @ self.net.head.T
            pool = mx.argsort(-logits, axis=-1)[..., :64].astype(mx.int32)
            self.batch = {
                "z": z,
                "pool": pool,
                "anchor": mx.arange(4),
                "unary": mx.take_along_axis(logits, pool, axis=-1),
            }
            self.p = initialize(318, 32, 16)

    def test_identity_and_free_generation(self):
        with mx.stream(mx.cpu):
            b = self.batch
            expected_pool, expected_prob = distribution(b["z"], b["anchor"], self.net)
            for params in [None, self.p]:
                pool, prob, guess = rollout(self.net, b, params)
                np.testing.assert_array_equal(np.asarray(pool), expected_pool)
                np.testing.assert_allclose(np.asarray(prob), expected_prob, atol=2e-6)
                previous = np.zeros(4, int)
                for d in range(7):
                    previous = expected_prob[np.arange(4), d, previous].argmax(-1)
                    np.testing.assert_array_equal(
                        np.asarray(guess[:, d]),
                        expected_pool[np.arange(4), d, previous],
                    )

    def test_future_tokens_and_gradients_are_invisible(self):
        with mx.stream(mx.cpu):
            b = self.batch
            head = self.net.head
            center = expected(head, b["pool"], b["unary"])
            y = b["pool"][..., 0]
            self.p["up"] = mx.random.normal((16, 32)) * 0.01

            def run(y, blind=False):
                return residual(self.p, b["z"], changes(head, y, center, blind))

            a = run(y)
            alt = mx.where(mx.arange(7)[None, :] == 3, (y + 1) % 96, y)
            after = run(alt)
            self.assertTrue(mx.array_equal(a[:, :4], after[:, :4]).item())
            self.assertTrue(mx.array_equal(a[:, 0], mx.zeros_like(a[:, 0])).item())
            self.assertFalse(mx.array_equal(a[:, 4], after[:, 4]).item())
            self.assertTrue(mx.array_equal(run(alt, True), run(y, True)).item())
            fn = lambda x: mx.sum(residual(self.p, b["z"], x)[:, :4])
            g = mx.grad(fn)(changes(head, y, center, False))
            self.assertEqual(mx.abs(g[:, 4:]).max().item(), 0)
            self.assertGreater(mx.abs(g[:, :4]).max().item(), 0)

    def test_gradients_and_held_out_labels(self):
        with mx.stream(mx.cpu):
            b = self.batch
            _, _, guess = rollout(self.net, b)
            b["guesses"] = guess
            b["labels"] = mx.where(mx.arange(7)[None, :] < 5, b["pool"][..., 1], -1)
            for blind in [True, False]:
                loss, g = mx.value_and_grad(objective)(
                    self.p,
                    b,
                    self.net,
                    blind,
                    mx.array([[True], [False], [False], [True]]),
                )
                self.assertTrue(mx.isfinite(loss).item())
                self.assertGreater(mx.abs(g["up"]).max().item(), 0)
                p = self.p | {"up": -1e-2 * g["up"]}
                a = rollout(self.net, b, p, blind=blind)
                other = rollout(
                    self.net,
                    {k: b[k] for k in ("z", "pool", "unary", "anchor")},
                    p,
                    blind=blind,
                )
                for x, y in zip(a, other, strict=True):
                    self.assertTrue(mx.array_equal(x, y).item())
