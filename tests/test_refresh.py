import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX not installed")
class RefreshTests(unittest.TestCase):
    def test_cutoff_for_gold_at_head_boundary_and_below(self):
        import mlx.core as mx

        from tuning.fit import rival_pool

        with mx.stream(mx.cpu):
            scores = mx.broadcast_to(mx.arange(20, dtype=mx.float32), (3, 20))
            labels = mx.array([19, 4, 1])
            ids, cutoff = rival_pool(scores, labels)
            self.assertEqual(cutoff.tolist(), [3, 3, 4])
            for y, seq in zip(labels.tolist(), ids.tolist(), strict=True):
                ref = [n for n in reversed(range(20)) if n != y]
                self.assertEqual(seq, [y, *ref[:16]])
            grad = mx.grad(lambda s: rival_pool(s, labels)[1].sum())(scores)
            self.assertEqual(grad.sum(-1).tolist(), [1, 1, 1])
            self.assertEqual(grad.argmax(-1).tolist(), [3, 3, 4])
            with self.assertRaises(ValueError):
                rival_pool(scores, labels, k=20)

    def test_missing_first_edge_does_not_silence_suffix_or_include_padding(self):
        import mlx.core as mx

        from tuning.fit import score

        with mx.stream(mx.cpu):
            net = SimpleNamespace(
                head=mx.eye(20),
                proj=mx.zeros((4, 20)),
                pred=mx.zeros((20, 4)),
                succ=mx.zeros((20, 4)),
            )
            z = mx.broadcast_to(mx.arange(20, dtype=mx.float32) / 10, (1, 7, 20))
            y = mx.array([[1, 18, 0, 0, 0, 0, 0]])
            valid = mx.arange(7)[None, :] < 2
            labels = (
                y,
                valid,
                mx.zeros_like(y),
                mx.zeros_like(y),
                valid & False,
                mx.broadcast_to(mx.arange(4, 20), (1, 7, 16)),
                mx.array([False]),
            )

            def loss(x):
                return score(
                    x, net, labels, prefix_loss=True, margin=True, refresh=True
                )

            grad = mx.grad(loss)(z)
            self.assertTrue(mx.isfinite(grad).all().item())
            self.assertLess(grad[0, 0, 1].item(), 0)
            self.assertLess(grad[0, 1, 18].item(), 0)
            self.assertEqual(mx.abs(grad[0, 2:]).sum().item(), 0)
            with self.assertRaises(ValueError):
                score(z, net, labels, measure=True, prefix_loss=True, refresh=True)
