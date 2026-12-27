import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from tuning.distill import TeacherLabels, auxiliary, prefix_weights, runner_up
from tuning.fit import score
from tuning.teacher import TOP


class DistillationTests(unittest.TestCase):
    def test_confidence_is_causal(self):
        with mx.stream(mx.cpu):
            t = mx.zeros((2, 5, 2))
            c, u, e = prefix_weights(t)
            np.testing.assert_allclose(c, 0.5)
            np.testing.assert_allclose(u[0], [1, 0.5, 0.25, 0.125, 0.0625])
            np.testing.assert_allclose(e[0], [1, 1, 0.5, 0.25, 0.125])
            t[:, 2, 0] = 100
            _, changed_u, changed_e = prefix_weights(t)
            np.testing.assert_array_equal(changed_u[:, :3], u[:, :3])
            np.testing.assert_array_equal(changed_e[:, :4], e[:, :4])
            self.assertGreater(changed_u[0, 3].item(), u[0, 3].item())

    def test_runner_up_does_not_flatten_winner(self):
        with mx.stream(mx.cpu):
            t = mx.array([[[2.0, 1.0, -1.0]]])
            x = mx.array([[[3.0, 1.5, 0.0]]])
            c, *_ = prefix_weights(t)

            def f(x):
                return runner_up(x, t, c).sum()

            dx = mx.grad(f)(x)
            self.assertLess(dx[0, 0, 0].item(), 0)
            self.assertAlmostEqual(dx.sum().item(), 0, places=5)
            self.assertAlmostEqual(f(x + 3).item(), f(x).item(), places=6)
            for i in range(3):
                d = mx.zeros_like(x)
                d[0, 0, i] = 0.003
                fd = (f(x + d) - f(x - d)) / 0.006
                self.assertAlmostEqual(fd.item(), dx[0, 0, i].item(), places=4)

    def test_invalid_offsets_and_shifted_labels(self):
        row = {"serial": 1, "split": "train", "top_sha256": "00" * 32}
        a = SimpleNamespace(
            data=SimpleNamespace(meta=[row], steps=[SimpleNamespace(offset=1)]),
            owner=[0],
            shift=[1],
            gold=[[10, 9, -1]],
        )
        live = np.zeros(4, TOP)
        live["ids"][2:, 0] = [10, 9]
        with mx.stream(mx.cpu), patch("tuning.distill.read_teacher", return_value=live):
            ids, _ = TeacherLabels(None, a).batch([0])
            np.testing.assert_array_equal(ids[0, :, 0], [10, 9, 0])
            a.shift = [0]
            with self.assertRaises(ValueError):
                TeacherLabels(None, a)
            row["split"] = "dev"
            with self.assertRaisesRegex(ValueError, "non-training"):
                TeacherLabels(None, a)

    def test_only_training_accepts_teacher(self):
        for options in ({"measure": True}, {"prefix_loss": True}, {"refresh": True}):
            with self.assertRaisesRegex(ValueError, "training objective"):
                score(None, None, None, teacher=(None, None), **options)

    def test_padding_has_no_gradient(self):
        with mx.stream(mx.cpu):
            model = SimpleNamespace(
                proj=mx.eye(4), pred=mx.ones((9, 4)), succ=mx.eye(9, 4)
            )
            z = mx.ones((1, 3, 4))
            target = (mx.array([[[0, 1, 2]] * 3]), mx.array([[[1.0, 0.0, -2.0]] * 3]))

            def f(z, raw):
                return auxiliary(
                    model,
                    z,
                    raw,
                    mx.zeros((1, 3), dtype=mx.int32),
                    mx.array([[True, True, False]]),
                    mx.ones((1, 3)),
                    target,
                )

            a, b = mx.grad(f, argnums=(0, 1))(z, mx.ones((1, 3, 9)))
            for g in (a, b):
                np.testing.assert_array_equal(g[0, 2], 0)
                self.assertGreater(mx.max(mx.abs(g[0, 1])).item(), 0)
