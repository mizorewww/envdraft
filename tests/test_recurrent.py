import unittest
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from tuning.recurrent import advance, init, inputs, residual
from tuning.recurrent_tree import Policy


class RecurrentTest(unittest.TestCase):
    def test_branch_state_is_inherited_from_selected_parent(self):
        mx.random.seed(364)
        net = SimpleNamespace(
            pred=mx.random.normal((16, 4)), succ=mx.random.normal((16, 4))
        )
        p = init(6, 4, 8)
        p["out"] = mx.random.normal((6, 4))
        policy = Policy(None, None, p, net.succ)
        z = mx.random.normal((2, 8))
        ids = mx.array([[1, 2, 3], [4, 5, 6]])
        logits = mx.zeros((2, 3))

        def update(parent, prev):
            return policy.rescore(net, logits, z, ids, mx.array(parent), prev)

        update([1, 2], None)
        update([8, 9], np.array([0, 0]))
        final = update([3, 7], np.array([0, 1]))
        xs = inputs(net, z, mx.array([3, 7])) @ p["input"] + p["bias"]
        expected = advance(p, xs, mx.stack([policy.states[0][0], policy.states[1][1]]))
        np.testing.assert_allclose(
            np.asarray(final),
            np.asarray(residual(p, expected, ids, net.succ)),
            atol=1e-6,
        )
        with self.assertRaises(ValueError):
            update([3, 7], np.array([1, 3]))
        with self.assertRaises(ValueError):
            update([1, 2], None)

    def test_zero_initialization_keeps_scores(self):
        params = init(3, 4, 8)
        h = mx.ones((2, 3))
        delta = residual(params, h, mx.array([[2, -1], [1, 4]]), mx.ones((8, 4)))
        self.assertTrue((delta == 0).all().item())
