import unittest

import mlx.core as mx
import numpy as np

from tuning.branch import init
from tuning.branch_replay import plan, reranker, score
from tuning.prefix import keep


class TestReplay(unittest.TestCase):
    def test_equivalent_to_frozen_engine_with_zero_residual(self):
        rng = np.random.default_rng(513)
        n = 32
        pool = np.broadcast_to(np.arange(16, dtype=np.int32), (n, 7, 16)).copy()
        weights = rng.exponential(1, (n, 7, 16, 16)).astype("f") ** 3
        probs = weights / weights.sum(-1, keepdims=True)
        labels = probs[:, :, 0].argmax(-1)
        z = rng.normal(size=(n, 7, 2048)).astype("e")
        head = mx.random.normal((16, 2048)).astype(mx.float16)
        f = reranker(init(32, 42), z, np.zeros(n, np.int32), head, pool, "full", 1.0)
        plain = plan(pool, probs)
        zero = plan(pool, probs, f)
        for a, b in zip(plain, zero, strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(score(zero, labels), keep(pool, probs, labels))

    def test_first_proposal_reads_anchor_not_any_labels(self):
        pool = np.broadcast_to(np.arange(16, dtype=np.int32), (3, 7, 16))
        probs = np.full((3, 7, 16, 16), 1 / 16, dtype="f")
        chosen = []

        def visit(slot, parent, d, t, q):
            chosen.append((slot, parent.copy(), d.copy()))
            return q

        tree = plan(pool, probs, visit)
        self.assertEqual(len(chosen), 7)
        for slot, p, d in chosen:
            self.assertTrue(np.all(p <= slot))
            self.assertTrue(np.all(d <= slot))
        self.assertTrue(np.all(score(tree, np.full((3, 7), -1)) == 1))
        self.assertTrue(np.all(score(tree, np.zeros((3, 7), int)) >= 2))
