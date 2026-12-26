import unittest

import numpy as np

from bench.lattice import Step
from bench.tree import Data, N, loss, priority


class TreeTests(unittest.TestCase):
    def step(self):
        ids = np.arange(1, 49).reshape(3, 16)
        prob = np.zeros((3, 16, 16))
        prob[:, :, 0:4] = 0.23
        prob[:, :, 5] = 0.08
        return Step(
            0,
            1,
            2,
            4,
            0,
            np.array([]),
            np.array([500, 1, 17, 6]),
            np.array([65535, 0, 1, 0]),
            np.ones((4, 2)),
            np.ones(4),
            ids,
            prob,
            np.array([6, 17, 33]),
        )

    def test_wrong_parent_cannot_hit(self):
        step = self.step()
        self.assertEqual(step.labels()[1].tolist(), [True, False, False, True])
        # This synthetic tree deliberately includes a fifth-ranked child.
        with self.assertRaisesRegex(ValueError, "frontier"):
            step.oracle()
        step.prob[0, 0, 0] = 0
        self.assertEqual(step.oracle(), (1, 2, 4, 4))

    def test_constraint_and_missing_draft(self):
        step = self.step()
        step.chain = np.array([6, 17, 90])
        step.candidates = np.zeros((0, 16))
        self.assertEqual(step.oracle(), (1, 2, 3, 3))
        step.retained = 2
        with self.assertRaisesRegex(ValueError, "retained mismatch"):
            step.labels()

    def test_full_lattice_and_predecessor(self):
        step = self.step()
        step.tokens[-1] = 5
        self.assertEqual(step.oracle(), (1, 1, 1, 4))
        step.prob[1, 5, 0] = 0
        self.assertEqual(step.oracle(), (1, 1, 1, 2))

    def data(self):
        rng = np.random.default_rng(10)
        return Data(
            rng.normal(size=(8, N, 3)),
            rng.normal(size=(8, N)),
            np.tile(np.arange(N) // 2, (8, 1)),
            rng.integers(2, size=(8, N)),
            np.arange(8),
        )

    def test_top_k_preserves_ancestry(self):
        data = self.data()
        ranks = priority(data, np.ones(3))[0]
        for row, parents in zip(ranks, data.parents):
            keep = set(np.argsort(-row, kind="stable")[:7] + 1)
            self.assertTrue(all(parents[i - 1] in keep | {0} for i in keep))

    def test_soft_budget_gradient(self):
        data = self.data()
        w = np.array([0.2, -0.1, 0.15])
        fn = lambda w: loss(w, data, 0.25, 0.03)
        _, g = fn(w)
        h = 0.0005
        fd = [(fn(w + d)[0] - fn(w - d)[0]) / (2 * h) for d in h * np.eye(3)]
        np.testing.assert_allclose(g, fd, atol=0.001)
