import unittest
from itertools import product

import numpy as np
from scipy.special import logsumexp, softmax

from bench.backward import messages


class BackwardTests(unittest.TestCase):
    def test_messages_agree_with_complete_enumeration(self):
        raw = np.random.default_rng(4).normal(size=(1, 7, 2, 2))
        q = softmax(raw, axis=-1)
        values = messages(q, raw)
        np.testing.assert_array_equal(values[:, -1], 0)
        for depth in range(6):
            expected = []
            for start in (0, 1):
                scores, logs = [], []
                for path in product([0, 1], repeat=6 - depth):
                    edges = [
                        (0, depth + j + 1, a, b)
                        for j, (a, b) in enumerate(
                            zip((start, *path[:-1]), path, strict=True)
                        )
                    ]
                    scores.append(sum(raw[ix] for ix in edges))
                    logs.append(sum(np.log(q[ix]) for ix in edges))
                expected.append(
                    [max(logs), logsumexp(2 * np.array(logs)), logsumexp(scores)]
                )
            expected = np.array(expected)
            expected[:, 2] -= expected[:, 2].max()
            np.testing.assert_allclose(values[0, depth], expected, atol=1e-6)

    def test_never_uses_dummy_edges_at_anchor(self):
        raw = np.zeros((3, 7, 2, 2))
        before = messages(softmax(raw, axis=-1), raw)
        raw[:, 0] = 900
        np.testing.assert_array_equal(messages(softmax(raw, axis=-1), raw), before)
        with self.assertRaises(ValueError):
            messages(raw, raw[:, :-1])
