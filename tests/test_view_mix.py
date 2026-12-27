import unittest

import numpy as np

from tuning.prefix import keep
from tuning.view_mix import calibrated, mix


class MixTest(unittest.TestCase):
    def test_disjoint_paths_do_not_exchange_children(self):
        p = np.ones((1, 7, 16, 16), dtype="f") * 1e-5
        p[..., 0] = 1 - 15e-5
        pool = np.arange(112).reshape(1, 7, 16)
        a = calibrated(pool, p)
        b = calibrated(pool + 1000, p)
        gold = pool[:, :, 0].copy()
        gold[:, 1:] += 1000
        np.testing.assert_array_equal(mix(a, b, 0.5, gold), [2])

    def test_permuted_candidate_ids_carry_local_parents(self):
        rng = np.random.default_rng(11)
        pool = np.arange(112).reshape(1, 7, 16)
        prob = rng.uniform(size=(1, 7, 16, 16)).astype("f")
        prob[:, 0] = prob[:, 0, :1]
        gold = pool[:, :, 1]
        prev = 0
        for d in range(7):
            prob[0, d, prev, 1] = 120
            prev = 1
        prob[:, 0] = prob[:, 0, :1]
        prob /= prob.sum(-1, keepdims=True)
        left = calibrated(pool, prob)
        right = calibrated(pool[:, :, ::-1], prob[:, :, ::-1, ::-1])
        for ratio in (0, 0.25, 0.5, 1):
            np.testing.assert_array_equal(
                mix(left, right, ratio, gold), keep(pool, prob, gold)
            )
            np.testing.assert_array_equal(mix(left, right, ratio, gold), [8])

    def test_exact_single_source(self):
        rng = np.random.default_rng(37)
        ids = np.arange(80 * 112).reshape(80, 7, 16)
        prob = rng.uniform(size=(80, 7, 16, 16)).astype("f")
        prob /= prob.sum(-1, keepdims=True)
        gold = ids[:, :, 0]
        a = calibrated(ids, prob)
        b = calibrated(ids + 1, prob)
        np.testing.assert_array_equal(mix(a, b, 0, gold), keep(ids, prob, gold))
