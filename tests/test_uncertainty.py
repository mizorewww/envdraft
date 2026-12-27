import unittest

import numpy as np

from tests.test_direct import fixture
from tuning.uncertainty import promote, reason


class Hindsight(unittest.TestCase):
    def test_preserve_pool_and_stop_at_miss(self):
        s = fixture()
        gold = s.future[None].astype(int)
        gold[0, 1] = 500
        ids = s.candidates[None]
        q = s.prob[None]
        c = np.full((1, 7), 0.7)
        i0, p0 = promote(ids, q, gold, c, False)
        np.testing.assert_array_equal(i0, ids)
        np.testing.assert_allclose(p0.sum(-1), 1)
        self.assertAlmostEqual(p0[0, 0, 0, -1], 0.7)
        np.testing.assert_array_equal(p0[0, 0, 1:], q[0, 0, 1:])
        np.testing.assert_array_equal(p0[0, 1:], q[0, 1:])
        i1, p1 = promote(ids, q, gold, c, True)
        self.assertEqual(i1[0, 1, -1], 500)
        self.assertAlmostEqual(p1[0, 2, -1, -1], 0.7)
        np.testing.assert_allclose(p1.sum(-1), 1)
        self.assertNotEqual(ids[0, 1, -1], 500)
        self.assertEqual(q[0, 0, 0, -1], 1 / 16)

    def test_native_rank_and_short_response(self):
        s = fixture()
        self.assertEqual(reason(s), "rank")
        s.prob[0, 0] = 0
        s.prob[0, 0, -1] = 1
        self.assertEqual(reason(s), "budget")
        _, probs = promote(
            s.candidates[None],
            s.prob[None],
            s.future[None],
            np.full((1, 7), 0.9),
            False,
        )
        self.assertTrue(np.isfinite(probs).all())
        np.testing.assert_array_equal(probs[0, 0], s.prob[0])
        s.future[0] = 501
        self.assertEqual(reason(s), "outside")
