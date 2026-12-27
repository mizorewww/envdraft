import unittest

import numpy as np


class LongRouteTests(unittest.TestCase):
    def test_prefix_matches_native(self):
        from tuning.longroute import features

        out = [248058, 198, 15, 15, 90, 700, 15]
        self.assertEqual(
            features(True, 6, 7, 5, True, out), [1, 6, 7, 5, 1, 5, 3, 3, 1, 1, 4]
        )
        self.assertEqual(
            features(True, 49, 3, 8, False, out + [700] * 43),
            [1, 32, 3, 8, 0, 1, 32, 0, 0, 0, 0],
        )

    def test_confidence_follows_selected_parent(self):
        from tuning.longroute import confidence

        p = np.zeros((1, 15, 2, 2))
        p[..., 0, 1] = 1.0
        p[..., 1, :] = [0.25, 0.75]
        feats = confidence(p)[0]
        np.testing.assert_allclose(feats[:4], [0.75, 5.5 / 7, 0.75, 0.75])
        self.assertAlmostEqual(feats[4], sum(0.75**k for k in range(7, 15)))

    def test_cost_is_strict_and_counts_each_dispatch(self):
        from sklearn.tree import DecisionTreeRegressor

        from tuning.longroute import report

        a = np.zeros((2, 13))
        a[:, 0] = [0, 1]
        a[:, -2:] = [[8, 10], [6, 9]]
        tree = DecisionTreeRegressor().fit(a[:, :-2], [2, 3])
        decision = report({"history": tree}, a, 2)["history"]
        self.assertEqual(decision, {"calls": 1, "extra": 3, "net": 1})
