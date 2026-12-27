import unittest

import numpy as np


class CurrentTreeTests(unittest.TestCase):
    def test_only_labels_change_when_grading_against_other_targets(self):
        from tuning.prefix import keep

        rng = np.random.default_rng(22)
        ids = np.arange(1, 241).reshape(1, 15, 16).repeat(7, axis=0)
        q = rng.random((7, 15, 16, 16), dtype=np.float32)
        q /= q.sum(-1, keepdims=True)
        q[0] = 0
        q[0, :, :, 0] = 1
        truth = ids[..., 0]
        a = np.empty((7, 15, 2), np.float32)
        b = np.empty_like(a)
        graded = keep(ids, q, truth, slots=15, trace=a)
        np.testing.assert_array_equal(graded, keep(ids, q, truth, slots=15))
        missing = keep(ids, q, -truth, slots=15, trace=b)
        np.testing.assert_array_equal(a, b)
        self.assertTrue((np.diff(a[..., 1], axis=1) <= 0).all())
        self.assertTrue((a[0, :, 0] == 1).all())
        self.assertTrue((missing == 1).all())
        self.assertEqual(graded[0], 16)
        with self.assertRaises(ValueError):
            keep(ids, q, truth, trace=a)

    def test_width_price_and_fixed_cutoff(self):
        from tuning.current import stats

        class Predict:
            def predict(self, features):
                return features[:, 0]

        data = np.array([[2.72, 2.73, 7, 8], [3, 2.72, 6, 10]])
        row = stats(data, 2.72, Predict())
        self.assertEqual(row["fixed"]["net"], -1.72)
        self.assertEqual(row["tree"], row["oracle"])
        self.assertEqual(row["tree"]["net"], 1.28)
        self.assertEqual(row["tree"]["budget_us_per_read"], 1882.4)
