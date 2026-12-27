import unittest

import numpy as np

from tuning.renew import SHORT, ar_chain, charge, continuation, hindsight, proposals


class RenewTest(unittest.TestCase):
    def test_missed_tip_or_early_end_never_receives_teacher_credit(self):
        base = np.array([4, 3, 3, 2, 1])
        tip = np.array([2, 2, 2, 0, 3])
        got = continuation(base, tip, np.array([2, 1, 2, 0, 0]))
        np.testing.assert_array_equal(got, [5, 3, 3, 2, 1])
        with self.assertRaises(ValueError):
            continuation(np.ones(5, dtype=int), tip, tip)

    def test_launch_is_charged_on_a_miss(self):
        base = np.array([1, 2, 1])
        steps, wide, ms = charge(base, base, np.array([True, False, False]), 31)
        self.assertEqual((steps, wide), (2, 1))
        self.assertAlmostEqual(ms, 31 + SHORT)

    def test_dp_vs_enumeration(self):
        rng = np.random.default_rng(52)
        for n in range(1, 14):
            for _ in range(8):
                x = np.minimum(np.arange(n, 0, -1), rng.integers(1, 9, n))

                def oracle(i, n=n, x=x):
                    if i == n:
                        return 0.0
                    return min(
                        [SHORT + oracle(i + x[i])]
                        + [
                            30.5 + oracle(max(i + x[i], j + x[j]))
                            for j in range(i + 1, i + x[i])
                        ]
                    )

                self.assertAlmostEqual(hindsight(x, None, 30.5)[2], oracle(0))

    def test_first_position_oracle_stops_after_one_wrong_token(self):
        self.assertEqual(
            ar_chain([1, 1, 1, 0, 1, 1, 0], 3).tolist(), [3, 3, 2, 1, 3, 2, 1]
        )

    def test_confidence_uses_only_generated_branch(self):
        pool = np.arange(112).reshape(1, 7, 16) + 500
        prob = np.zeros((1, 7, 16, 16))
        prob[:, :, :, 5] = 0.99
        prob[:, :, :, 7] = 0.01
        depth, confidence = proposals(pool, prob, pool[:, :, 5])
        self.assertEqual(depth.item(), 7)
        self.assertAlmostEqual(confidence.item(), 0.99**7)
