import itertools
import unittest

import numpy as np

from tuning.prefix import keep
from tuning.widths import comparison, solve


class WidthTests(unittest.TestCase):
    def test_exact_cost_matches_every_schedule(self):
        rng = np.random.default_rng(97)
        prices = np.array([13.0, 18.0, 20.0])
        for n in range(1, 7):
            lengths = rng.integers(1, n + 1 - np.arange(n)[:, None], size=(n, 3))
            best = np.full((n, 3), np.inf)
            for actions in itertools.product(range(3), repeat=n):
                cost = np.zeros(n + 1)
                for i in reversed(range(n)):
                    w = actions[i]
                    cost[i] = prices[w] + cost[i + lengths[i, w]]
                    best[i, w] = min(best[i, w], cost[i])
            np.testing.assert_array_equal(solve(lengths, prices), best)

    def test_less_progress_can_skip_a_bad_start(self):
        lengths = np.ones((10, 2), int)
        lengths[[0, 2, 3, 5]] = [[2, 3], [4, 8], [2, 2], [4, 5]]
        prices = np.array([20.205, 22.662])
        dp = solve(lengths, prices)
        self.assertAlmostEqual(dp[0, 0], 42.867)
        self.assertAlmostEqual(dp[0, 1], 65.529)

    def test_no_future_truth_in_mass_policy(self):
        pool = np.broadcast_to(np.arange(8), (8, 7, 8))
        prob = np.broadcast_to([0.91, 0.09, 0, 0, 0, 0, 0, 0], (8, 7, 8, 8))
        rows = []
        for value in [0, 30]:
            trace = np.empty((8, 7, 2))
            gold = np.where(np.arange(1, 8) < (8 - np.arange(8))[:, None], value, -1)
            by = np.empty((8, 8), int)
            retained = keep(pool, prob, gold, trace=trace, by_width=by)
            np.testing.assert_array_equal(by[:, 7], retained)
            mass = trace[:, :, 1]
            rows.append((mass, comparison(by, mass, np.arange(11.0, 19.0))))
        np.testing.assert_array_equal(rows[0][0], rows[1][0])
        for key in ("mass_rate", "mass_340"):
            self.assertEqual(
                np.argmax(rows[0][1][key]["counts"]),
                np.argmax(rows[1][1][key]["counts"]),
            )
        self.assertNotEqual(rows[0][1]["fixed8"], rows[1][1]["fixed8"])

    def test_bad_transition_or_price(self):
        for lengths, costs in [
            ([[0]], [1]),
            ([[2]], [1]),
            ([[1]], [np.nan]),
            ([[1]], [-1]),
        ]:
            with self.assertRaises(ValueError):
                solve(np.array(lengths), np.array(costs))
