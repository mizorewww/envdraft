import unittest

import numpy as np

from tuning.qsa import candidates, hits


class IndexerTest(unittest.TestCase):
    def test_complete_past_blocks_only_and_equal_budgets(self):
        rng = np.random.default_rng(13)
        for n in range(2052, 2056):
            scores = np.arange(n // 4, dtype=float)
            tokens = np.arange(n + 128)
            for budget in (64, 128, 256):
                choices = candidates(n, scores, budget, rng)
                for idx in choices.values():
                    self.assertEqual(len(np.unique(idx)), budget)
                    self.assertTrue(((idx >= 0) & (idx < n)).all())
                    corrupt = tokens.copy()
                    corrupt[n:] = -1
                    np.testing.assert_array_equal(tokens[idx], corrupt[idx])
                half = budget // 2
                end = (n - half) // 4 * 4
                np.testing.assert_array_equal(
                    np.sort(choices["qsa"][:half]), np.arange(end - half, end)
                )
            with self.assertRaises(ValueError):
                candidates(n, np.append(scores, 1e9), 64, rng)

    def test_pairs_are_contiguous_in_original_history(self):
        past = np.array([8, 12, 14, 9, 3, 1, 2, 6])
        selected = np.array([0, 1, 4, 5])
        self.assertEqual(hits(past, selected, 9, 3), (True, True))
        self.assertEqual(hits(past, selected, 12, 3), (True, False))
        self.assertEqual(hits(past, selected, 6, 8), (True, False))
        self.assertEqual(hits(past, selected, 3, 6), (False, False))
