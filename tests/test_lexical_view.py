import unittest

import numpy as np

from tuning.lexical_view import bonuses, options, pairs


class LexicalViewTest(unittest.TestCase):
    def test_shared_terms_once_and_in_order(self):
        b = np.array([[1, 1, 1, 1], [3, 1, 8, 1], [5, 1, 3, 1]], dtype=np.uint32)
        lex, phrase = bonuses(b, np.array([1, 3], dtype=np.uint32))
        np.testing.assert_allclose(
            lex, [np.log(5 / 4), np.log(25 / 12), np.log(25 / 12)]
        )
        np.testing.assert_array_equal(phrase, [False, False, True])
        self.assertNotEqual(pairs(np.array([1, 10]))[0], pairs(np.array([10, 1]))[0])

    def test_holes_ties_fallback_and_future(self):
        n = 4097
        valid = np.ones(n, dtype=bool)
        valid[5] = False
        scores = np.zeros(n // 4)
        tokens = np.zeros(n, dtype=np.uint32)
        tokens[-128:] = 1
        variants = options(valid, scores, n, None, prefix=tokens)
        for idx in variants.values():
            self.assertTrue(valid[idx].all())
            np.testing.assert_array_equal(idx, variants["qsa"])
        tokens[2200:2204] = 1
        variants = options(valid, scores, n, None, prefix=tokens, only="phrase25")
        self.assertNotIn(2200, variants["qsa"])
        self.assertIn(2200, variants["phrase25"])
        with self.assertRaises(ValueError):
            options(valid, scores, n, None, prefix=np.r_[tokens, 5])
