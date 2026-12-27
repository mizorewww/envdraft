import unittest

import numpy as np

from tuning.copy_view import match, options, reserve


class CopyViewTests(unittest.TestCase):
    def test_copy_ending_before_current_anchor(self):
        ids = np.arange(4096)
        ids[10:18] = ids[100:108]
        ids[-24:-16] = ids[100:108]
        self.assertEqual(match(ids, 3580), (100, 108))
        self.assertIsNone(match(ids, 3580, lag=15))
        ids[-25] = ids[9]
        self.assertEqual(match(ids, 3580), (9, 18))

    def test_holes_and_recent_window(self):
        ids = np.arange(4096)
        ids[-8:] = ids[100:108]
        valid = np.ones(4096, dtype=bool)
        valid[112] = False
        score = np.arange(1024, dtype=float)
        views = options(valid, score, 4096, None, prefix=ids)
        self.assertNotIn(108, views["qsa"])
        self.assertIn(108, views["after16"])
        self.assertNotIn(108, views["before16"])
        self.assertNotIn(116, views["after16"])
        for v in views.values():
            self.assertEqual(len(v), 2047)
            np.testing.assert_array_equal(v[-515:], np.arange(3581, 4096))
            self.assertTrue(np.all(np.diff(v) > 0))
            self.assertTrue(valid[v].all())
            self.assertTrue(set(views["qsa"][-1951:]) <= set(v))
        with self.assertRaises(ValueError):
            reserve(valid, score, 3580, (100, 108), 16, 9, False)
        with self.assertRaises(ValueError):
            options(valid, score, 4096, None, prefix=np.append(ids, 0))
