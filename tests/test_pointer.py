import unittest

import numpy as np

from tuning.pointer import Pointer, bound


class PointerTests(unittest.TestCase):
    def test_siblings_cannot_see_hypothetical_tokens_in_each_other(self):
        from tuning.pointer_tree import Branch

        root = Branch()
        root.push(1, False)
        a = root.child(2).child(1)
        b = root.child(3).child(1)
        self.assertEqual(list(a.offer()), [2])
        self.assertEqual(list(b.offer()), [3])
        self.assertFalse(root.offer())
        self.assertEqual(list(b.child(4).child(1).offer()), [4, 3])
        self.assertEqual(list(b.offer()), [3])

    def test_descendant_of_wrong_branch_earns_nothing(self):
        from tuning.pointer_tree import grade

        parent = np.array([[0, 0, 0, 1, 2]])
        depth = np.array([[0, 1, 1, 2, 2]])
        token = np.array([[0, 8, 9, 3, 4]])
        values = grade((parent, token, depth), np.array([[9, 3]]))
        self.assertEqual([int(x[0]) for x in values], [2, 2])
        parent[0, 4] = 4
        with self.assertRaises(ValueError):
            grade((parent, token, depth), np.array([[9, 3]]))

    def test_long_suffix_precedes_shorter_match_and_keeps_identity(self):
        from tuning.pointer_cache import Context, merge

        state = Context()
        for t in [1, 2, 3, 4, 5]:
            state.push(t, False)
        state.reset()
        for t in [3, 4, 6, 1, 2, 3, 4]:
            state.push(t, True)
        offered = state.offer()
        self.assertEqual(list(offered)[:2], [5, 6])
        self.assertEqual(offered[5], (4, 1, 1, 8, 0))
        self.assertEqual(offered[6], (2, 1, 2, 5, 1))
        merged = merge([8, 5], offered)
        self.assertEqual([row[0] for row in merged[:4]], [8, 5, 6, -1])
        self.assertEqual(merged[1][1:], offered[5])
        with self.assertRaises(ValueError):
            merge([8, 8], offered)

    def test_clipping_after_first_miss_and_padding(self):
        import mlx.core as mx

        from tuning.pointer_fit import grade

        y = np.zeros((1, 15, 17), bool)
        y[:, :, 0] = True
        y[:, 1, :] = False
        y[:, 1, 16] = True
        y[:, 4, :] = False
        block = {
            "match": mx.array(y),
            "base": mx.array(y, dtype=mx.float32),
            "x": mx.zeros((1, 15, 17, 1)),
            "valid": mx.ones((1, 15, 17), dtype=mx.bool_),
        }
        params = {key: mx.zeros((1, 1)) for key in ("w", "b", "out")}
        result = grade(params, block)
        self.assertEqual(result["stock_chain"], [2, 2])
        self.assertEqual(result["learned_chain"], [5, 5])
        self.assertEqual(result["gained"], [3, 3])

    def test_prefer_longer_and_then_recent_no_crossing(self):
        p = Pointer([[4, 5, 6, 4, 5, 7], [1, 5, 8], [9, 5, 10]])
        p.append(4)
        p.append(5)
        self.assertEqual(list(p.propose(3)), [7, 6, 10])
        p.begin()
        p.append(7)
        self.assertFalse(p.propose())

    def test_no_future_continuations_and_no_duplicate_votes(self):
        p = Pointer([])
        for t in [11, 12, 13, 11, 12]:
            p.append(t)
        self.assertEqual(list(p.propose()), [13])
        p.append(14)
        p.append(12)
        self.assertEqual(list(p.propose()), [14, 13])
        p.append(13)
        p.append(12)
        self.assertEqual(list(p.propose()), [13, 14])

    def test_only_the_correct_prefix_counts(self):
        row = bound(np.array([[True, False, True], [True, True, True]]))
        self.assertEqual(row, {"total": 6, "mean": 3.0})
