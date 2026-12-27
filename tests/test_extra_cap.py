import unittest

from tuning.shifts import capped_positions


class CapTest(unittest.TestCase):
    def test_keeps_all_primary_and_preserves_unbalanced_short_extras(self):
        meta = [{"case": c, "split": "train"} for c in ("a", "b", "c", "a")]
        owners = [0, 1, 2, 3] * 10 + [2]
        ids, n = capped_positions(owners, meta, {"a", "b"}, 12, 318)
        again, _ = capped_positions(owners, meta, {"b", "a"}, 12, 318)
        self.assertEqual(list(ids), list(again))
        self.assertEqual(len(set(ids)), 33)
        self.assertEqual(n, 22)
        self.assertTrue({i for i, k in enumerate(owners) if k == 2} <= set(ids))
        meta[3]["split"] = "dev"
        with self.assertRaises(ValueError):
            capped_positions(owners, meta, {"a", "b"}, 12, 318)
