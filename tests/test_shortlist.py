import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tuning.shortlist import bigrams, combine, coverage


class ShortlistTest(unittest.TestCase):
    def test_support_does_not_count_duplicates_or_dev(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "data"
            root.mkdir()
            with root.with_suffix(".jsonl").open("w") as f:
                for serial, (digest, split, seq) in enumerate(
                    [
                        ("a", "train", [1, 2, 1, 2, 3]),
                        ("a", "train", [1, 2, 1, 2, 3]),
                        ("b", "dev", [1, 2, 3]),
                        ("c", "train", [2, 3, 4]),
                    ]
                ):
                    np.array(seq, "<u4").tofile(root / f"{serial}.ids")
                    print(
                        json.dumps(
                            {
                                "mode": "tree",
                                "profile": "all",
                                "split": split,
                                "serial": serial,
                                "digest": digest,
                            }
                        ),
                        file=f,
                    )
            rows = bigrams(root)
            self.assertEqual(np.count_nonzero(rows >= 0), 1)
            self.assertEqual(rows[2, 0], 3)

    def test_precedence_and_visible_parent(self):
        ctx = np.zeros((2, 48, 6), np.int32)
        ctx[..., 0] = np.arange(48)
        ctx[:, 23, 1] = 5
        table = np.full((5, 48), -1, np.int32)
        table[2, :3] = [5, 51, 88]
        ctx_before = ctx.copy()
        x = combine(ctx, np.arange(22, 70), np.array([2, 1]), table)
        np.testing.assert_array_equal(ctx, ctx_before)
        np.testing.assert_array_equal(x[:, :48], ctx)
        for i in range(2):
            valid = x[i, :, 0]
            tokens = valid[valid >= 0]
            self.assertEqual(len(set(tokens)), len(tokens))
            self.assertEqual(88 in tokens, i == 0)
        with self.assertRaises(ValueError):
            combine(ctx, np.arange(22, 70), np.array([-1, 1]), table)

    def test_first_unsupported_edge_ends_prefix(self):
        gold = np.array([[1, 2, 3, -1]])
        offers = np.full((1, 4, 144, 6), -1, int)
        offers[0, 0, 0, 0] = 1
        offers[0, 1, 118, 0] = 2
        offers[0, 2, 5, 0] = 3
        result = coverage(gold, offers)
        self.assertEqual(result["both"][1]["total"], 2)
        self.assertEqual(result["all"][1]["total"], 4)
        self.assertEqual(result["available"], result["all"])
