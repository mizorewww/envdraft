import unittest

from bench.paired_drafts import compare
from bench.swe300 import CASES


def suite():
    return [
        [
            {
                "case": k,
                "n": 3,
                "digest": k,
                "route": "toolwide",
                "decode": 3.1,
                "cycles": 1,
                "rows": 8,
                "audit": {"finish": "stop", "prompt": 5, "cached": 0, "count": 3},
            }
            for k in sorted(CASES)
        ]
        for _ in range(4)
    ]


class Paired(unittest.TestCase):
    def test_digest_and_finish_changes_stay_in_full_sweep(self):
        groups = suite()
        groups[1][2]["digest"] = "other"
        groups[2][2]["audit"]["finish"] = "length"
        result = list(compare(groups))
        self.assertEqual(len(result), 84)
        self.assertEqual(sum(not row[-1] for row in result), 2)
        self.assertEqual([result[i * 21][2] for i in range(4)], [0, 1, 1, 0])

    def test_incomplete_contaminated_or_changed_prompt_rejected(self):
        for k, value in [("cached", 3), ("prompt", 6), ("count", 4)]:
            groups = suite()
            groups[2][1]["audit"][k] = value
            with self.assertRaises(ValueError):
                list(compare(groups))
        groups = suite()
        groups[2].pop()
        with self.assertRaises(ValueError):
            list(compare(groups))
