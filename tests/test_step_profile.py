import unittest

from bench.step_profile import Step, check, kind, totals


class StepProfileTest(unittest.TestCase):
    def setUp(self):
        self.a = Step(0, 16, 8, 8, 5, 4, 0, 12, 0, 1, 1, 18.00004, 19, 16, 1, 1)
        self.end = Step(1, 21, 1, 16, 1, 0, 15, 64, 0, 0, 0, 12, 13, 12, 0, 0)
        self.req = {
            "speculation": {
                "cycles": 1,
                "drafted_tokens": 7,
                "accepted_draft_tokens": 4,
            },
            "timings": {"predicted_n": 7},
            "command_ms": [1, 1, 30, 32, 28, 1, 1, 2],
        }

    def test_final_row_counts_time_but_has_no_proposal(self):
        pair = [self.a, self.end]
        check(self.req, pair, 9)
        self.assertEqual(totals(pair)["decoded"], 6)
        self.assertEqual(totals(pair)["gpu_ms"], 30)
        self.assertEqual(kind(self.a), "neural_empty")
        self.assertEqual(kind(self.end), "other")
        self.assertEqual(kind(self.a._replace(lookup=5)), "neural_lookup")
        self.assertEqual(kind(self.end._replace(rows=16)), "lookup_partial")

    def test_incomplete_and_invalid_profiling(self):
        for change in [
            {"index": 0},
            {"position": 22},
            {"wall_ms": 17},
            {"draft_ms": float("nan")},
            {"retained": 2},
            {"accepted": 1},
            {"ahead": 2},
            {"rows": 2},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(self.req, [self.a, self.end._replace(**change)], 9)
        with self.assertRaises(ValueError):
            check(self.req, [self.a], 9)
        self.req["timings"]["predicted_n"] = 6
        with self.assertRaises(ValueError):
            check(self.req, [self.a, self.end], 9)
