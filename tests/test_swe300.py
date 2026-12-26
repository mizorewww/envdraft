import csv
import io
import unittest
from contextlib import redirect_stdout

from bench.swe300 import CASES, SEEDS, summarize, totals


class FullTurnTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "case": k,
                "digest": k,
                "route": "fusionfast",
                "rep": rep,
                "n": 32,
                "decode": 100,
                "cycles": 5,
                "rows": 40,
                "switched": 0,
                "audit": {"prompt": 100, "count": 32, "cached": 0, "finish": "stop"},
            }
            for rep in range(len(SEEDS))
            for k in sorted(CASES)
        ]

    def run_report(self):
        out = io.StringIO()
        with redirect_stdout(io.StringIO()):
            passed = summarize(self.rows, "fusionfast", csv.writer(out))
        return passed, list(csv.reader(io.StringIO(out.getvalue())))

    def test_all_requests_including_divergent(self):
        self.rows[-1].update(digest="variant", decode=110)
        passed, rows = self.run_report()
        self.assertTrue(passed)
        self.assertEqual(len(rows), len(self.rows))
        self.assertEqual(rows[-1][-1], "1")
        self.assertNotIn("variant", rows[-1])
        self.rows[-1]["decode"] = 220
        self.assertFalse(self.run_report()[0])

    def test_exact_threshold_and_prefill(self):
        for r in self.rows:
            r["n"] = r["audit"]["count"] = 31
        self.assertEqual(totals(self.rows)[3], 300)
        self.assertFalse(self.run_report()[0])

    def test_missing_round_or_duplicate(self):
        self.rows[-1]["case"] = self.rows[-2]["case"]
        with self.assertRaises(ValueError):
            self.run_report()
        self.rows = self.rows[: len(CASES)]
        with self.assertRaises(ValueError):
            self.run_report()

    def test_truncated_turn_is_reported_and_fails_the_gate(self):
        self.rows[-1]["audit"]["finish"] = "length"
        passed, rows = self.run_report()
        self.assertFalse(passed)
        self.assertEqual(len(rows), len(self.rows))
        self.assertEqual(rows[-1][-2], "length")

    def test_cache_or_audit_mismatch(self):
        for attr, value in (("cached", 64), ("count", 1)):
            with self.subTest(attr=attr):
                self.rows[0]["audit"] = dict(self.rows[1]["audit"], **{attr: value})
                with self.assertRaises(ValueError):
                    self.run_report()
