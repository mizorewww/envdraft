"""Regression checks on the redacted evidence, independent of the engine and model files."""

import csv
import unittest
from pathlib import Path

from bench.fusion_summary import summarize


def rows(file):
    with (Path("results") / file).open() as f:
        return list(csv.DictReader(f))


class Results(unittest.TestCase):
    def test_paired_metrics(self):
        report = rows("fusion-summary.csv")
        self.assertTrue(report)
        files = list(dict.fromkeys(r["file"] for r in report))
        rebuilt = [
            {k: str(v) for k, v in r.items()}
            for f in files
            for r in summarize(Path("results") / (f + ".csv"))
        ]
        self.assertEqual(report, rebuilt)
        for r in report:
            self.assertLessEqual(int(r["eq_pass"]), int(r["same"]))
            self.assertLessEqual(int(r["same"]), int(r["n"]))
            self.assertLessEqual(int(r["eq_pass"]), int(r["trial_pass"]))

    def test_cross_engine_timings(self):
        for name, src, tuned in [
            ("fusion-weights.csv", "fusion-test.csv", "fusion-v5.csv"),
            ("fusion-first-weights.csv", "fusion-first.csv", "fusion-first-v5.csv"),
        ]:
            left = {(x["case"], x["rep"], x["route"]): x for x in rows(src)}
            right = {(x["case"], x["rep"], x["route"]): x for x in rows(tuned)}
            data = rows(name)
            self.assertEqual(len(data), 2 * len(right))
            for r in data:
                key = (r["case"], r["rep"], r["mode"])
                raw = (left if r["draft"] == "original" else right)[key]
                self.assertEqual(r["tokens"], raw["n"])
                self.assertEqual(r["cycles"], raw["cycles"])
                self.assertEqual(r["decode_ms"], raw["decode"])
                self.assertEqual(r["request_ms"], raw["ms"])
                for ref in ("stock", "fusion"):
                    if int(r["same_" + ref]):
                        self.assertEqual(
                            r["tokens"], left[r["case"], r["rep"], ref]["n"]
                        )

    def test_grades(self):
        for path in (
            "fusion-terminal.csv",
            "fusion-merge.csv",
            "fusion-terminal-v5.csv",
            "fusion-merge-v5.csv",
        ):
            data = rows(path)
            refs = {r["tag"]: r for r in data if r["mode"] == "stock"}
            self.assertTrue(refs)
            for r in data:
                self.assertGreater(int(r["tests"]), 0)
                self.assertEqual(bool(int(r["reward"])), r["tests"] == r["passed"])
                if int(r["tokens_match"]):
                    self.assertEqual(r["tokens"], refs[r["tag"]]["tokens"])
                self.assertGreater(int(r["requests"]), 0)
