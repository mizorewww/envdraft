import json
import tempfile
import unittest
from pathlib import Path

from bench.speed import edit_case
from bench.speed_report import collect, speed, summary, unique_outputs


class SpeedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "run.jsonl"

    def read(self, rows):
        default = dict(
            case="one",
            rep=0,
            mode="stock",
            n=7,
            count=7,
            digest="a",
            prompt=101,
            cached=0,
            ms=20,
            cycles=2,
            elapsed=40,
        )
        self.path.write_text("".join(json.dumps({**default, **r}) + "\n" for r in rows))
        return collect([self.path])

    def test_only_identical_token_sequences_pair(self):
        groups, modes = self.read(
            [
                {},
                dict(mode="hybrid", ms=10),
                dict(case="two"),
                dict(case="two", mode="hybrid", digest="b", ms=1),
            ]
        )
        self.assertEqual(modes, ["stock", "hybrid"])
        stats = summary(groups, "hybrid")
        self.assertEqual(stats["same"], 1)
        self.assertEqual(stats["same_decode"], 2)
        self.assertEqual(stats["same_request"], 1)
        self.assertEqual(stats["same_tps"], 600)
        self.assertEqual(summary(groups, "stock", "hybrid")["same_decode"], 0.5)
        self.assertEqual(stats["same_base_tps"], 300)
        self.assertAlmostEqual(stats["tps"], 1090.91)

    def test_filter_uses_complete_baseline_and_keeps_both_arms(self):
        groups, _ = self.read(
            [
                {},
                dict(mode="heavy", digest="b"),
                dict(case="two"),
                dict(case="two", mode="heavy"),
                dict(case="three", digest="c"),
                dict(case="three", mode="heavy"),
            ]
        )
        self.assertEqual(
            list(unique_outputs(groups, "stock")), [("one", 0), ("three", 0)]
        )
        history = self.path.with_suffix(".csv")
        history.write_text(
            "case,rep,mode,n,count,digest,prompt,cached,ms,elapsed,cycles\n"
            "other,0,stock,7,7,a,8,0,25,26,4\n"
        )
        kept = unique_outputs(groups, "stock", [history])
        self.assertEqual(list(kept), [("three", 0)])
        self.assertEqual(set(kept["three", 0]), {"stock", "heavy"})

    def test_auto_modes_are_distinct(self):
        _, modes = self.read(
            [{}, dict(profile="auto"), dict(profile="auto", mode="heavy")]
        )
        self.assertEqual(modes, ["stock", "auto", "auto-heavy"])

    def test_auto_only_comparison(self):
        groups, modes = self.read(
            [dict(profile="auto"), dict(profile="auto", mode="heavy", ms=10)]
        )
        self.assertEqual(modes, ["auto", "auto-heavy"])
        self.assertEqual(summary(groups, "auto-heavy", "auto")["same_decode"], 2)

    def test_auto_and_incomplete_records(self):
        groups, modes = self.read([{}, dict(profile="auto", digest="b")])
        self.assertIn("auto", modes)
        self.assertIsNone(summary(groups, "auto")["same_decode"])
        for bad in [
            {},
            dict(mode="fast", cached=2),
            dict(mode="fast", count=6),
            dict(mode="fast", prompt=103),
            dict(mode="fast", case="other"),
        ]:
            with self.assertRaises(ValueError):
                self.read([{}, bad])

    def test_first_token_and_weighting(self):
        self.assertEqual(speed([dict(n=11, ms=10), dict(n=6, ms=20)]), 500)

    def test_one_line_edit(self):
        prompt, expected = edit_case()
        self.assertEqual(expected.count("budget = 49500"), 1)
        self.assertTrue(
            prompt.endswith(expected.replace("budget = 49500", "budget = 55000"))
        )
