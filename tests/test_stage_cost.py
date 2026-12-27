import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

from bench.stage_cost import collect, inspect


class StageCostTest(unittest.TestCase):
    summary: ClassVar[list[str]] = [
        "B1 decode cycle output digest cafe",
        "B1 decode cycle: median fused gpu 20.25 ms, wall 20.42 ms",
    ]

    def test_resolved_ns_not_raw_gpu_ticks(self):
        stats = inspect(
            self.summary
            + [
                "stage-ns 3000000 41.666667 40,0,1000000 105,100,1999900",
                "stage-ns 3000000 41.666667 40,0,1100000 105,100,1899900",
                "stage-ns 2000000 41.666667 103,0,2000000",
            ]
        )
        self.assertEqual(stats["median_ms"], 20.25)
        a, b = stats["groups"]
        self.assertEqual(a["n"], 2)
        self.assertEqual(a["pass_ms"], [1.05, 1.9499])
        self.assertEqual(a["gaps_ms"], 0.0001)
        self.assertEqual(b["n"], 1)
        self.assertEqual(b["duration_ms"], 2)

    def test_missing_bad_clock_or_non_increasing(self):
        for bad in [
            "stage-invalid order 2",
            "stage-ns 41000 41 4,0,1000",
            "stage-ns 300 41 4,0,100 4,0,200",
        ]:
            with self.assertRaises(ValueError):
                inspect(self.summary + [bad])
        with self.assertRaises(ValueError):
            inspect(self.summary[:1])

    def test_control_kept_but_output_change_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            files = [Path(folder, name) for name in ["a", "b"]]
            for i, file in enumerate(files):
                file.write_text("\n".join(self.summary).replace("cafe", str(i)))
            self.assertEqual(collect(files[:1])[0]["groups"], [])
            with self.assertRaises(ValueError):
                collect(files)
