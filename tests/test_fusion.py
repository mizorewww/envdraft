"""Safety, determinism and isolation of the real deployment path."""

import asyncio
import json
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from router import fusion
from router.bank import MODES, publish
from router.fit_cycle import fit, report


class BankTests(unittest.IsolatedAsyncioTestCase):
    def test_packing(self):
        banks = fusion.pack(
            [0, 1, 0, 1],
            [(3, [0] * 15000), (3, [0] * 500)],
            [(k, [k] * 256) for i in range(70) for k in (2, 8)],
        )
        self.assertEqual(banks[0], (1, [0, 1, 0, 1]))
        self.assertEqual({k for k, _ in banks}, {1, 2, 3, 8})
        self.assertLessEqual(sum(len(v) for _, v in banks), fusion.LIMIT)
        self.assertEqual(fusion.pack([0] * 4, [], []), [])
        # These IDs must agree with Router::integrated() in the native adapter.
        self.assertEqual(
            {MODES[k] for k in fusion.MODES}, {*range(21, 27), 28, 29, 30, 31, 32}
        )
        self.assertNotIn("turbo", fusion.MODES)
        self.assertIn("fusionfast", fusion.MODES)

    def test_snapshot(self):
        self.assertIsNone(fusion.snapshot(None))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "repo.json"
            p.write_text('{"lib.py":"def add(): pass"}')
            self.assertEqual(fusion.snapshot(p), {"lib.py": "def add(): pass"})
            for invalid in [
                "[]",
                '{"foo":false}',
                json.dumps({"f": "x" * 16385}),
                " " * 524289,
            ]:
                p.write_text(invalid)
                with self.assertRaises(ValueError):
                    fusion.snapshot(p)

    async def test_early_end(self):
        gate = asyncio.Event()

        async def slow(*args):
            await gate.wait()
            return [(3, [10] * 8)]

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(fusion, "candidates", slow),
        ):
            path = Path(d) / "request.bin"
            async with fusion.dispatch(
                path, "fusion", 100, {}, None, None, None
            ) as info:
                await asyncio.sleep(0)
                self.assertEqual(
                    struct.unpack("<IIII", path.read_bytes())[1:], (100, 21, 0xFFFFFFFF)
                )
                self.assertEqual(info["status"], "waiting")
            publish(path, "stock", 101, [])
            gate.set()
            await asyncio.sleep(0)
            self.assertEqual(struct.unpack("<IIII", path.read_bytes())[1:], (101, 0, 0))

    async def test_bad_input_falls_back(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(fusion, "candidates", side_effect=ValueError("do not log")),
        ):
            path = Path(d) / "request.bin"
            async with fusion.dispatch(
                path, "fusion", 101, {}, None, None, None
            ) as info:
                await asyncio.sleep(0)
                self.assertEqual(info["status"], "ValueError")
                self.assertEqual(
                    struct.unpack("<IIII", path.read_bytes())[1:], (101, 21, 0)
                )


class Training(unittest.TestCase):
    def test_holdout_does_not_change_model(self):
        data = json.loads(Path("results/cycle-labels.json").read_text())
        tags = data["tags"]
        x = np.array(data["features"], dtype=float)
        policy, pred = fit(tags, x)
        self.assertEqual(policy, Path("native/Fusion.inc").read_text())
        self.assertTrue(
            all(
                r["wins"] + r["losses"] <= r["picks"] <= r["candidates"]
                for r in report(tags, x, pred)
            )
        )
        x[[tags[int(row[0])][0] != "train" for row in x], 3:] = 99
        self.assertEqual(policy, fit(tags, x)[0])

    def test_adapter_and_tournament(self):
        with tempfile.TemporaryDirectory() as d:
            exe = str(Path(d) / "router")
            subprocess.run(
                [
                    "clang++",
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "tests/adapter.cpp",
                    "-o",
                    exe,
                ],
                check=True,
            )
            subprocess.run([exe, str(Path(d) / "bank.bin")], check=True)
