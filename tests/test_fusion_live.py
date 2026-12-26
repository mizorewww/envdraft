"""Offline tests only. Never start an engine, Pi, or a container."""

import csv
import io
import json
import os
import shutil
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bench import fusion_live as live
from bench.workloads import call, tool
from router import compiler, editlab
from router.bank import MODES


def messages(files, prompt):
    m = [{"role": "user", "content": prompt}]
    for i, (name, text) in enumerate(files.items(), 1):
        m.extend([call(i, "read", path=name), tool(i, text)])
    return m


def grade(script, files):
    # Execute only the fixed grader against an in-memory filesystem.
    with (
        patch.object(Path, "is_file", lambda path: str(path) in files),
        patch.object(Path, "is_symlink", return_value=False),
        patch.object(Path, "read_bytes", lambda path: files[str(path)].encode()),
    ):
        try:
            exec(script, {})  # noqa: S102 - fixed grader, never project code
        except SystemExit as exit_:
            return exit_.code == 0
    return True


class Fixtures(unittest.TestCase):
    def test_python_shadowing(self):
        files, prompt, script = live.python_scope()
        items = editlab.proposals({"messages": messages(files, prompt)})
        name = "marquee.py"
        self.assertTrue(any(grade(script, {name: value}) for _, value in items))
        self.assertFalse(grade(script, files))
        self.assertFalse(
            grade(script, {name: files[name].replace("stamp", "minute_label")})
        )

    @unittest.skipUnless(
        shutil.which("node") and Path("node_modules/typescript").is_dir(),
        "requires TypeScript",
    )
    def test_compiler_alias(self):
        files, prompt, script = live.ts_semantics()
        change = compiler.snapshot(messages(files, prompt), intent=prompt)
        output = compiler.rename(change.payload())
        self.assertEqual(output["locations"], 8)
        actual = {path.lstrip("/"): value for path, value in output["files"].items()}
        self.assertTrue(grade(script, actual))
        for wrong in ["backup.announce", "logbook.post"]:
            wrong_files = actual.copy()
            wrong_files["timetable.ts"] = actual["timetable.ts"].replace(wrong, "x")
            self.assertFalse(grade(script, wrong_files))
        self.assertFalse(grade(script, files))


class Live(unittest.TestCase):
    def test_isolation(self):
        with patch.dict(os.environ, ENVDRAFT_STATE="before", ENVDRAFT_DRAFT="custom"):
            with live.isolated(Path("test")):
                self.assertEqual(os.environ["ENVDRAFT_STATE"], "test")
                self.assertEqual(os.environ["ENVDRAFT_AUDIT"], "test/audit")
                self.assertEqual(os.environ["ENVDRAFT_TOKEN_DIGEST"], "1")
                self.assertNotIn("ENVDRAFT_LIVE_TRAIN", os.environ)
                self.assertNotIn("ENVDRAFT_TREE_DIR", os.environ)
                self.assertNotIn("ENVDRAFT_DRAFT", os.environ)
            self.assertEqual(os.environ["ENVDRAFT_STATE"], "before")
            self.assertEqual(os.environ["ENVDRAFT_DRAFT"], "custom")

    def test_equal_totals_different_turns(self):
        stock = ((12, 13), ("x", "y"), ("a", "b"), ["write"])
        for signature, checks in [
            (((10, 15), ("x", "y"), ("a", "b"), ["write"]), (False, True, True, True)),
            (((12, 13), ("x", "z"), ("a", "b"), ["write"]), (True, False, True, True)),
            (((12, 13), ("x", "y"), ("b", "a"), ["write"]), (True, True, False, True)),
            (((12, 13), ("x", "y"), ("a", "b"), ["edit"]), (True, True, True, False)),
            (((), (), (), []), (False, False, False, False)),
        ]:
            rows = list(
                live.paired(
                    [({"mode": "fusion"}, signature), ({"mode": "stock"}, stock)]
                )
            )
            for row in rows:
                self.assertEqual(
                    (
                        row["same_lengths"],
                        row["same_tokens"],
                        row["same_hash"],
                        row["same_tools"],
                    ),
                    checks,
                )
                self.assertFalse(row["paired_match"])

    def test_timeout(self):
        with patch.object(live, "run_files", side_effect=TimeoutError):
            row, _ = live.measure(
                Path("."), "ts", "fake", "stock", 0, 0, live.ts_semantics()
            )
        self.assertTrue(row["timeout"])
        self.assertFalse(row["passed"])
        self.assertFalse(row["read_write"])
        self.assertIsNone(row["decode_tps"])

    def test_paired_runner(self):
        logs, trials = {}, []

        def simulate(trial, result, files, prompt, test, *, mode):
            trials.append((result["task"], mode, files, prompt, test))
            index = len(trials)
            req = {
                "tag": result["tag"],
                "mode": mode,
                "id": index,
                "status": 200,
                "text_args_sha256": "private_digest",
                "tokens_sha256": "private_tokens",
                "timings": {
                    "prompt_ms": 80,
                    "predicted_n": 101,
                    "predicted_ms": 500,
                    "cache_n": 5,
                },
                "elapsed_ms": 600,
                "prepare_ms": 2,
            }
            logs["requests.jsonl"] = json.dumps(req)
            logs["native.tsv"] = f"{index} {MODES[mode]} 15 20 13 6 4 3 0 0 1"
            if mode == "fusion":
                logs["native.tsv"] += " 2 0 0 3 0 0 0 0 0 0 0 7"
            logs["pi.jsonl"] = "\n".join(
                json.dumps(
                    {
                        "type": "tool_execution_start",
                        "toolName": op,
                        "args": {"path": path, "content": "private_code"},
                    }
                )
                for op in ("read", "write")
                for path in files
            )
            logs["pi.jsonl"] += (
                '\n{"type":"message_end","message":{"role":"assistant"}}'
            )
            return {**result, "passed": True, "seconds": 0.7}

        args = SimpleNamespace(repeat=1, modes=["stock", "fusion"], id="abc")
        stream = io.StringIO()
        with (
            patch.object(live, "run_files", simulate),
            patch.object(Path, "read_text", lambda path: logs[path.name]),
            patch("builtins.print"),
        ):
            live.run(args, Path("."), stream)
        self.assertEqual([x[1] for x in trials], ["stock", "fusion", "fusion", "stock"])
        self.assertEqual(trials[0][2:], trials[1][2:])
        self.assertEqual(trials[2][2:], trials[3][2:])
        self.assertNotIn("private_", stream.getvalue())
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row["read_write"], "True")
            self.assertEqual(row["paired_match"], "True")
            self.assertEqual(row["switched"], "4")
            self.assertEqual(row["decode_tps"], "200.0")
            self.assertEqual(row["use_python"], "3" if row["mode"] == "fusion" else "0")
        req = json.loads(logs["requests.jsonl"])
        del req["tokens_sha256"]
        logs["requests.jsonl"] = json.dumps(req)
        with (
            patch.object(live, "run_files", return_value={"passed": True}),
            patch.object(Path, "read_text", lambda path: logs[path.name]),
        ):
            args = Path("."), "ts", "abc-ts-0-stock", "stock", 0, 1, live.ts_semantics()
            with self.assertRaisesRegex(RuntimeError, "missing token audit"):
                live.measure(*args)
            events = logs["pi.jsonl"]
            logs["pi.jsonl"] += "\n" + events
            with self.assertRaisesRegex(RuntimeError, "mismatched request"):
                live.measure(*args)
            logs["pi.jsonl"] = events
            logs["native.tsv"] = "4 21 15 20 13 6 4 3 0 0 1"
            with self.assertRaisesRegex(RuntimeError, "mismatched request"):
                live.measure(*args)
