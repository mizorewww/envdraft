import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench import commit_jobs
from bench.swe300 import PROJECTS
from bench.swe300_live import TASKS, maintenance, report, schedule, summarize


class LiveSweepTests(unittest.TestCase):
    def test_graft_is_disabled_without_a_valid_explicit_model(self):
        from bench.swe300_live import experiment_options

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forest"
            for size in (0, 30416):
                path.write_bytes(bytes(size))
                if size:
                    self.assertEqual(
                        experiment_options("toolwide", [], graft=path),
                        {"ENVDRAFT_GRAFT": str(path.resolve())},
                    )
                else:
                    with self.assertRaises(ValueError):
                        experiment_options("toolwide", [], graft=path)
            for flag in ("long", "pointer", "align"):
                with self.assertRaises(ValueError):
                    experiment_options("toolwide", [flag], graft=path)
            with self.assertRaises(ValueError):
                experiment_options("toolwide", [], reach=120, graft=path)

    def test_repetition_counts_preserve_failures_and_turn_boundaries(self):
        from bench.swe300_live import repetition_totals

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.assertTrue(
                all(x is None for x in repetition_totals(path, True).values())
            )
            with (path / "pi.jsonl").open("w") as fp:
                for i, obs in enumerate(["bad", "bad", "new"]):
                    for e in [
                        {
                            "type": "message_end",
                            "message": {"role": "assistant", "usage": {"output": 8}},
                        },
                        {
                            "type": "tool_execution_start",
                            "toolCallId": i,
                            "toolName": "edit",
                            "args": {"a": "x"},
                        },
                        {
                            "type": "tool_execution_end",
                            "toolCallId": i,
                            "isError": True,
                            "result": obs,
                        },
                    ]:
                        print(json.dumps(e), file=fp)
            stats = repetition_totals(path, False)
            self.assertEqual(stats["complete_calls"], 3)
            self.assertEqual(stats["longest_run"], 2)
            self.assertEqual(stats["block_turn_tokens"], 16)
            self.assertNotIn("bad", json.dumps(stats))

    def test_live_experiments_are_explicit_and_nonconflicting(self):
        from bench.swe300_live import experiment_options

        self.assertEqual(experiment_options("toolwide", []), {})
        self.assertEqual(
            experiment_options("toolwide", ["register-input", "low"]),
            {"ENVDRAFT_REGISTER_INPUT": "1", "ENVDRAFT_LOW": "1"},
        )
        with self.assertRaises(ValueError):
            experiment_options("toolwide", ["stage-input", "low"])
        with self.assertRaises(ValueError):
            experiment_options("toolwide", ["stage-input", "mix"])
        self.assertEqual(
            experiment_options("toolwide", ["register-input", "mix"]),
            {"ENVDRAFT_REGISTER_INPUT": "1", "ENVDRAFT_MIX": "1"},
        )
        for count in (1, 383, 503):
            flags = experiment_options("toolwide", ["history"], history_blocks=count)
            self.assertEqual(flags["ENVDRAFT_HISTORY_BLOCKS"], str(count))
        for names, count in (([], 383), (["history"], 0), (["history"], 504)):
            with self.assertRaises(ValueError):
                experiment_options("toolwide", names, history_blocks=count)
        self.assertEqual(
            experiment_options("toolwide", ["gdn-pair"]), {"ENVDRAFT_GDN_PAIR": "1"}
        )
        self.assertEqual(
            experiment_options("toolwide", ["gdn16"]), {"ENVDRAFT_GDN16": "1"}
        )
        with self.assertRaises(ValueError):
            experiment_options("toolwide", ["gdn16", "gdn-pair"])
        self.assertEqual(
            experiment_options("toolwide", ["local-sum"]), {"ENVDRAFT_LOCAL_SUM": "1"}
        )
        self.assertEqual(
            experiment_options("toolwide", ["local-sum", "local-eight"]),
            {"ENVDRAFT_LOCAL_SUM": "1", "ENVDRAFT_LOCAL_EIGHT": "1"},
        )
        for options in ({"grow": True}, {"reach": 125}, {}):
            with self.assertRaises(ValueError):
                experiment_options("toolwide", [], ancestors=Path("missing"), **options)
        with self.assertRaises(ValueError):
            experiment_options("toolwide", ["pointer"], ancestors=Path("missing"))
        self.assertEqual(
            experiment_options("toolwide", ["stream"]), {"ENVDRAFT_STREAM": "1"}
        )
        self.assertEqual(
            experiment_options("toolwide", ["long", "long-route"]),
            {"ENVDRAFT_LONG": "1", "ENVDRAFT_LONG_ROUTE": "1"},
        )
        self.assertEqual(
            experiment_options("toolwide", ["direct16", "fixed-splits"], reach=60),
            {
                "ENVDRAFT_DIRECT16": "1",
                "ENVDRAFT_FIXED_SPLITS": "1",
                "ENVDRAFT_REACH": "60",
            },
        )
        self.assertEqual(
            experiment_options("toolwide", [], grow=True), {"ENVDRAFT_GROW": "1"}
        )
        for args in (
            ("toolwide", ["long-route"]),
            ("toolwide", ["wait-only"]),
            ("toolwide", ["live-width"]),
            ("toolwide", ["span", "shuffle"]),
            ("toolwide", ["local-sum", "grid16"]),
            ("toolwide", ["local-eight", "pack"]),
            ("toolwide", ["narrow-sum", "grid16"]),
            ("toolwide", ["stage-input", "hyper"]),
            ("toolwide", ["stage-input", "narrow-sum"]),
            ("toolwide", ["stage-input", "register-input"]),
            ("toolwide", ["register-input", "pack"]),
            ("toolwide", ["ready-mask", "stream"]),
            ("toolwide", ["ready-mask", "separate"]),
            ("toolwide", ["register16"]),
            ("toolwide", ["stage16", "register16", "direct16"]),
            ("toolwide", ["register16", "pair16", "direct16"]),
            ("turbo", ["feedback"]),
            ("toolwide", ["grid16", "grid32"]),
            ("toolwide", ["grid16", "pack"]),
            ("toolwide", ["direct16", "team16", "pack"]),
            ("toolwide", ["pointer", "long"]),
            ("budget", ["pointer"]),
            ("toolwide", ["long", "live-width", "long-route"]),
            ("toolwide", ["tile16", "reuse16"]),
            ("toolwide", ["pair16"]),
            ("toolwide", ["team16"]),
            ("toolwide", ["direct16", "team16", "pair16"]),
            ("budget", ["long", "long-route"]),
            ("toolwide", ["gate", "separate"]),
            ("toolwide", ["compact", "separate"]),
            ("toolwide", ["long", "align"]),
            ("budget", ["align"]),
            ("toolwide", ["compact", "reuse16"]),
            ("toolwide", ["column", "separate"]),
            ("toolwide", ["column", "stream"]),
            ("toolwide", ["separate", "stream"]),
            ("toolwide", ["reuse16", "stream"]),
            ("toolwide", ["tile16", "stream"]),
            ("stock", ["low"]),
            ("toolwide", ["unknown"]),
            ("toolwide", [], -1),
            ("toolwide", [], 1001),
            ("toolwide", [], 125, True),
            ("budget", [], 125),
        ):
            with self.assertRaises(ValueError):
                experiment_options(*args)

    def test_wide_schedules_need_eight_row_chained_tiles(self):
        from bench.swe300_live import experiment_options

        for mode in ("heavy16", "tiers16"):
            flags = ["direct16", mode]
            self.assertEqual(
                experiment_options("toolwide", flags)["ENVDRAFT_" + mode.upper()], "1"
            )
            for flag in ("reuse16", "tile16", "separate"):
                with self.assertRaises(ValueError):
                    experiment_options("toolwide", flags + [flag])
            with self.assertRaises(ValueError):
                experiment_options("toolwide", [mode])
        with self.assertRaises(ValueError):
            experiment_options("toolwide", ["heavy16", "tiers16", "direct16"])

    def test_indexed_gate_requires_sixteen_input_rows_in_eight_row_tiles(self):
        from bench.swe300_live import experiment_options

        self.assertEqual(
            experiment_options("toolwide", ["direct16", "indexed"]),
            {"ENVDRAFT_DIRECT16": "1", "ENVDRAFT_INDEXED": "1"},
        )
        with self.assertRaises(ValueError):
            experiment_options("toolwide", ["indexed"])
        for flag in ("reuse16", "tile16", "compact", "separate"):
            with self.assertRaises(ValueError):
                experiment_options("toolwide", ["direct16", "indexed", flag])

    def test_long_host_chain(self):
        from bench.swe300_live import experiment_options

        self.assertEqual(
            experiment_options("toolwide", [], chain32=24), {"ENVDRAFT_CHAIN32": "24"}
        )
        self.assertEqual(
            experiment_options("toolwide", ["bridge32", "confirmed"], chain32=64),
            {
                "ENVDRAFT_CHAIN32": "64",
                "ENVDRAFT_BRIDGE32": "1",
                "ENVDRAFT_CONFIRMED": "1",
            },
        )
        self.assertEqual(
            experiment_options("toolwide", ["fixed-columns"], chain32=64),
            {"ENVDRAFT_CHAIN32": "64", "ENVDRAFT_FIXED_COLUMNS": "1"},
        )
        self.assertEqual(
            experiment_options("toolwide", ["gate", "lean-stage"], chain32=64),
            {
                "ENVDRAFT_CHAIN32": "64",
                "ENVDRAFT_GATE": "1",
                "ENVDRAFT_LEAN_STAGE": "1",
            },
        )
        for mode, kernels, threshold in (
            ("toolwide", ["fixed-columns"], None),
            ("toolwide", ["fixed-columns", "column"], 64),
            ("toolwide", ["fixed-columns", "stream"], 64),
            ("toolwide", ["lean-stage"], 64),
            ("toolwide", ["lean-stage", "gate", "compact"], 64),
            ("toolwide", ["lean-stage", "gate"], None),
            ("toolwide", ["confirmed"], None),
            ("toolwide", ["direct32"], None),
            ("toolwide", ["wide-gate"], None),
            ("toolwide", ["pair32"], 64),
            ("toolwide", ["fork-width"], None),
            ("toolwide", ["fork-promote"], None),
            ("toolwide", ["fork-width", "feedback"], 64),
            ("toolwide", ["mix16"], 64),
            ("toolwide", ["split-burst"], 64),
            ("toolwide", ["split-burst", "register-input", "low"], 64),
            ("toolwide", ["mix16", "mix"], None),
            ("toolwide", ["prefetch-meta"], None),
            ("toolwide", ["prefetch-meta16"], 64),
            ("toolwide", ["prefetch-meta16", "direct16", "pair16"], 64),
            ("toolwide", ["prefetch-meta", "shuffle"], 64),
            ("toolwide", ["bridge32"], None),
            ("toolwide", ["archive32"], 24),
            ("toolwide", ["ahead32", "history"], 24),
            ("neural", [], 24),
            ("toolwide", ["long"], 24),
            ("toolwide", [], 0),
            ("toolwide", [], 32769),
        ):
            with self.assertRaises(ValueError):
                experiment_options(mode, kernels, chain32=threshold)

    def test_history_settings(self):
        from bench.swe300_live import experiment_options

        for count in (0, 64, 512):
            self.assertEqual(
                experiment_options("toolwide", ["history"], refresh=count),
                {"ENVDRAFT_HISTORY": "1", "ENVDRAFT_REFRESH": str(count)},
            )
        for count in (-1, 513):
            with self.assertRaises(ValueError):
                experiment_options("toolwide", ["history"], refresh=count)
        early = ["history", "history-drop"]
        self.assertEqual(
            experiment_options("toolwide", early, refresh=256),
            {
                "ENVDRAFT_HISTORY": "1",
                "ENVDRAFT_HISTORY_DROP": "1",
                "ENVDRAFT_REFRESH": "256",
            },
        )
        for count in (None, 0, 32):
            with self.assertRaises(ValueError):
                experiment_options("toolwide", early, refresh=count)
        with self.assertRaises(ValueError):
            experiment_options("toolwide", ["history-drop"], refresh=128)
        deficit = ["history", "history-deficit"]
        flags = experiment_options("toolwide", deficit, refresh=128, chain32=64)
        self.assertEqual(flags["ENVDRAFT_HISTORY_DEFICIT"], "1")
        for steps, chain in ((48, 64), (None, 64), (128, None)):
            with self.assertRaises(ValueError):
                experiment_options("toolwide", deficit, refresh=steps, chain32=chain)
        with self.assertRaises(ValueError):
            experiment_options(
                "toolwide", [*deficit, "history-drop"], refresh=128, chain32=64
            )
        for flags in ([], ["history", "long"], ["history", "pointer"]):
            with self.assertRaises(ValueError):
                experiment_options("toolwide", flags, refresh=32)
        with self.assertRaises(ValueError):
            experiment_options("budget", ["history"])

    def test_kernel_override_stays_in_the_run(self):
        import os

        from bench.fusion_live import isolated

        with patch.dict(os.environ, {"ENVDRAFT_DRAFT": "base"}):
            os.environ.pop("ENVDRAFT_DIRECT16", None)
            with isolated(Path("probe")):
                self.assertNotIn("ENVDRAFT_DRAFT", os.environ)
                os.environ.update(ENVDRAFT_DRAFT="trial", ENVDRAFT_DIRECT16="1")
            self.assertEqual(os.environ["ENVDRAFT_DRAFT"], "base")
            self.assertNotIn("ENVDRAFT_DIRECT16", os.environ)

    def test_checked_command_totals(self):
        from bench.swe300_live import command_totals

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            row = {
                "timeout": False,
                "mode": "toolwide",
                "requests": 1,
                "cycles": 3,
                "verify_rows": 32,
                "tokens": 16,
                "decode_ms": 73.5,
            }
            req = {
                "tag": "ok",
                "id": 46,
                "status": 200,
                "mode": "toolwide",
                "timings": {"predicted_n": 16, "predicted_ms": 73.5},
                "command_ms": [2, 3, 71.5, 72.8, 64.5, 4.0, 3.0, 3],
            }
            (root / "native.tsv").write_text("46 29 3 32\n")
            path = root / "requests.jsonl"
            path.write_text(json.dumps(req))
            result = command_totals(root, "ok", row)
            self.assertEqual(result["target_ms"], 64.5)
            self.assertEqual(result["ahead_steps"], 3)
            self.assertNotIn("id", result)
            with self.assertRaises(ValueError):
                command_totals(root, "bad-tag", row)
            req["command_ms"][-1] = 2
            path.write_text(json.dumps(req))
            with self.assertRaises(ValueError):
                command_totals(root, "ok", row)
            self.assertTrue(
                all(
                    x is None
                    for x in command_totals(root, "ok", {"timeout": True}).values()
                )
            )

    def setUp(self):
        self.rows = [
            {
                "task": name,
                "requests": 4,
                "tokens": 34,
                "decode_ms": 100,
                "passed": False,
                "timeout": False,
            }
            for name in PROJECTS
        ]

    def test_rotate_and_keep_grader_private(self):
        tasks = maintenance()
        rounds = list(schedule(tasks))
        self.assertEqual(len(rounds), 3)
        for position in zip(*rounds, strict=True):
            self.assertCountEqual(position, list(PROJECTS))
        for project in (p for p in TASKS if p.split == "test"):
            files, prompt, grade = tasks[project.key]
            self.assertEqual(files["core.py"], project.code)
            self.assertIn(project.visible, files["check.py"])
            self.assertIn(project.issue, prompt)
            self.assertIn(project.hidden, grade)
            self.assertNotIn(project.hidden, prompt + "".join(files.values()))

    def test_count_failures_and_subtract_every_prefill(self):
        self.assertEqual(summarize(self.rows), 300)
        self.rows[-1]["decode_ms"] = 400
        self.assertEqual(summarize(self.rows), 150)
        self.rows[-1]["timeout"] = True
        self.assertIsNone(summarize(self.rows))

    def test_commit_jobs_only_expose_one_original_file(self):
        with patch.object(
            commit_jobs.subprocess, "check_output", return_value=b"original"
        ) as git:
            tasks = dict(commit_jobs.jobs())
        self.assertEqual(len(tasks), 3)
        self.assertEqual(git.call_count, 3)
        for name, (files, prompt, check) in tasks.items():
            self.assertEqual(list(files.values()), ["original"])
            self.assertIn(next(iter(files)), prompt)
            self.assertNotIn("runpy.run_path", prompt)
            compile(check, name, "exec")
        for call in git.call_args_list:
            self.assertTrue(call.args[0][2].startswith(commit_jobs.START + ":"))
        self.assertEqual(len(list(schedule(tasks))), 3)

    def test_minimum_requires_three_full_precision_live_scores(self):
        from bench.swe300_live import reaches_floor

        self.assertTrue(reaches_floor([340, 360, 400], 340))
        for scores in (
            [500, 339.999, 500],
            [500, 400],
            [500, None, 400],
            [500, float("inf"), 400],
            [500, float("nan"), 400],
        ):
            self.assertFalse(reaches_floor(scores, 340))
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                reaches_floor([340] * 3, invalid)
        self.rows[0]["decode_ms"] = float("nan")
        with self.assertRaises(ValueError):
            summarize(self.rows)

    def test_fail_closed_on_missing_telemetry_or_projects(self):
        with self.assertRaises(ValueError):
            summarize(self.rows[:-1])
        self.rows[-1]["requests"] = 0
        with self.assertRaises(ValueError):
            summarize(self.rows)

    def test_timeout_counters_are_unknown(self):
        row = self.rows[0] | {"rep": 1, "order": 0, "mode": "toolwide", "timeout": True}
        public = report(row)
        self.assertEqual(public["task"], row["task"])
        self.assertTrue(public["timeout"])
        for field in ("requests", "tools", "tokens", "decode_ms", "decode_tps"):
            self.assertIsNone(public[field])
