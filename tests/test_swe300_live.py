import unittest
from unittest.mock import patch

from bench import commit_jobs
from bench.swe300 import PROJECTS
from bench.swe300_live import TASKS, maintenance, report, schedule, summarize


class LiveSweepTests(unittest.TestCase):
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
