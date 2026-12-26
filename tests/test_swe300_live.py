import unittest

from bench.swe300 import PROJECTS
from bench.swe300_live import schedule, summarize
from tuning.rollout import fixture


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
        rounds = list(schedule())
        self.assertEqual(len(rounds), 3)
        for position in zip(*rounds, strict=True):
            self.assertCountEqual([p.key for p in position], list(PROJECTS))
        for project in rounds[0]:
            files, prompt, grade = fixture(project)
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

    def test_fail_closed_on_missing_telemetry_or_projects(self):
        with self.assertRaises(ValueError):
            summarize(self.rows[:-1])
        self.rows[-1]["requests"] = 0
        with self.assertRaises(ValueError):
            summarize(self.rows)
