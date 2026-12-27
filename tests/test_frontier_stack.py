import unittest
from pathlib import Path
from unittest.mock import patch

from tuning.frontier_stack import prepare


class FrontierTests(unittest.TestCase):
    def test_only_new_prompts_and_public_tools(self):
        template = {
            "messages": [
                {"role": "system", "content": "pi"},
                {"role": "user", "content": "private example"},
            ],
            "tools": [{"function": {"name": "write"}}],
        }
        tasks = {
            f"of{i}-plain-{i:012d}": {"messages": [{"role": "user", "content": s}]}
            for i, s in enumerate(
                [
                    "a python example in repository",
                    "write python tests",
                    "Python list",
                    "another Python dict",
                    "Python merge",
                ]
            )
        }
        with (
            patch("tuning.frontier_stack.cases", return_value=tasks),
            patch("tuning.frontier_stack.prompt", return_value=template),
        ):
            out = prepare(Path("not-used"), "example", 3, 1)
            self.assertEqual([len(x["messages"]) for x in out.values()], [2, 1, 2])
            self.assertNotIn("private example", str(out))
            self.assertNotIn("repository", str(out))
            self.assertNotIn("write python tests", str(out))
            self.assertIn("Python list", str(out))
            with self.assertRaises(ValueError):
                prepare(Path("not-used"), "example", 5, 0)
