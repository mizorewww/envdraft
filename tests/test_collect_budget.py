import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from bench.collect_budget import cases, request


class BudgetInput(unittest.TestCase):
    def test_project_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input"
            index = path.with_suffix(".jsonl")
            train = dict(task="a", split="train", serial=39, turn=2)
            index.write_text(
                json.dumps(train)
                + "\n"
                + json.dumps(dict(train, task="b", split="test"))
            )
            self.assertEqual(len(cases([path])), 1)
            with index.open("a") as f:
                f.write("\n" + json.dumps(dict(train, split="dev")))
            with self.assertRaises(ValueError):
                cases([path])

    def test_audit_after_http_body(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            path = state / "body"
            path.write_text("{}")
            client = Mock()
            timing = dict(predicted_n=31)
            client.post.return_value.json.return_value = dict(
                choices=[dict(finish_reason="stop")], timings=timing
            )
            old = dict(id=30, tag="same", tokens_sha256="x", timings=timing)
            log = state / "requests.jsonl"
            log.write_text(json.dumps(old) + "\n")

            def publish(_):
                with log.open("a") as stream:
                    stream.write(json.dumps(dict(old, id=31)) + "\n")

            with patch("bench.collect_budget.time.sleep", side_effect=publish):
                self.assertEqual(request(state, client, path, "same"), (31, "stop"))
