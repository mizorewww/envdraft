import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from bench.collect_budget import cases, request
from bench.fit_budget import FEATURES, load, training


class BudgetInput(unittest.TestCase):
    def test_oracle_credits_only_positive_net_spans(self):
        from bench.budget_limit import compare

        r = {
            "rows": "8",
            "censored": "0",
            "reason": "tool_calls",
            "retained": "7",
            "lookup": "15",
            "prior": "0",
        }
        audit = {
            "mode": "toolwide",
            "status": 200,
            "tokens_sha256": "private",
            "timings": {"predicted_n": 18, "predicted_ms": 75},
            "command_ms": [0] * 7 + [3],
        }
        result = compare(
            [r, r | {"lookup": "8", "prior": "1"}, r | {"censored": "1"}],
            [audit],
            300,
            8,
        )
        self.assertEqual(result["decoded"], 17)
        self.assertEqual(result["deficit_tokens"], 5.5)
        self.assertEqual(result["oracle_net_tokens"], 5.6)
        self.assertEqual(result["prior_net_tokens"], -1.4)
        self.assertEqual(result["oracle_minus_prior"], 7)
        self.assertNotIn("private", json.dumps(result))
        with self.assertRaises(ValueError):
            compare([r] * 4, [audit], 300, 8)

    def test_fit_uses_narrow_complete_decisions_only(self):
        row = dict.fromkeys(FEATURES, "0")
        row.update(
            split="train",
            rows="8",
            censored="0",
            reason="tool_calls",
            lookup="16",
            retained="7",
        )
        x, gains = training(
            [
                row,
                row | {"split": "dev"},
                row | {"rows": "16"},
                row | {"reason": "length"},
                row | {"censored": "1"},
            ],
            "train",
        )
        self.assertEqual(x.shape, (1, len(FEATURES)))
        self.assertEqual(gains.tolist(), [9])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.csv"
            path.write_text("split,project\ntest,no\n")
            with self.assertRaises(ValueError):
                load(path)

    def test_project_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input"
            index = path.with_suffix(".jsonl")
            train = {"task": "a", "split": "train", "serial": 39, "turn": 2}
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
            timing = {"predicted_n": 31}
            client.post.return_value.json.return_value = {
                "choices": [{"finish_reason": "stop"}],
                "timings": timing,
            }
            old = {"id": 30, "tag": "same", "tokens_sha256": "x", "timings": timing}
            log = state / "requests.jsonl"
            log.write_text(json.dumps(old) + "\n")

            def publish(_):
                with log.open("a") as stream:
                    stream.write(json.dumps(dict(old, id=31)) + "\n")

            with patch("bench.collect_budget.time.sleep", side_effect=publish):
                self.assertEqual(request(state, client, path, "same"), (31, "stop"))
