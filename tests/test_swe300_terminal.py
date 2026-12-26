import json
import unittest
from pathlib import Path
from unittest.mock import patch

from bench import fusion_terminal


def trial(mode):
    return json.dumps(
        {
            "mode": mode,
            "timing": {"predicted_n": 34, "predicted_ms": 100},
            "requests": 4,
            "tools": 3,
            "tests": {"passed": 1, "tests": 2},
            "stop": "stop",
            "reward": 0,
            "agent_seconds": 4,
            "native": {"cycles": 7, "switched": 1},
            "output_hashes": ["answer"],
            "tokens_sha256": [mode],
        }
    )


class TerminalChecks(unittest.TestCase):
    def measure(self, modes):
        with (
            patch.object(fusion_terminal, "command"),
            patch.object(Path, "read_text", side_effect=[trial(m) for m in modes]),
        ):
            return list(fusion_terminal.run("example", modes, "check"))

    def test_single_mode_has_no_reference(self):
        (row,) = self.measure(["toolwide"])
        self.assertEqual(row["decoded"], 30)
        self.assertEqual(row["decode_tps"], 300)
        self.assertIsNone(row["tokens_match"])
        self.assertIsNone(row["responses_match"])
        self.assertEqual(row["passed"], 1)

    def test_paired_order_does_not_change_reference(self):
        first, stock = self.measure(["toolwide", "stock"])
        self.assertEqual(first["tokens_match"], 0)
        self.assertEqual(first["responses_match"], 1)
        self.assertEqual(stock["tokens_match"], 1)
