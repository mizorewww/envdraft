import unittest

from bench.pairs import pairs
from bench.targets import cases, correct
from router.compiler import proposals


class Tests(unittest.TestCase):
    def test_rename(self):
        name, msgs, expected = next(s for s in cases(33) if s[0] == "rename_full")
        self.assertIn((3, expected), list(proposals(msgs)))
        self.assertTrue(correct(name, expected + "\n", expected))
        self.assertFalse(
            correct(name, expected.replace("log.send", "log.dispatchMessage"), expected)
        )
        self.assertFalse(correct("escape", "{}", "abc"))
        self.assertTrue(correct("escape", '{"content":"abc"}', "abc"))

    def test_paired_denominators(self):
        def record(h, n, t):
            return dict(hash=h, n=n, ms=t, elapsed=100 + t, native=[5, 40])

        inputs = {
            1: {"stock": record("a", 10, 8), "width": record("a", 10, 4)},
            2: {"stock": record("b", 10, 8), "width": record("b", 11, 12)},
        }
        a, b = pairs(inputs)
        self.assertEqual((a["requests"], a["decode_time_ratio"]), (2, 1))
        self.assertEqual((b["requests"], b["decode_time_ratio"]), (1, 2))
