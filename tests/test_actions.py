import unittest

from bench.actions import coverage, describe


class AnalysisTests(unittest.TestCase):
    def test_overlap(self):
        msgs = [
            {"role": "assistant", "content": "abcd"},
            {"role": "tool", "content": "bcdef"},
        ]
        self.assertEqual(coverage(["abcdef"], msgs, list, 3), [6, 4, 5, 6])
        self.assertEqual(coverage(["ef", "abc"], msgs, list, 3), [5, 3, 0, 3])
        self.assertEqual(coverage(["x"], msgs, list, 3), [1, 0, 0, 0])

    def test_no_matching_the_user_request(self):
        self.assertEqual(
            coverage(["abcd"], [{"role": "user", "content": "abcd"}], list, 3),
            [4, 0, 0, 0],
        )

    def test_wrapper(self):
        def request(cmd):
            return {
                "content": [
                    {"type": "toolCall", "name": "bash", "arguments": {"command": cmd}}
                ]
            }

        self.assertEqual(
            describe(request("cat > test <<'EOF'\nhi\nEOF"))[0], "bash_heredoc"
        )
        self.assertEqual(describe(request("cat test"))[0], "bash")
