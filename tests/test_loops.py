import unittest

from bench.loops import block, runs


class LoopTests(unittest.TestCase):
    def test_outcome_breaks_a_repeat(self):
        events = []
        for i, s in enumerate(["a", "a", "b", "a", "a", "a"]):
            events.append(
                dict(
                    type="tool_execution_start",
                    toolCallId=i,
                    toolName="read",
                    args={"path": "x"},
                )
            )
            events.append(
                dict(type="tool_execution_end", toolCallId=i, result=s, isError=False)
            )
        self.assertEqual(runs(events), [6, 2, 2, 3, "read", 3])

    def test_incomplete(self):
        self.assertEqual(
            runs(
                [
                    dict(
                        type="tool_execution_start",
                        toolCallId="x",
                        toolName="read",
                        args={},
                    )
                ]
            ),
            [0, 0, 0, 0, "", 0],
        )


class BlockTests(unittest.TestCase):
    def test_blocks(self):
        self.assertEqual(block("XABABABA"), (1, 2, 3, 6))
        self.assertEqual(block("AABBBBA"), (2, 1, 4, 4))
        self.assertEqual(block("ABCDE"), (0, 0, 0, 0))
        self.assertEqual(block("ABCABCABC"), (0, 3, 3, 9))
