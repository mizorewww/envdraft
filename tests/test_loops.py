import unittest

from bench.loops import runs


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
