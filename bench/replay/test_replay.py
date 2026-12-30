"""Run with python -m unittest discover -s bench/replay."""

import json
import unittest

from bench.commit_jobs import jobs
from bench.replay import compare, read_stream, request


async def stream(*, cache=0, done=True):
    def event(**data):
        return b"data: " + json.dumps(data).encode() + b"\n"

    yield b": keepalive\n"
    for piece in ({"name": "edit", "arguments": '{"edits":'}, {"arguments": "[{}]}"}):
        delta = {"tool_calls": [{"index": 0, "function": piece}]}
        yield event(choices=[{"delta": delta}])
    yield event(
        choices=[{"finish_reason": "tool_calls", "delta": {}}],
        timings={
            "cache_n": cache,
            "prompt_n": 3827,
            "predicted_n": 9,
            "predicted_ms": 40,
            "predicted_per_second": 200,
        },
    )
    yield event(
        usage={"prompt_tokens": 3827, "completion_tokens": 9},
        metrics={"decode": {"tokens": 8}},
    )
    if done:
        yield b"data: [DONE]\n"


class ReplayTest(unittest.IsolatedAsyncioTestCase):
    def test_public_request(self):
        body = request()
        files, task, _ = dict(jobs())["extract"]
        _, user, agent, tool = body["messages"]
        self.assertEqual(user["content"][0]["text"], task)
        self.assertEqual(tool["content"], files["rollout.py"])
        self.assertEqual(tool["tool_call_id"], agent["tool_calls"][0]["id"])
        self.assertNotIn("cache_salt", body)

    async def test_stream(self):
        _, output = await read_stream(stream())
        self.assertEqual(output, ("", "", '{"edits":[{}]}'))
        for options in ({"done": False}, {"cache": 1}):
            with self.assertRaises(ValueError):
                await read_stream(stream(**options))

    def test_pooled_rates_and_output_gate(self):
        raw = ("", "", '{"edits":[{}]}')
        rows = [
            (arm, 8, ms, raw)
            for arm, ms in [("stock", 60), ("v131", 20), ("v131", 30), ("stock", 100)]
        ]
        self.assertEqual(compare(rows), [100, 320])
        for count, args in ((9, raw), (8, ("", "", raw[2] + " "))):
            with self.assertRaises(ValueError):
                compare([*rows[:-1], ("stock", count, 100, args)])
