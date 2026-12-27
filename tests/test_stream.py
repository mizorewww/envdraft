import hashlib
import json
import unittest
from unittest.mock import AsyncMock

from router.stream import forward


async def stream(done=True, finished=True, failed=False, count=6):
    delta = {"content": "test", "tool_calls": [{"function": {"arguments": "ok"}}]}
    result = {
        "choices": [
            {"delta": delta, "finish_reason": "tool_calls" if finished else None}
        ],
        "usage": {"completion_tokens": count},
        "timings": {"predicted_n": 6},
        "metrics": {"speculation": {"cycles": 4}},
    }
    yield b"data: " + json.dumps(result).encode() + b"\n"
    if failed:
        yield b'data: {"error":{"message":"failed"}}\n'
    if done:
        yield b"data: [DONE]\n"
        yield b"\n"


class EndTest(unittest.IsolatedAsyncioTestCase):
    async def test_http_terminator_failure_after_successful_done(self):
        for reset in (False, True):
            output = AsyncMock()
            if reset:
                output.write_eof.side_effect = ConnectionResetError
            data = {"status": 200}
            await forward(stream(), output, data)
            self.assertEqual(
                [c.args[0] for c in output.write.await_args_list],
                [s async for s in stream()],
            )
            self.assertEqual(
                data["text_args_sha256"], hashlib.sha256(b"testok").hexdigest()
            )
            self.assertEqual(data["speculation"], {"cycles": 4})
            self.assertEqual("closed_after_done" in data, reset)

    async def test_incomplete_and_mismatched_requests_still_fail(self):
        for status, kwargs in [
            (200, {"done": False}),
            (200, {"failed": True}),
            (200, {"finished": False}),
            (200, {"count": 5}),
            (500, {}),
        ]:
            output = AsyncMock()
            output.write_eof.side_effect = ConnectionResetError
            with self.assertRaises(ConnectionResetError):
                await forward(stream(**kwargs), output, {"status": status})

    async def test_cannot_lose_a_body_write(self):
        output = AsyncMock()
        output.write.side_effect = [None, ConnectionResetError()]
        with self.assertRaises(ConnectionResetError):
            await forward(stream(), output, {"status": 200})
        output.write_eof.assert_not_awaited()
