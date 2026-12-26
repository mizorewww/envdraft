import asyncio
import csv
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from bench.swe import rename_case
from router.bank import publish
from router.compiler import Compiler, requested_change, snapshot
from router.fit_swe import train
from router.swe import context, decide, dispatch, read_policy


class Tokenizer:
    def encode(self, s, *, add_special_tokens):
        assert not add_special_tokens
        return type("Result", (), {"ids": list(s.encode())})


class Sweep(unittest.TestCase):
    def test_only_complete_and_confirmed(self):
        messages, _ = rename_case(1, True, 8, False)
        self.assertIsNone(snapshot(messages[:6]))
        self.assertIsNotNone(snapshot(messages[:7]))
        messages[6]["content"] = "Error: 0 replacements"
        self.assertIsNone(snapshot(messages))
        messages[6]["content"] = "Successfully replaced 1 block(s) in transport.ts."
        messages[1]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            dict(path="transport.ts", limit=50)
        )
        self.assertIsNone(snapshot(messages))

    def test_stale(self):
        messages, _ = rename_case(1, True, 10, False)
        for op in ("bash", "write", "edit", "read"):
            t = dict(
                id="last", function=dict(name=op, arguments='{"path":"client.ts"}')
            )
            self.assertIsNone(
                snapshot(messages + [dict(role="assistant", tool_calls=[t])])
            )

    def test_predict_only_from_explicit_request(self):
        messages, _ = rename_case(0, True, 8, False)
        ctx = context(messages[:5])
        self.assertTrue(ctx.change.predicted)
        self.assertEqual(ctx.features["receivers"], 2)
        self.assertEqual(ctx.change.old, "push")
        self.assertEqual(ctx.change.new, "appendPacket")
        self.assertIsNone(context(messages[:4]).change)
        self.assertIsNone(context(messages[:6]).change)
        self.assertFalse(context(messages[:7]).change.predicted)
        messages[6]["content"] = "Error: 0 replacements"
        self.assertIsNone(context(messages[:7]).change)
        files = ctx.change.files
        self.assertIsNone(requested_change(files, "rename Queue.push to Other.pop"))
        self.assertIsNone(
            requested_change(
                files, "rename Queue.push to pop and rename Monitor.push to pull"
            )
        )
        self.assertIsNone(requested_change(files, "why is push slow?"))
        self.assertIsNone(
            requested_change(
                dict(files, second=files["/transport.ts"]), "rename Queue.push to pop"
            )
        )
        self.assertEqual(
            requested_change(files, "将 Queue.push 重命名为 pop").new, "pop"
        )

    def test_fit(self):
        with Path("results/swe-v2-labels.csv").open() as f:
            self.assertEqual(train(list(csv.DictReader(f))), read_policy())

    def test_routing(self):
        for mixed, brief, arm in [
            (True, False, "compiler"),
            (False, False, "substitute"),
            (True, True, "base"),
        ]:
            m, _ = rename_case(2, mixed, 10, brief)
            self.assertEqual(decide(context(m), read_policy())[0], arm)
            self.assertEqual(decide(context(m), {})[0], "base")

    def test_bank_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank.bin"
            with self.assertRaises(ValueError):
                publish(path, "stock", 1, [], pending=True)
            publish(path, "swe", 13, [], pending=True)
            self.assertEqual(
                struct.unpack("<IIII", path.read_bytes()),
                (0x454E5631, 13, 20, 0xFFFFFFFF),
            )


class AsyncSweep(unittest.IsolatedAsyncioTestCase):
    async def test_no_node_falls_back(self):
        worker = Compiler()
        m, _ = rename_case(0, True, 6, False)
        with patch(
            "router.compiler.asyncio.create_subprocess_exec",
            side_effect=FileNotFoundError(),
        ):
            self.assertEqual(await worker.run(snapshot(m)), {})
            self.assertIsNone(worker.proc)

    async def test_background_and_shadow(self):
        worker = AsyncMock()
        m, _ = rename_case(2, True, 10, False)
        worker.run.return_value = {"/client.ts": "these are different tokens"}
        with tempfile.TemporaryDirectory() as tmp:
            for shadow in (False, True):
                path = Path(tmp) / "bank.bin"
                async with dispatch(
                    path,
                    5,
                    dict(messages=m),
                    Tokenizer(),
                    worker,
                    read_policy(),
                    dict(force="compiler", shadow=shadow),
                ) as info:
                    async with asyncio.timeout(2):
                        while info["ready_ms"] is None:
                            await asyncio.sleep(0.001)
                    header = struct.unpack("<IIII", path.read_bytes()[:16])
                    self.assertEqual(header[1:], (5, 20, 0 if shadow else 2))
                    self.assertEqual(info["bank_n"] > 0, not shadow)

    async def test_worker_reuse(self):
        worker = Compiler()
        try:
            for j in (0, 1):
                m, expected = rename_case(j, True, 8, False)
                m[2]["content"] = "// 🗄\n" + m[2]["content"]
                result = await worker.run(snapshot(m))
                self.assertEqual(result["/client.ts"], expected)
                if not j:
                    pid = worker.proc.pid
                self.assertEqual(worker.proc.pid, pid)
        finally:
            await worker.close()

    async def test_does_not_wait(self):
        worker = AsyncMock()
        gate = asyncio.Event()

        async def blocked(change):
            await gate.wait()
            return {}

        worker.run.side_effect = blocked
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank.bin"
            m, _ = rename_case(2, True, 10, False)
            async with dispatch(
                path,
                15,
                dict(messages=m),
                Tokenizer(),
                worker,
                read_policy(),
                {"arm": "compiler"},
            ) as info:
                self.assertEqual(info["arm"], "compiler")
                await asyncio.sleep(0)
                self.assertIsNone(info["ready_ms"])
                self.assertEqual(
                    struct.unpack("<IIII", path.read_bytes())[3], 0xFFFFFFFF
                )
            # No publication from an abandoned worker into the next request.
            publish(path, "stock", 16, [])
            gate.set()
            await asyncio.sleep(0)
            self.assertEqual(struct.unpack("<IIII", path.read_bytes())[1:], (16, 0, 0))
            worker.run.assert_awaited_once()

    async def test_skip(self):
        worker = AsyncMock()
        with tempfile.TemporaryDirectory() as tmp:
            m, _ = rename_case(2, False, 10, False)
            async with dispatch(
                Path(tmp) / "bank.bin",
                17,
                dict(messages=m),
                Tokenizer(),
                worker,
                read_policy(),
                dict(sync=True, arm="substitute"),
            ) as info:
                self.assertEqual(info["arm"], "substitute")
                self.assertGreater(info["bank_n"], 100)
            worker.run.assert_not_awaited()
