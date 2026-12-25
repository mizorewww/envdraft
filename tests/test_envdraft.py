import json
import struct
import tempfile
import unittest
from pathlib import Path

from router.bank import publish, views
from router.compiler import proposals
from router.train import stream


class Test(unittest.TestCase):
    def test_limits(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "bank"
            self.assertEqual(publish(p, "learned", 12, [(1, [1] * 1000000)]), 65536)
            self.assertEqual(
                struct.unpack("<IIII", p.read_bytes()[:16]), (0x454E5631, 12, 3, 1)
            )
            publish(p, "ar", 13, [])
            self.assertEqual(len(p.read_bytes()), 16)

    def test_view(self):
        body = 'def example():\n    print("a")\n'
        result = views(
            [{"role": "tool", "content": "cat > x <<'EOF'\n" + body + "EOF\n"}]
        )
        self.assertIn((1, body), result)

    def test_synthetic(self):
        y = list(range(1, 30))
        rows = list(stream([80] * 5, [(1, y)], y))
        self.assertEqual(rows[0][1:], (0, 7))

    def test_binding(self):
        def call(id, name, **a):
            return {
                "role": "assistant",
                "tool_calls": [
                    dict(id=id, function=dict(name=name, arguments=json.dumps(a)))
                ],
            }

        def read(k, path, content):
            return [
                call(k, "read", path=path),
                dict(role="tool", tool_call_id=k, content=content),
            ]

        a = "export class Mail { send(s: string){} }\nexport class Bus { send(s: string){} }"
        b = 'import {Mail, Bus} from "./api";\nconst a = new Mail(), b = new Bus();\na.send("hi"); b.send("hi");'
        hist = read("1", "api.ts", a) + read("2", "use.ts", b)
        self.assertFalse(list(proposals(hist)))
        hist.append(
            call(
                "3",
                "edit",
                path="api.ts",
                oldText="class Mail { send",
                newText="class Mail { dispatch",
            )
        )
        self.assertIn((3, b.replace("a.send", "a.dispatch")), list(proposals(hist)))
