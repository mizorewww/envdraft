import json
import unittest

from router.retrievelab import MAX_OUTPUT, TraceCache, proposals


def body(prompt="Fix api.py and leave client.py intact."):
    return {
        "messages": [{"role": "user", "content": prompt}],
        "tools": [{"function": {"name": k}} for k in ("write", "edit")],
    }


def invoke(request, name, response=None, **kwargs):
    uid = str(len(request["messages"]))
    call = {"id": uid, "function": {"name": name, "arguments": json.dumps(kwargs)}}
    request["messages"].append({"role": "assistant", "tool_calls": [call]})
    if response is not None:
        request["messages"].append(
            {"role": "tool", "tool_call_id": uid, "content": response}
        )


class Retrieval(unittest.TestCase):
    def test_cross_file_and_scope(self):
        request = body()
        invoke(request, "read", "def send(msg):\n    return msg\n", path="/repo/api.py")
        invoke(
            request,
            "read",
            "from api import send\nsend('hidden')",
            path="/repo/client.py",
        )
        out = proposals(request)
        self.assertEqual([k for k, _ in out], ["retrieval", "retrieval"])
        self.assertIn("<parameter=content>\ndef send", out[0][1])
        self.assertIn('{"oldText": "def send(msg):\\n', out[1][1])
        self.assertTrue(out[1][1].endswith('"newText": "'))
        self.assertNotIn("hidden", str(out))

    def test_edit_and_invalidate(self):
        request = body()
        invoke(request, "read", "def send(msg):\n    return msg\n", path="api.py")
        invoke(
            request,
            "edit",
            "Successfully replaced 1 block(s) in api.py.",
            path="api.py",
            edits=[{"oldText": "send", "newText": "deliver"}],
        )
        out = proposals(request)
        self.assertEqual(out[0][0], "trace")
        self.assertIn("deliver", str(out))
        self.assertNotIn("send", str(out))
        invoke(request, "write", "Error: blocked", path="api.py", content="bad")
        self.assertFalse(proposals(request))

    def test_unsupported(self):
        request = body()
        invoke(request, "read", "do not generate partial", path="api.py", limit=5)
        invoke(request, "read", "should not use this", path="../api.py")
        self.assertFalse(proposals(request))
        invoke(
            request,
            "write",
            "Successfully wrote to api.py",
            path="api.py",
            content="def update(x): return 99",
        )
        self.assertTrue(proposals(request))
        invoke(request, "bash", "done", command="some operation")
        self.assertFalse(proposals(request))

    def test_pending(self):
        request = body()
        invoke(request, "read", "def update(x): return 99", path="api.py")
        invoke(request, "edit", path="api.py")
        self.assertFalse(proposals(request))

    def test_project_and_cache(self):
        cache = TraceCache(capacity=1)
        query = body("Copy the definition of format_table into writer.py")
        old = {"fmt.py": "def format_table(rows): return OLD_VERSION"}
        query["project"] = old
        self.assertFalse(proposals(query, cache=cache))
        out = proposals(query, project=old, cache=cache)
        self.assertIn("OLD_VERSION", str(out))
        self.assertEqual(out, proposals(query, project=old, cache=cache))
        self.assertNotIn("OLD_VERSION", repr(cache._items))
        self.assertFalse(proposals(query, cache=cache))
        new = {"fmt.py": "def format_table(rows): return NEW_VERSION"}
        new_out = proposals(query, project=new, cache=cache)
        self.assertIn("NEW_VERSION", str(new_out))
        self.assertNotIn("OLD_VERSION", str(new_out))
        self.assertEqual(len(cache._items), 1)

    def test_budget(self):
        request = body()
        invoke(
            request,
            "read",
            "def first():\n"
            + "    abc\n" * 255
            + "\ndef second():\n"
            + "    xyz\n" * 255,
            path="api.py",
        )
        out = proposals(request)
        self.assertTrue(out)
        self.assertLessEqual(sum(len(s) for _, s in out), MAX_OUTPUT)
