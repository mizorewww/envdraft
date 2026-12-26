import unittest

from bench.workloads import call, tool
from router.editlab import MAX_BANK, proposals


def history(task, source, path="src.py", **opts):
    return [
        {"role": "user", "content": task},
        call(1, "read", path=path, **opts),
        tool(1, source),
    ]


class Edits(unittest.TestCase):
    def test_scoped_method(self):
        text = (
            "class Writer:\n"
            "    def put(self, text): self.put(text)\n"
            "class Cache:\n"
            "    def put(self, text): self.put(text)\n"
            "out=Writer()\ncache=Cache()\n"
            "name='中文 put'; out.put(name); cache.put(name) # put\n"
            "def f(Writer, key): Writer.put(key)\n"
        )
        expected = (
            text.replace("def put", "def emit", 1)
            .replace("self.put", "self.emit", 1)
            .replace("out.put", "out.emit")
        )
        items = proposals({"messages": history("Rename Writer.put to emit.", text)})
        self.assertIn(("python", expected), items)
        self.assertNotIn(("python", text.replace("put", "emit")), items)

    def test_imported_class(self):
        m = history(
            "Rename Writer.put to save and update colors.py",
            "class Writer:\n    def put(self,x): pass\n",
            "library.py",
        )
        client = (
            "from library import Writer\nout=Writer()\nout.put(42); cache.put(42)\n"
        )
        m.extend([call(2, "read", path="colors.py"), tool(2, client)])
        self.assertIn(
            ("python", client.replace("out.put", "out.save")),
            proposals({"messages": m}),
        )
        m[-1] = tool(2, client.replace("library", "missing"))
        self.assertFalse(proposals({"messages": m}))

    def test_import_function_with_old_or_confirmed_definition(self):
        task = "Rename storage.lookup to resolve_key in client.py"
        declaration = "def lookup(key): return key.lower()\n"
        client = (
            "from storage import (other, lookup)\n"
            "from cache import lookup as cached\n"
            "name='中文 lookup'; value=lookup(name); cached(name) # lookup\n"
            "def read(key): return lookup(key), cache.lookup(key)\n"
            "def local(lookup): return lookup('x')\n"
            "def shadow():\n    lookup = cached\n    return lookup(1)\n"
        )
        expected = (
            client.replace("other, lookup", "other, resolve_key")
            .replace("value=lookup", "value=resolve_key")
            .replace("return lookup(key)", "return resolve_key(key)")
        )
        m = history(task, declaration, "storage.py")
        m.extend([call(2, "read", path="client.py"), tool(2, client)])
        self.assertIn(("python", expected), proposals({"messages": m}))
        m.append(
            call(
                3,
                "edit",
                path="storage.py",
                edits=[{"oldText": "def lookup(", "newText": "def resolve_key("}],
            )
        )
        self.assertFalse(proposals({"messages": m}))
        m.append(tool(3, "Successfully replaced 1 block(s) in storage.py."))
        self.assertIn(("python", expected), proposals({"messages": m}))
        m.append(
            {"role": "user", "content": "Rename lookup to resolve_key in client.py."}
        )
        self.assertIn(("python", expected), proposals({"messages": m}))
        m.append({"role": "user", "content": "Explain client.py"})
        self.assertFalse(proposals({"messages": m}))

    def test_qualified_followup_must_repeat_both_names(self):
        m = history("Rename lib.send to publish.", "def send(): pass\n", "lib.py")
        client = "from lib import send\nsend()\n"
        m.extend([call(2, "read", path="client.py"), tool(2, client)])
        for phrase in (
            "changing send to publish",
            "changing send to write",
            "changing another to publish",
        ):
            row = {"role": "user", "content": f"Print client.py, {phrase}."}
            out = proposals({"messages": [*m, row]})
            if phrase == "changing send to publish":
                self.assertIn(("python", client.replace("send", "publish")), out)
            else:
                self.assertFalse(out)
        self.assertFalse(
            proposals(
                {
                    "messages": [
                        *m[1:],
                        {
                            "role": "user",
                            "content": "Print client.py changing send to publish.",
                        },
                    ]
                }
            )
        )

    def test_import_function_abstains_on_conflicts(self):
        task = "Rename storage.lookup to resolve_key in client.py"
        src = "def lookup(k): return k\n"
        use = "from storage import lookup\nprint(lookup(1))\n"
        for client in (
            use.replace("storage", "cache"),
            use.replace("storage", ".storage"),
            use.replace("import lookup", "import lookup as find"),
            use + "from other import lookup\n",
            use + "from other import *\n",
            use + "def lookup(x): return x\n",
            use + "resolve_key = print\n",
            use + "def f(resolve_key): return lookup(3)\n",
            use + "def f(): return lambda: lookup(1)\n",
        ):
            m = history(task, src, "storage.py")
            m.extend([call(2, "read", path="client.py"), tool(2, client)])
            with self.subTest(client=client):
                self.assertFalse(proposals({"messages": m}))
        m = history(task, use, "client.py")
        self.assertFalse(proposals({"messages": m}))
        for source in (
            src + "def resolve_key(k): return k\n",
            src + "lookup = other\n",
            "class Other:\n    def lookup(self): pass\n",
            "def other(): pass\n",
        ):
            self.assertFalse(
                proposals(
                    {
                        "messages": [
                            *m,
                            call(2, "read", path="storage.py"),
                            tool(2, source),
                        ]
                    }
                )
            )
        for i, path in enumerate(("lib/storage.py", "pkg/storage.py"), 2):
            m.extend([call(i, "read", path=path), tool(i, src)])
        self.assertFalse(proposals({"messages": m}))

    def test_module_function(self):
        text = (
            "def add(x): return add(x-1) if x>0 else 0\n"
            "print(add(3), o.add())\n"
            "def shadow(add): return add(3)\n"
            "# add\n"
        )
        expected = (
            text.replace("def add", "def count")
            .replace("return add(x", "return count(x")
            .replace("print(add", "print(count")
        )
        self.assertIn(
            ("python", expected),
            proposals({"messages": history("将 add 重命名为 count", text)}),
        )

    def test_uncertain(self):
        for text in (
            "def add(:\n",
            "def add(): pass\ndef add(): pass\n",
            "def add(): pass\ndef count(): pass\n",
        ):
            self.assertEqual(
                proposals({"messages": history("Rename add to count", text)}), []
            )

    def test_exact_patch(self):
        task = (
            "Apply the following patch to data.ini\n@@ -1,2 +1,2 @@\n a=1\n-b=2\n+b=8\n"
        )
        for text in ("a=1\nb=2", "a=1\nb=2\n"):
            items = proposals({"messages": history(task, text, "data.ini")})
            self.assertIn(("patch", text.replace("b=2", "b=8")), items)
        for text in ("a=2\nb=2\n", "a=1\nb=2\na=1\nb=2\n"):
            self.assertEqual(
                proposals({"messages": history(task, text, "data.ini")}), []
            )

    def test_successful_edits_only(self):
        m = history("Fix src.py", "def test(): return 1\n")
        m.append(
            call(
                2,
                "edit",
                path="src.py",
                edits=[{"oldText": "return 1", "newText": "return 2"}],
            )
        )
        self.assertFalse(proposals({"messages": m}))
        self.assertFalse(proposals({"messages": m + [tool(2, "Error: no matches")]}))
        rows = proposals(
            {"messages": m + [tool(2, "Successfully replaced 1 block(s).")]}
        )
        self.assertTrue(any("return 2" in s for _, s in rows))
        self.assertFalse(any("return 1" in s for _, s in rows))

    def test_truncated_or_missing(self):
        text = "def f(): pass\n"
        for m in (
            history("Fix src.py", text, offset=3),
            history("Fix src.py", text, limit=3),
            history("Fix src.py", text + "[Showing lines 1-2 of 30]"),
            history("Fix src.py", text * 1200),
            history("Fix src.py", text)[:-1],
            history("Summarize src.py", text),
        ):
            self.assertFalse(proposals({"messages": m}))
        m = history("Fix src.py", text)
        m[-1]["tool_call_id"] = "unrelated"
        self.assertFalse(proposals({"messages": m}))

    def test_budget(self):
        m = history("Fix the script.", "def f():\n    pass\n" + "# comment\n" * 990)
        out = proposals({"messages": m})
        self.assertTrue(out)
        self.assertLessEqual(sum(len(s) for _, s in out), MAX_BANK)
