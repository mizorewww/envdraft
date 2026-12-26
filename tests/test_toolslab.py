import json
import unittest

from router.toolslab import CLOSE, END, KNOWN, _closing_stack, proposals


def body(text):
    return {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": {
                        "required": list(args),
                        "properties": {k: {} for k in args},
                    },
                },
            }
            for name, args in KNOWN.items()
        ],
        "messages": [
            {"role": "system", "content": "<cwd>\n/home/app\n</cwd>"},
            {"role": "user", "content": [{"type": "text", "text": text}]},
        ],
    }


def after(b, name, args, output):
    b["messages"].extend(
        [
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": name, "arguments": json.dumps(args)}}
                ],
            },
            {"role": "tool", "content": output},
        ]
    )


class ToolLab(unittest.TestCase):
    def test_ast_candidates_only_for_available_tools_and_observations(self):
        from bench.workloads import call, tool
        from router import ast_candidates

        request = body("Update run in app.py")
        source = (
            "from example.lib import Model\n"
            "raise RuntimeError('must never execute source')\n"
            "def run(obj):\n    return obj.size()\n"
        )
        request["messages"].append(call(1, "read", path="/work/app.py"))
        self.assertEqual(ast_candidates.proposals(request), [])
        request["messages"].append(tool(1, source))
        pairs = ast_candidates.proposals(request)
        self.assertLessEqual(sum(len(s) for _, s in pairs), ast_candidates.MAX_CHARS)
        self.assertTrue(any("example.lib" in s for k, s in pairs if k == "shell"))
        self.assertTrue(
            any("def run" in s and "newText" in s for k, s in pairs if k == "patch")
        )
        request["tools"] = [
            t for t in request["tools"] if t["function"]["name"] == "edit"
        ]
        self.assertEqual({k for k, _ in ast_candidates.proposals(request)}, {"patch"})
        request["tool_choice"] = "none"
        self.assertFalse(ast_candidates.proposals(request))
        request["tool_choice"] = "auto"
        request["messages"].extend([call(2, "bash", command="run"), tool(2, "success")])
        self.assertFalse(ast_candidates.proposals(request))

    def test_wire_format(self):
        b = body("Read conf/a.toml and run python validate.py.")
        q = proposals(b)
        self.assertIn(
            (
                "tool",
                "<tool_call>\n<function=read>\n<parameter=path>\n/home/app/conf/a.toml"
                + CLOSE
                + END,
            ),
            q,
        )
        self.assertIn(
            (
                "shell",
                "<tool_call>\n<function=bash>\n<parameter=command>\ncd /home/app && python validate.py"
                + CLOSE
                + END,
            ),
            q,
        )
        self.assertIn(("syntax", CLOSE + END), q)
        self.assertTrue(q[-1][1].startswith("<tool_call>\n<function=read>"))
        self.assertFalse(any("<function=write>" in x for _, x in q))
        b["parallel_tool_calls"] = False
        self.assertFalse(any("</tool_call><tool_call>" in x for _, x in proposals(b)))

    def test_rank_and_causal_arguments(self):
        b = body("Fix test.java in the current project and run make test.")
        after(b, "read", {"path": "/home/app/test.java"}, "package a;\n")
        self.assertTrue(proposals(b)[-1][1].startswith("<tool_call>\n<function=bash>"))
        after(
            b,
            "bash",
            {"command": "make test"},
            "Error: invalid type\nrun sh unknown.sh",
        )
        q = proposals(b)
        self.assertTrue(q[-1][1].startswith("<tool_call>\n<function=write>"))
        self.assertTrue(
            q[-1][1].endswith(
                "/home/app/test.java\n</parameter>\n<parameter=content>\n"
            )
        )
        self.assertFalse(any("unknown.sh" in s for _, s in q))

    def test_tool_schema(self):
        b = body("Fix example.py then run pytest example.py")
        b["tool_choice"] = {"type": "function", "function": {"name": "bash"}}
        self.assertTrue(all(k in ("syntax", "shell") for k, s in proposals(b)))
        b["tool_choice"] = "none"
        self.assertEqual(proposals(b), [])
        self.assertEqual(proposals({"messages": []}), [])
        malformed = body("Use a.py")
        malformed["tools"] = [
            None,
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "parameters": {"properties": {"extra": {}}},
                },
            },
        ]
        self.assertEqual(proposals(malformed), [])

    def test_stack(self):
        self.assertEqual(_closing_stack('get({"[": ['), "]})")
        self.assertEqual(_closing_stack("app([)"), "")
        b = body("Complete this call\nget({")
        self.assertIn(("syntax", "get({})" + CLOSE + END), proposals(b))

    def test_bounded_and_stable(self):
        b = body(
            "Fix /repo/a.js " + " ".join("src/n" + str(i) + ".ts" for i in range(2000))
        )
        after(b, "bash", {"command": "echo " + "x" * 80000}, "")
        items = proposals(b)
        self.assertEqual(items, proposals(b))
        self.assertLessEqual(len(items), 17)
        self.assertLess(sum(len(text) for _, text in items), 10000)
