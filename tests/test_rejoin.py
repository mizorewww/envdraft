import json
import unittest

from router.rejoin import Cursor, Rejoin, active


class RejoinTest(unittest.TestCase):
    def test_escaped_quotes_and_newline(self):
        prefix = (
            '<parameter=edits>\n[{"oldText": '
            + json.dumps('if ok:\n    x = "one"\n    return x\n')
            + ', "newText": "if ok:\\n    x = 2\\n'
        )
        offers = Rejoin([]).suggestions(prefix)
        self.assertIn("    return x\\n", offers)
        self.assertEqual(active(prefix)[0], r"if ok:\n    x = \"one\"\n    return x\n")

    def test_new_object_cannot_reuse_previous_oldtext(self):
        prefix = '<parameter=edits>\n[{"oldText":"item","newText":"item2"},{"newText":"'
        self.assertIsNone(active(prefix)[0])
        self.assertEqual(Rejoin([]).suggestions(prefix), [])
        self.assertIsNone(active(prefix + 'end"}]</parameter>'))

    def test_script_body_and_close(self):
        old = "cat <<'END'\na line\nmore stuff\nprint(5)\nexit\nEND\n"
        index = Rejoin(
            [
                {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": old}),
                            }
                        }
                    ]
                }
            ]
        )
        prefix = "<parameter=command>\ncat <<EOF\na line\nchanged\npri"
        self.assertIn("nt(5)\nexit", index.suggestions(prefix))
        self.assertFalse(index.suggestions(prefix + "nt(6)\nEOF\n"))

    def test_reindent_only_after_block_opener(self):
        index = Cursor("abc\ndo_task()\nrun()\n", False)
        self.assertIn(
            "    do_task()\n    run()\n",
            [s for _, _, s in index.suggest("abc\nif cond:\n", True)],
        )
        self.assertNotIn(
            "    do_task()\n    run()\n",
            [s for _, _, s in index.suggest("abc\nx=5\n", True)],
        )

    def test_boundary_and_matching_native_are_removed(self):
        class Codes:
            def decode(self, ids, **kwargs):
                return "".join(chr(i) for i in ids)

            def encode(self, text, **kwargs):
                words = list(map(ord, text))
                if text.endswith("bad"):
                    words[0] = 0
                return type("Ids", (), {"ids": words})()

        index = Rejoin([])
        index.suggestions = lambda text: ["bad", "abcdefgh", "abcdefgyz", "tail"]
        paths = list(index.propose(Codes(), [65, 66], list(map(ord, "abcdefg"))))
        self.assertEqual(paths, [tuple(map(ord, "tail"))])
