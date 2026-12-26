"""Bounded XML, JSON and Python candidates from a previously observed module.

Only propose text. Do not import the file, resolve dependencies or execute it.
"""

import ast
import json
import posixpath
import re
import sys

from router import retrievelab, toolslab

MAX_CHARS = 7000


def bodies(tree, source, question):
    """Rank complete definitions, keeping the actual source spelling."""
    names = set(re.findall(r"[a-z_]\w*", question.lower()))
    lines = source.splitlines(keepends=True)
    blocks = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
        raw = "".join(lines[start - 1 : node.end_lineno]).rstrip("\r\n")
        if not 24 <= len(raw) <= 1500:
            continue
        terms = {w.lower() for w in re.findall(r"[a-zA-Z_]\w{3,}", raw)}
        score = 10 * (node.name.lower() in names) + len(names & terms)
        blocks.append((score, raw))
    return [text for _, text in sorted(blocks, key=lambda b: b[0], reverse=True)[:3]]


def test_prefixes(tree, path):
    """Propose a small setup for stand-alone imports, without running anything."""
    imports = {}
    for node in tree.body[:64]:
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            key = node.module
            if key.split(".")[0] not in sys.stdlib_module_names and len(key) <= 90:
                imports[key] = [n.name for n in node.names[:5] if n.name.isidentifier()]
    directory, filename = posixpath.split(path)
    if not toolslab.NAME.fullmatch(path) or not filename[:-3].isidentifier():
        return
    cwd = f"cd {directory} && " if directory and directory.startswith("/") else ""
    for python, opening in (
        ("python3", '-c "\n'),
        ("python", "- <<'PY'\n"),
        ("python3", "- <<'EOF'\n"),
    ):
        yield toolslab._start("bash") + cwd + python + " " + opening + "import sys"
    if not imports:
        return
    for quote in ("'", '"'):
        setup = ["import sys", "from unittest.mock import MagicMock"]
        for module in list(imports)[:6]:
            for key in (module.split(".")[0], module):
                assignment = f"sys.modules[{quote}{key}{quote}] = MagicMock()"
                if assignment not in setup:
                    setup.append(assignment)
        yield "\n".join(setup) + "\n"
    setup = ["import sys, types"]
    for key, names in list(imports.items())[:5]:
        setup.append(f"sys.modules['{key}'] = types.ModuleType('{key}')")
        setup.extend(f"sys.modules['{key}'].{n} = None" for n in names)
    yield "\n".join(setup) + "\n"
    yield f"import importlib.util\nspec = importlib.util.spec_from_file_location('{filename[:-3]}', '{filename}')\nmod = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(mod)"


def proposals(body):
    if body.get("tool_choice") not in (None, "auto", "required"):
        return []
    tools = toolslab._schema(body.get("tools"))
    messages = body.get("messages", [])[-32:]
    if not tools or not messages:
        return []
    question = next(
        (toolslab._text(m) for m in reversed(messages) if m.get("role") == "user"), ""
    )
    files = retrievelab._observed(messages, None)
    out = []
    left = MAX_CHARS

    def add(kind, text):
        nonlocal left
        if 12 <= len(text) <= left and (kind, text) not in out:
            out.append((kind, text))
            left -= len(text)

    for path, (source, _) in list(files.items())[-2:]:
        if not path.endswith(".py"):
            continue
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError, OverflowError):
            continue
        if "edit" in tools:
            header = toolslab._start("edit") + path + toolslab._tail("edit")
            add("patch", header + '[{"oldText": "')
            for block in bodies(tree, source, question):
                before = json.dumps(block, ensure_ascii=False)
                # Realignment at the beginning of a newText value helps on
                # unchanged leading lines. Never propose an entire no-op edit.
                add(
                    "patch",
                    '[{"oldText": '
                    + before
                    + ', "newText": '
                    + before[: min(len(before) - 1, 180)],
                )
        if "bash" in tools:
            for prefix in test_prefixes(tree, path):
                add("shell", prefix)
    return out
