"""Bounded, message-only Python and patch drafters. No filesystem or execution."""

import ast
import difflib
import json
import keyword
import re
from collections import Counter
from pathlib import PurePosixPath

from router.bank import texts

MAX_FILE = 12_000
MAX_BANK = 24_000
IDENT = r"[a-zA-Z_]\w*"
RENAME = re.compile(
    rf"(?i:\brename\s+|将\s*|把\s*)[\x60'\"]?(?:({IDENT})\.)?({IDENT})[\x60'\"]?"
    rf"(?:\s+(?i:to)\s+|\s*(?:重命名为|改名为|改为)\s*)[\x60'\"]?(?:({IDENT})\.)?({IDENT})"
)
ACTION = re.compile(
    r"\b(fix|refactor|edit|change|update|replace|patch|diff|rewrite|implement|modify|repair|write)\b|修改|修复|替换|实现|重写|补丁",
    re.IGNORECASE,
)
FUN = (ast.FunctionDef, ast.AsyncFunctionDef)


def _files(messages):
    """Use only acknowledged calls, treating snapshots as historical observations."""
    pending, seen = {}, {}
    for message in messages:
        if message.get("role") == "assistant":
            for item in (message.get("tool_calls") or [])[:16]:
                try:
                    call = item["function"]
                    name, args = call["name"], json.loads(call["arguments"])
                    path = args["path"]
                    if (
                        not isinstance(path, str)
                        or not 0 < len(path) <= 512
                        or any(s in path for s in "\r\n<>")
                    ):
                        continue
                    if name in ("read", "edit", "write"):
                        pending[item["id"]] = name, path, args
                except (TypeError, ValueError, KeyError, RecursionError):
                    continue
        if message.get("role") != "tool":
            continue
        key = message.get("tool_call_id")
        if not isinstance(key, str) or key not in pending:
            continue
        name, path, args = pending.pop(key)
        prior = seen.pop(path, None)
        text = message.get("content")
        if not isinstance(text, str) or not 0 < len(text) <= MAX_FILE:
            continue
        if name == "read":
            if (
                "offset" in args
                or "limit" in args
                or re.search(
                    r"(?i)^(?:error:|enoent)|\[showing lines|output truncated", text
                )
            ):
                continue
        elif name == "write" and text.startswith("Successfully wrote"):
            text = args.get("content")
        elif (
            name == "edit"
            and prior
            and text.startswith(("Successfully replaced", "Edited "))
        ):
            edits = args.get("edits", [args])
            if (
                not isinstance(edits, list)
                or len(edits) != 1
                or not isinstance(edits[0], dict)
            ):
                continue
            old, new = edits[0].get("oldText"), edits[0].get("newText")
            if (
                not isinstance(old, str)
                or not old
                or not isinstance(new, str)
                or prior.count(old) != 1
            ):
                continue
            text = prior.replace(old, new)
        else:
            continue
        if isinstance(text, str) and 0 < len(text) <= MAX_FILE:
            seen[path] = text
    for _, path, _ in pending.values():
        seen.pop(path, None)
    return dict(list(seen.items())[-6:])


def _intent(user):
    changes = RENAME.findall(user)
    if len(changes) != 1:
        return
    cls, old, qual, new = changes[0]
    if (
        old != new
        and (not qual or cls == qual)
        and not keyword.iskeyword(new)
        and len(new) <= 128
    ):
        return cls, old, new


def _bindings(nodes):
    """Over-approximate shadowing. Skip uncertain bindings rather than rewrite them."""
    for x in nodes:
        if isinstance(x, ast.Name) and isinstance(x.ctx, (ast.Store, ast.Del)):
            yield x.id
        elif isinstance(x, ast.arg):
            yield x.arg
        elif isinstance(x, ast.alias):
            yield x.asname or x.name.split(".")[0]
        elif isinstance(
            x, (*FUN, ast.ClassDef, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)
        ):
            yield x.name


def _module_bindings(tree):
    """Count top-level bindings, keeping function-local shadows out of scope."""
    pending = list(tree.body)
    while pending:
        node = pending.pop()
        yield from _bindings((node,))
        if not isinstance(node, (*FUN, ast.ClassDef, ast.Lambda)):
            pending.extend(ast.iter_child_nodes(node))


def _import_function(tree, files, qualifier, old, new):
    """Resolve one direct import against a unique observed module snapshot."""
    imports = [
        (node.module, alias)
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module and not node.level
        for alias in node.names
        if alias.name == old
        and (not qualifier or node.module == qualifier)
        and (not alias.asname or node.module == qualifier)
    ]
    if len(imports) != 1:
        return
    module, alias = imports[0]
    if alias.asname or "." in module:
        return
    sources = [
        text
        for path, text in files.items()
        if PurePosixPath(path).name == module + ".py"
    ]
    if len(sources) != 1:
        return
    root = ast.parse(sources[0])
    declarations = [x for x in root.body if isinstance(x, FUN) and x.name in (old, new)]
    if len(declarations) != 1:
        return
    # A successful edit may already have renamed the definition. Reject either
    # spelling if another module-level binding or wildcard obscures its origin.
    symbols = Counter(_module_bindings(root))
    local = Counter(_module_bindings(tree))
    if (
        symbols[old] + symbols[new] != 1
        or symbols["*"]
        or local[old] != 1
        or local[new]
        or local["*"]
    ):
        return
    return alias


def _imports_method(tree, files, cls, old):
    """Confirm an unaliased local import using only previously observed text."""
    imports = [
        node.module
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and node.module
        and any(a.name == cls and not a.asname for a in node.names)
    ]
    if len(imports) != 1:
        return False
    stem = imports[0].split(".")[-1] + ".py"
    matches = [s for p, s in files.items() if PurePosixPath(p).name == stem]
    if len(matches) != 1:
        return False
    root = ast.parse(matches[0])
    classes = [x for x in root.body if isinstance(x, ast.ClassDef) and x.name == cls]
    return (
        len(classes) == 1
        and sum(isinstance(x, FUN) and x.name == old for x in classes[0].body) == 1
    )


def _rename(source, tree, change, files):
    """Unambiguous module function or class method; preserve original bytes."""
    cls, old, new = change
    parents = tree.body
    definition = _import_function(tree, files, cls, old, new)
    imported = definition is not None
    if imported:
        if cls and any(isinstance(x, ast.ClassDef) and x.name == cls for x in parents):
            return
        cls = ""
    elif not cls:
        local = Counter(_module_bindings(tree))
        if local[old] != 1 or local[new] or local["*"]:
            return
    if cls:
        found = [x for x in parents if isinstance(x, ast.ClassDef) and x.name == cls]
        if not found and _imports_method(tree, files, cls, old):
            imported = True
        elif len(found) == 1:
            parents = found[0].body
        else:
            return
    data = source.encode()
    starts = [0] + [m.end() for m in re.finditer(b"\n", data)]
    positions = set()
    if definition is not None:
        positions.add(starts[definition.lineno - 1] + definition.col_offset)
    if not imported:
        declarations = [x for x in parents if isinstance(x, FUN) and x.name == old]
        if len(declarations) != 1 or any(
            getattr(x, "name", None) == new for x in parents
        ):
            return
        definition = declarations[0]
        start = starts[definition.lineno - 1] + definition.col_offset
        match = re.match(rb"(?:async\s+)?def\s+([a-zA-Z_]\w*)", data[start:])
        if not match or match[1] != old.encode():
            return
        positions.add(start + match.start(1))
    if cls:
        # Only resolve a module-level receiver with one direct constructor binding.
        bound = Counter(_bindings(ast.walk(tree)))
        owners = {
            n.targets[0].id
            for n in tree.body
            if isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name)
            and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name)
            and n.value.func.id == cls
            and bound[n.targets[0].id] == 1
        }
        owners.add(cls)
    for top in tree.body:
        if isinstance(top, ast.ClassDef):
            if (
                imported
                and not cls
                and any(
                    isinstance(node, ast.Name) and node.id == old
                    for node in ast.walk(top)
                )
            ):
                return
            if not cls or top.name != cls:
                continue
            blocks = [x for x in top.body if isinstance(x, FUN)]
        else:
            blocks = [top]
        for block in blocks:
            nodes = list(ast.walk(block))
            if any(
                isinstance(
                    x, (*FUN, ast.ClassDef, ast.Lambda, ast.Global, ast.Nonlocal)
                )
                and x is not block
                for x in nodes
            ):
                if (
                    imported
                    and not cls
                    and any(isinstance(x, ast.Name) and x.id == old for x in nodes)
                ):
                    return
                continue
            if cls:
                allowed = owners
                if isinstance(block, FUN):
                    bound = list(_bindings(nodes))
                    allowed = owners.difference(bound)
                    if (
                        isinstance(top, ast.ClassDef)
                        and block.args.args
                        and block.args.args[0].arg == "self"
                        and bound.count("self") == 1
                    ):
                        allowed = allowed | {"self"}
                for x in nodes:
                    if (
                        isinstance(x, ast.Attribute)
                        and x.attr == old
                        and isinstance(x.value, ast.Name)
                        and x.value.id in allowed
                    ):
                        positions.add(
                            starts[x.end_lineno - 1]
                            + x.end_col_offset
                            - len(old.encode())
                        )
            else:
                bound = set(_bindings(x for x in nodes if x is not definition))
                if old in bound or new in bound:
                    if (
                        imported
                        and old not in bound
                        and any(isinstance(x, ast.Name) and x.id == old for x in nodes)
                    ):
                        # Replacing this reference would capture a different local.
                        return
                    continue
                for x in nodes:
                    if (
                        isinstance(x, ast.Name)
                        and x.id == old
                        and isinstance(x.ctx, ast.Load)
                    ):
                        positions.add(starts[x.lineno - 1] + x.col_offset)
    if not positions or len(positions) > 512:
        return
    for at in sorted(positions, reverse=True):
        if data[at : at + len(old.encode())] != old.encode():
            return
        data = data[:at] + new.encode() + data[at + len(old.encode()) :]
    return data.decode()


def _hunk(user, source):
    """Apply one explicit unified-diff hunk only at its exact unique context."""
    lines = user.splitlines()
    heads = [i for i, s in enumerate(lines) if s.startswith("@@ ")]
    if len(heads) != 1:
        return
    mark = heads[0]
    m = re.match(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@", lines[mark])
    if not m:
        return
    before, after = [], []
    for line in lines[mark + 1 :]:
        if not line or line[0] not in "+- ":
            break
        if line[0] != "+":
            before.append(line[1:])
        if line[0] != "-":
            after.append(line[1:])
    if not before or len(before) != int(m[1] or 1) or len(after) != int(m[2] or 1):
        return
    original = source.splitlines()
    starts = [i for i, s in enumerate(original) if s == before[0]]
    if len(starts) > 128:
        return
    starts = [i for i in starts if original[i : i + len(before)] == before]
    if len(starts) == 1:
        i = starts[0]
        return "\n".join(original[:i] + after + original[i + len(before) :]) + (
            "\n" if source.endswith("\n") else ""
        )


def _render(path, source, changed, kind):
    if changed and changed != source:
        yield kind, changed
        if len(source.splitlines()) + len(changed.splitlines()) <= 400:
            diff = "".join(
                difflib.unified_diff(
                    source.splitlines(True),
                    changed.splitlines(True),
                    "a/" + path.lstrip("/"),
                    "b/" + path.lstrip("/"),
                )
            )
            yield "patch", diff
    # Pi's native model serializes XML tool parameters. Edits nest JSON within XML.
    head = (
        "<tool_call>\n<function={0}>\n<parameter=path>\n"
        + path
        + "\n</parameter>\n<parameter={1}>\n"
    )
    text = source.rstrip("\n")
    before = json.dumps(text, ensure_ascii=False)
    after = json.dumps((changed or source).rstrip("\n"), ensure_ascii=False)
    yield (
        "patch",
        head.replace("{0}", "edit").replace("{1}", "edits")
        + '[{"oldText": '
        + before
        + ', "newText": '
        + after
        + "}]\n</parameter>\n</function>\n</tool_call>",
    )
    yield (
        kind,
        head.replace("{0}", "write").replace("{1}", "content")
        + (changed or source).rstrip("\n")
        + "\n</parameter>\n</function>\n</tool_call>",
    )


def proposals(body: dict) -> list[tuple[str, str]]:
    messages = body.get("messages", [])[-32:]
    user = next(
        (
            s[:5000]
            for m in reversed(messages)
            if m.get("role") == "user"
            for s in texts(m)
        ),
        "",
    )
    change = _intent(user)
    # A follow-up may repeat both names without the module. Require agreement
    # with the preceding user turn before carrying the qualification forward.
    if not RENAME.search(user) and re.search(
        rf"(?i)\bchanging\s+{IDENT}\s+to\s+{IDENT}", user
    ):
        users = [m for m in messages if m.get("role") == "user"]
        if len(users) < 2:
            return []
        previous = _intent(next(iter(texts(users[-2])), "")[:5000])
        repeated = _intent(re.sub(r"(?i)\bchanging\s+", "Rename ", user))
        if not previous or not previous[0] or repeated != ("", *previous[1:]):
            return []
        change = previous
    if RENAME.search(user) and not change:
        return []
    if not change and not ACTION.search(user) and "@@ " not in user:
        return []
    files = _files(messages)
    targets = [p for p in files if PurePosixPath(p).name in user]
    result = []
    budget = MAX_BANK
    for path in reversed(targets or list(files)[-3:]):
        source = files[path]
        if "\x00" in source:
            continue
        kind = "patch"
        changed = None
        try:
            if "@@ " in user:
                changed = _hunk(user, source)
                if not changed:
                    continue
            elif path.endswith(".py"):
                tree = ast.parse(source)
                if change:
                    changed = _rename(source, tree, change, files)
                    if not changed:
                        continue
                else:
                    if not any(isinstance(n, (*FUN, ast.ClassDef)) for n in tree.body):
                        continue
                    changed = ast.unparse(tree) + "\n"
                kind = "python"
            elif change:
                continue
        except (
            SyntaxError,
            RecursionError,
            TypeError,
            ValueError,
            OverflowError,
            IndexError,
        ):
            continue
        for item in _render(path, source, changed, kind):
            if 4 <= len(item[1]) <= budget and item not in result:
                budget -= len(item[1])
                result.append(item)
    return result
