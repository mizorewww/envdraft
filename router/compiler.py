"""Extract a change from observed Pi calls. TypeScript only sees in-memory files."""

import asyncio
import json
import posixpath
import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

SCRIPT = str(Path(__file__).with_name("rename.cjs"))
IDENT = r"[A-Za-z_$][\w$]*"


@dataclass
class Change:
    files: dict
    anchor: str
    position: int
    old: str
    new: str
    predicted: bool = False

    def payload(self):
        return json.dumps(
            dict(
                files=self.files,
                anchor=self.anchor,
                position=self.position,
                newName=self.new,
            )
        )

    def pattern(self):
        return re.compile(r"(?<![\w$])" + re.escape(self.old) + r"(?![\w$])")


def single_change(files, path, args):
    edits = args.get("edits", [args])
    if not isinstance(edits, list) or len(edits) != 1:
        return
    before, after = edits[0]["oldText"], edits[0]["newText"]
    if (
        not before
        or len(before) > 40000
        or len(after) > 40000
        or files[path].count(before) != 1
    ):
        return
    a, b = [re.findall(IDENT + "|.", text, re.S) for text in (before, after)]
    if len(a) != len(b):
        return
    delta = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(delta) != 1:
        return
    i = delta[0]
    if not all(re.fullmatch(IDENT, w) for w in [a[i], b[i]]):
        return
    start = files[path].index(before) + len("".join(a[:i]))
    pos = len(files[path][:start].encode("utf-16-le")) // 2
    return Change(files.copy(), path, pos, a[i], b[i])


def requested_change(files, user):
    """A hypothesis, never an edit. Pi may batch declaration and usage changes."""
    if len(files) < 2 or sum(map(len, files.values())) > 160000:
        return
    request = user[:2400].replace(chr(96), "")
    named = re.findall(
        rf"(?:(?i:\brename)\s+|将\s*|把\s*)({IDENT})\.({IDENT})"
        rf"(?:\s+(?i:to)\s+|\s*(?:重命名为|改名为|改为)\s*)"
        rf"(?:({IDENT})\.)?({IDENT})(?![\w$])",
        request,
    )
    if len(named) != 1:
        return
    cls, old, qualifier, new = named[0]
    if old == new or (qualifier and qualifier != cls):
        return
    # Conservative, bounded subset: a named type with the method as
    # the first member. Avoid guessing through arbitrary nested braces.
    pattern = re.compile(
        rf"\b(?:class|interface)\s+{re.escape(cls)}\s*\{{\s*"
        rf"(?:(?:public|protected|private|async|static|readonly)\s+){{0,4}}"
        rf"({re.escape(old)})\s*\("
    )
    matches = [(p, m.start(1)) for p, s in files.items() for m in pattern.finditer(s)]
    if len(matches) == 1:
        path, start = matches[0]
        pos = len(files[path][:start].encode("utf-16-le")) // 2
        return Change(files.copy(), path, pos, old, new, True)


def snapshot(messages, *, strict=True, intent=None):
    pending, files = {}, {}
    change = None
    can_predict = bool(intent)
    for m in messages:
        if m.get("role") == "tool" and isinstance(m.get("tool_call_id"), str):
            op, path, args = pending.pop(m["tool_call_id"], (None, None, None))
            text = m.get("content")
            if op == "read" and isinstance(text, str) and 0 < len(text) < 40000:
                if not re.search(
                    r"(?i)^(error:|ENOENT)|\[showing lines|output truncated", text
                ):
                    files[path] = text
            if op == "edit" and strict:
                if isinstance(text, str) and re.match(
                    r"(?i)^(successfully (replaced|edited)|edited )", text
                ):
                    try:
                        change = single_change(files, path, args)
                    except (KeyError, IndexError, TypeError, ValueError):
                        change = None
                files.pop(path, None)
        if m.get("role") != "assistant":
            continue
        for t in m.get("tool_calls") or []:
            try:
                f = t["function"]
                op = f["name"]
                if strict and op in ("bash", "write", "edit", "apply_patch"):
                    change = None
                    if op != "bash":
                        can_predict = False
                    if op in ("bash", "apply_patch"):
                        files.clear()
                        pending.clear()
                args = json.loads(f["arguments"])
                path = args["path"]
                if not isinstance(path, str) or not path.endswith((".ts", ".tsx")):
                    continue
                path = posixpath.normpath("/" + path.lstrip("/"))
                if op == "read":
                    if strict:
                        files.pop(path, None)
                        if change and path in change.files:
                            change = None
                    if "offset" not in args and "limit" not in args:
                        pending[t["id"]] = op, path, args
                if op == "write" and strict:
                    files.pop(path, None)
                if op == "edit" and path in files:
                    if strict:
                        pending[t["id"]] = op, path, args
                    else:
                        change = single_change(files, path, args)
            except (KeyError, IndexError, TypeError, ValueError):
                continue
    if change and sum(map(len, change.files.values())) <= 160000:
        return change
    if can_predict and not pending and messages and messages[-1].get("role") == "tool":
        return requested_change(files, intent)


def variants(change, result, kind):
    for k, v in result.items():
        if k in change.files and v != change.files[k]:
            yield kind, v
            yield kind, json.dumps(v, ensure_ascii=False)[1:-1]


@lru_cache(maxsize=4)
def rename(payload):
    result = subprocess.run(
        ["node", SCRIPT],
        input=payload,
        text=True,
        capture_output=True,
        timeout=2,
        check=True,
    )
    return json.loads(result.stdout)


def proposals(messages):
    # Historical baseline permits a still-pending edit.
    change = snapshot(messages, strict=False)
    if change:
        try:
            yield from variants(change, rename(change.payload())["files"], 3)
        except (ValueError, subprocess.SubprocessError, OSError):
            return


class Compiler:
    """One bounded worker per serialized gateway. No project cache."""

    def __init__(self):
        self.proc = None

    async def close(self):
        proc, self.proc = self.proc, None
        if proc:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            # Drain a terminated worker even if a large reply filled the pipe.
            await proc.communicate()

    async def run(self, change):
        try:
            async with asyncio.timeout(2):
                if not self.proc or self.proc.returncode is not None:
                    self.proc = await asyncio.create_subprocess_exec(
                        "node",
                        "--max-old-space-size=256",
                        SCRIPT,
                        "--worker",
                        stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.DEVNULL,
                        limit=4_000_000,
                    )
                self.proc.stdin.write(change.payload().encode() + b"\n")
                await self.proc.stdin.drain()
                result = json.loads(await self.proc.stdout.readline())
                return result["files"] if result else {}
        except asyncio.CancelledError:
            await self.close()
            raise
        except (OSError, ValueError, TimeoutError, KeyError):
            await self.close()
            return {}
