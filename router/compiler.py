"""Only use observed read results and an already issued unambiguous edit."""

import json
import posixpath
import re
import subprocess
from functools import lru_cache


@lru_cache(maxsize=4)
def rename(payload):
    result = subprocess.run(
        ["node", "router/rename.cjs"],
        input=payload,
        text=True,
        capture_output=True,
        timeout=2,
    )
    result.check_returncode()
    return json.loads(result.stdout)


def proposals(messages):
    reads = {}
    files = {}
    change = None
    for m in messages:
        if m.get("role") == "tool" and m.get("tool_call_id") in reads:
            text = m.get("content")
            if isinstance(text, str) and len(text) < 40000:
                files[reads[m["tool_call_id"]]] = text
        for t in m.get("tool_calls") or []:
            try:
                f = t["function"]
                args = json.loads(f["arguments"])
                path = args["path"]
                if not isinstance(path, str) or not path.endswith((".ts", ".tsx")):
                    continue
                path = posixpath.normpath("/" + path.lstrip("/"))
                if f["name"] == "read" and "offset" not in args and "limit" not in args:
                    reads[t["id"]] = path
                if f["name"] == "edit" and path in files:
                    edits = args.get("edits", [args])
                    if len(edits) != 1:
                        continue
                    before, after = edits[0]["oldText"], edits[0]["newText"]
                    if not before or files[path].count(before) != 1:
                        continue
                    pattern = r"[a-zA-Z_$][\w$]*|."
                    a, b = [re.findall(pattern, text, re.S) for text in (before, after)]
                    if len(a) != len(b):
                        continue
                    delta = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
                    if len(delta) != 1:
                        continue
                    i = delta[0]
                    if not all(
                        re.fullmatch(r"[a-zA-Z_$][\w$]*", w) for w in [a[i], b[i]]
                    ):
                        continue
                    start = files[path].index(before) + len("".join(a[:i]))
                    pos = len(files[path][:start].encode("utf-16-le")) // 2
                    change = dict(
                        files=files.copy(), anchor=path, position=pos, newName=b[i]
                    )
            except (KeyError, IndexError, TypeError, ValueError):
                continue
    if change and sum(map(len, change["files"].values())) <= 160000:
        try:
            changed = rename(json.dumps(change))
            for k, v in changed["files"].items():
                if v != change["files"][k]:
                    yield 3, v
                    yield 3, json.dumps(v, ensure_ascii=False)[1:-1]
        except (ValueError, subprocess.SubprocessError, OSError):
            return
