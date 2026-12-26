"""Bounded retrieval over supplied repository text and successful Pi observations.

No filesystem access. The optional project is a caller-authorized in-memory
mapping independent of the model request. The process cache retains only
fragment offsets and term fingerprints. Text always comes from this call.
"""

from __future__ import annotations

import json
import posixpath
import re
from collections import OrderedDict
from collections.abc import Mapping
from hashlib import blake2s
from itertools import islice
from threading import Lock

from router.bank import texts

MAX_FILE = 16384
MAX_INPUT = 98304
MAX_OUTPUT = 8192
WORDS = re.compile(r"[a-zA-Z_]\w{2,}")
BOUNDARY = re.compile(
    r"(?m)^(?:(?:export|async|public) )*(?:def|class|function|interface|struct|fn) "
)
ERROR = re.compile(
    r"(?i)^(?:error\b|enoent|failed\b|permission denied)|\[showing lines|output truncated"
)
EDIT = re.compile(r"(?i)^(?:successfully (?:replaced|edited)|edited )")
WRITE = re.compile(r"(?i)^(?:successfully wrote|wrote )")


def _terms(text):
    # Hash collisions can affect ranking only, never supply a candidate.
    return frozenset(hash(m[0].lower()) for m in islice(WORDS.finditer(text), 256))


class TraceCache:
    """Thread-safe LRU of source-independent offsets keyed by content revision."""

    def __init__(self, capacity=128):
        self.capacity = max(0, min(256, capacity))
        self._items = OrderedDict()
        self._lock = Lock()

    def index(self, text):
        key = blake2s(text.encode("utf-8", "surrogatepass"), digest_size=16).digest()
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        starts = [0] + [
            m.start() for m in islice(BOUNDARY.finditer(text), 24) if m.start()
        ]
        result = tuple(
            (a, b, _terms(text[a:b])) for a, b in zip(starts, starts[1:] + [len(text)])
        )
        with self._lock:
            self._items[key] = result
            if len(self._items) > self.capacity:
                self._items.popitem(last=False)
        return result


_CACHE = TraceCache()


def _path(value):
    if not isinstance(value, str) or len(value) > 512 or ".." in value.split("/"):
        return
    if re.fullmatch(r"[\w./@+ -]+\.[\w]+", value):
        return posixpath.normpath(value)


def _apply(text, args):
    changes = args.get("edits", [args])
    if not isinstance(changes, list) or len(changes) > 8:
        return
    for c in changes:
        if not isinstance(c, dict):
            return
        old, new = c.get("oldText"), c.get("newText")
        if (
            not isinstance(old, str)
            or not old
            or not isinstance(new, str)
            or text.count(old) != 1
        ):
            return
        text = text.replace(old, new)
        if len(text) > MAX_FILE:
            return
    return text


def _observed(messages, project):
    files = {}
    remaining = MAX_INPUT
    if isinstance(project, Mapping):
        for k, v in islice(project.items(), 48):
            path = _path(k)
            if path and isinstance(v, str) and 0 < len(v) <= min(MAX_FILE, remaining):
                files[path] = (v, "retrieval")
                remaining -= len(v)
    calls = {}
    for m in messages:
        if m.get("role") == "assistant":
            batch = m.get("tool_calls")
            if not isinstance(batch, list):
                continue
            for t in batch[:16]:
                try:
                    f = t["function"]
                    op = f["name"]
                    if op not in ("read", "write", "edit", "bash"):
                        continue
                    raw = f["arguments"]
                    if not isinstance(raw, str) or len(raw) > 65536:
                        continue
                    a = json.loads(raw)
                    if isinstance(a, dict) and isinstance(t["id"], str):
                        calls[t["id"]] = op, a
                except (ValueError, TypeError, KeyError, RecursionError):
                    continue
        elif m.get("role") == "tool":
            uid = m.get("tool_call_id")
            if not isinstance(uid, str) or uid not in calls:
                continue
            op, a = calls.pop(uid)
            result = m.get("content")
            if op == "bash":
                # Only an observed Python diagnostic from a test invocation
                # can reuse a historical snippet. Never infer shell success
                # or add files named in shell output.
                command = a.get("command")
                diagnostic = (
                    isinstance(result, str)
                    and "Traceback (most recent call last)" in result[:6000]
                    and isinstance(command, str)
                    and re.fullmatch(
                        r"(?:cd [\w./-]+ && )?python(?:3)? [\w./-]+\.py", command
                    )
                )
                files = (
                    {p: (v, "trace") for p, (v, _) in files.items()}
                    if diagnostic
                    else {}
                )
                continue
            path = _path(a.get("path"))
            if not path:
                continue
            prior = files.pop(path, (None, None))[0]
            if not isinstance(result, str) or ERROR.search(result[:MAX_FILE]):
                continue
            text = None
            if op == "read" and "offset" not in a and "limit" not in a:
                text = result
            elif op == "write" and WRITE.match(result):
                text = a.get("content")
            elif op == "edit" and prior and EDIT.match(result):
                text = _apply(prior, a)
            if isinstance(text, str) and 0 < len(text) <= min(remaining, MAX_FILE):
                files[path] = (text, "retrieval" if op == "read" else "trace")
                remaining -= len(text)
    for op, a in calls.values():
        if op == "bash":
            return {}
        if op in ("edit", "write", "read"):
            files.pop(_path(a.get("path")), None)
    return files


def _wire(name, path, param, value):
    return (
        f"<tool_call>\n<function={name}>\n<parameter=path>\n{path}\n"
        f"</parameter>\n<parameter={param}>\n{value}\n</parameter>\n"
        "</function>\n</tool_call>"
    )


def proposals(
    body: dict, *, project: Mapping[str, str] | None = None, cache: TraceCache = _CACHE
) -> list[tuple[str, str]]:
    """Rank relevant snippets. Neither a future answer nor a project path is accepted."""
    messages = body.get("messages") or []
    if not messages or not isinstance(messages, list):
        return []
    recent = [m for m in messages[-32:] if isinstance(m, dict)]
    user = next(
        (
            s[:3000]
            for m in reversed(recent)
            if m.get("role") == "user"
            for s in texts(m)
        ),
        "",
    )
    if not user:
        return []
    files = _observed(recent, project)
    if not files:
        return []
    feedback = recent[-1].get("content") if recent[-1].get("role") == "tool" else ""
    feedback = feedback[:4000] if isinstance(feedback, str) else ""
    query = _terms(user)
    signal = _terms(feedback)
    tools = {
        t["function"]["name"]
        for t in body.get("tools") or []
        if isinstance(t, dict)
        and isinstance(t.get("function"), dict)
        and isinstance(t["function"].get("name"), str)
    }
    ranked = []
    blocked = set(
        re.findall(
            r"\b(?:leave|preserve|do not change)\s+([\w./@+-]+)", user, re.IGNORECASE
        )
    )
    for path, (source, kind) in files.items():
        filename = posixpath.basename(path)
        path_weight = 6 * (filename in user) + 4 * (filename in feedback)
        if filename in blocked or path in blocked:
            continue
        for start, end, words in cache.index(source):
            score = path_weight + 2 * len(query & words) + len(signal & words)
            if score and (path_weight or query & words):
                ranked.append((score, path, kind, start, end))
    result = []
    left = MAX_OUTPUT
    for _, path, kind, start, end in sorted(ranked, reverse=True)[:2]:
        src = files[path][0]
        block = src[start:end][:2400].rstrip("\n")
        if len(block) < 16:
            continue
        candidates = []
        if "write" in tools and start == 0 and len(src) <= 2800:
            candidates.append(_wire("write", path, "content", src.rstrip("\n")))
        if "edit" in tools:
            # Only the existing snippet and the transition to newText are
            # known, so stop at the beginning of the replacement.
            edits = (
                '[{"oldText": '
                + json.dumps(block, ensure_ascii=False)
                + ', "newText": "'
            )
            prefix = _wire("edit", path, "edits", "").split("<parameter=edits>")[0]
            candidates.append(prefix + "<parameter=edits>\n" + edits)
        # Project snippets or snippets framed as answer code provide different
        # boundaries from the plain code in the original message.
        if not tools or project:
            candidates.append(f"\n{block}\n")
        for s in candidates:
            if len(s) <= left and (kind, s) not in result:
                result.append((kind, s))
                left -= len(s)
    return result
