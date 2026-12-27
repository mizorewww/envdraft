"""Causal continuations for the current Pi edit, write or heredoc."""

import json
import re
from bisect import bisect_left
from collections import defaultdict

from router.editlab import _files

FIELD = re.compile(r'[\{,]\s*"(oldText|newText)"\s*:\s*"')
PATH = re.compile(r"<parameter=path>\n?([^\n<]+)\n?</parameter>")
HERE = re.compile(r"""<<-?\s*['"]?([a-zA-Z_]\w*)['"]?[^\n]*\n""")
CLOSE = re.compile(r'(?<!\\)(?:\\\\)*"')


def active(text):
    """Return the observed source, emitted prefix and serialization style."""
    if "<parameter=edits>" in text:
        value = text.rsplit("<parameter=edits>", 1)[1]
        if "</parameter>" in value:
            return
        old = None
        pos = 0
        while (key := FIELD.search(value, pos)) is not None:
            if key.group(0)[0] == "{":
                old = None
            stop = CLOSE.search(value, key.end())
            if stop is None:
                return old if key[1] == "newText" else None, value[key.end() :], True
            if key[1] == "oldText":
                old = value[key.end() : stop.end() - 1]
            pos = stop.end()
    elif "<parameter=content>" in text:
        value = text.rsplit("<parameter=content>", 1)[1].removeprefix("\n")
        if "</parameter>" not in value:
            return None, value, False
    elif "<parameter=command>" in text:
        value = text.rsplit("<parameter=command>", 1)[1]
        tags = list(HERE.finditer(value))
        if tags and "</parameter>" not in value:
            tag = tags[-1]
            body = value[tag.end() :]
            if tag[1] not in body.splitlines():
                return None, body, False


def lines(text, escaped):
    if escaped:
        # Raw JSON strings may also contain an escaped backslash then 'n'.
        return re.split(r"(?<!\\)\\n", text)
    return text.split("\n")


class Cursor:
    def __init__(self, source, escaped):
        self.escaped = escaped
        self.source = lines(source, escaped)
        self.index = defaultdict(list)
        for i, line in enumerate(self.source):
            if line.strip():
                self.index[line.strip()].append(i)

    def suggest(self, emitted, related):
        *prior, tail = lines(emitted, self.escaped)
        if len(tail) > 128:
            return
        cursor = 0
        support = 0
        for line in prior:
            stripped = line.strip()
            matches = self.index.get(stripped, ())
            index = bisect_left(matches, cursor)
            if index < len(matches) and (
                len(stripped) >= 4 or matches[index] == cursor
            ):
                cursor = matches[index] + 1
                support += 1
        if not related and not support and len(tail.strip()) < 8:
            return
        targets = [cursor, cursor + 1]
        if len(tail.strip()) >= 4:
            targets.extend(
                i for i, line in enumerate(self.source) if line.startswith(tail)
            )
        sep = r"\n" if self.escaped else "\n"
        for i in dict.fromkeys(targets):
            if i >= len(self.source):
                continue
            for indent in ("", "    "):
                if indent and not (prior and prior[-1].rstrip().endswith((":", "{"))):
                    continue
                first = indent + self.source[i]
                if not first.startswith(tail):
                    continue
                seq = sep.join(
                    [(indent + s if s else "") for s in self.source[i : i + 12]]
                )
                if len(seq) > len(tail):
                    yield support, int(i == cursor), seq[len(tail) :][:280]


class Rejoin:
    """Read only acknowledged observations and this request's accepted prefix."""

    def __init__(self, messages):
        self.files = _files(messages)
        self.seen = {}
        for msg in messages:
            for call in msg.get("tool_calls") or ():
                fn = call.get("function") or {}
                if fn.get("name") != "bash":
                    continue
                try:
                    cmd = json.loads(fn["arguments"])["command"]
                except (KeyError, TypeError, ValueError):
                    continue
                if isinstance(cmd, str):
                    for match in HERE.finditer(cmd):
                        body = cmd[match.end() :].splitlines()
                        if match[1] in body:
                            text = "\n".join(body[: body.index(match[1])])
                            if 0 < len(text) <= 12000:
                                self.seen[text] = None
        self.scripts = list(self.seen)[-4:]
        self.index = {}

    def suggestions(self, text):
        field = active(text)
        if not field:
            return []
        old, emitted, escaped = field
        m = PATH.search(text)
        sources = []
        if old:
            sources.append((old, True))
        if m and m[1] in self.files:
            raw = self.files[m[1]]
            sources.append(
                (json.dumps(raw, ensure_ascii=False)[1:-1] if escaped else raw, True)
            )
        if "<parameter=command>" in text:
            sources.extend((s, False) for s in reversed(self.scripts))
            sources.extend((s, False) for s in self.files.values())
        options = []
        for source, related in sources:
            key = source, escaped
            if key not in self.index:
                self.index[key] = Cursor(source, escaped)
            options.extend(self.index[key].suggest(emitted, related))
        return [
            seq
            for _, _, seq in sorted(options, key=lambda item: item[:2], reverse=True)
        ]

    def propose(self, tok, prefix, chain):
        """Retokenize the boundary. Never replace or reinterpret the anchor."""
        done = set()
        text = tok.decode(prefix, skip_special_tokens=False)
        left = prefix[-8:]
        raw = tok.decode(left, skip_special_tokens=False)
        for tail in self.suggestions(text):
            ids = tok.encode(raw + tail, add_special_tokens=False).ids
            if ids[: len(left)] != left:
                continue
            path = tuple(ids[len(left) : len(left) + 15])
            if (
                len(path) < 3
                or path[:7] in done
                or tuple(chain[: min(len(path), 7)]) == path[:7]
            ):
                continue
            done.add(path[:7])
            yield path
            if len(done) == 3:
                break
