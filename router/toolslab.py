"""Qwen4 tool-call continuations from advertised Pi schemas and visible history.

These are text for speculative verification only. No filesystem lookups,
environment expansion, parsing of command output as instructions or execution.
"""

import json
import posixpath
import re

END = "<|im_end|>"
CLOSE = "\n</parameter>\n</function>\n</tool_call>"
KNOWN = {
    "read": ("path",),
    "edit": ("path", "edits"),
    "write": ("path", "content"),
    "bash": ("command",),
}
FILE = re.compile(
    r"(?<![\w./-])(?:[\w.-]+/|/){0,8}[\w.-]{1,90}\.[A-Za-z0-9]{1,10}(?![\w/-]|\.\w)"
)
# Only literal commands explicitly requested by the user. Arguments end at
# punctuation; we don't interpret shell metacharacters or perform expansion.
RUN = re.compile(
    r"(?<![\w./-])(?:python(?:3(?:\.\d+)?)?|pytest|node|cargo|go|npm|pnpm|make|uv|bun|ruby|bash)"
    r"(?:[ \t]+[-./\w]+){1,4}"
)
NAME = re.compile(r"[-./\w]+")
MODIFY = re.compile(
    r"\b(fix|change|modify|implement|update|refactor|rename|replace|add|write)\b|修改|重命名|修复",
    re.IGNORECASE,
)


def _schema(tools):
    valid = set()
    for tool in tools[:24] if isinstance(tools, list) else ():
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        f = tool.get("function")
        if not isinstance(f, dict) or not isinstance(f.get("name"), str):
            continue
        name = f["name"]
        params = f.get("parameters")
        if name not in KNOWN or not isinstance(params, dict):
            continue
        props = params.get("properties")
        required = params.get("required", [])
        if (
            isinstance(props, dict)
            and isinstance(required, list)
            and all(k in props for k in KNOWN[name])
            and all(k in KNOWN[name] for k in required)
        ):
            valid.add(name)
    return valid


def _text(m):
    c = m.get("content")
    if isinstance(c, str):
        return c[-4096:]
    if isinstance(c, list):
        return "\n".join(
            p["text"][-1024:]
            for p in c[-4:]
            if isinstance(p, dict) and isinstance(p.get("text"), str)
        )
    return ""


def _start(name):
    return f"<tool_call>\n<function={name}>\n<parameter={KNOWN[name][0]}>\n"


def _tail(name):
    return f"\n</parameter>\n<parameter={KNOWN[name][1]}>\n"


def _commands(user, cwd, history):
    """Use actual shell arguments and literal user-mentioned commands only."""
    seen = [
        cmd
        for cmd in history
        if 0 < len(cmd) <= 384 and not any(x in cmd for x in ("\n", "<", ">"))
    ]
    for match in RUN.finditer(user):
        words = match[0].split()
        for i, w in enumerate(words[1:], 1):
            if w.lower() in (
                "and",
                "then",
                "to",
                "or",
                "in",
                "on",
                "with",
                "if",
                "for",
            ):
                words = words[:i]
                break
        if len(words) > 1:
            command = " ".join(words).rstrip(".")
            if len(command) <= 240:
                seen.append(command)
                if cwd:
                    seen.append(f"cd {cwd} && {command}")
    # Prefer the explicit request over stale shell commands on equal suffixes.
    return list(dict.fromkeys(reversed(seen)))[:4][::-1]


def _closing_stack(fragment):
    """Close a visible, bounded unmatched delimiter prefix, ignoring quotes."""
    close = {"(": ")", "[": "]", "{": "}"}
    stack = []
    quote = None
    escaped = False
    for c in fragment[:512]:
        if escaped:
            escaped = False
        elif c == "\\":
            escaped = True
        elif quote:
            if c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c in close:
            stack.append(close[c])
        elif c in ")]}" and (not stack or stack.pop() != c):
            return ""
    return (quote or "") + "".join(reversed(stack[-8:]))


def proposals(body: dict) -> list[tuple[str, str]]:
    tools = _schema(body.get("tools"))
    choice = body.get("tool_choice")
    if choice == "none":
        return []
    if isinstance(choice, dict):
        forced = choice.get("function")
        if not isinstance(forced, dict) or not isinstance(forced.get("name"), str):
            return []
        tools.intersection_update([forced["name"]])
    messages = body.get("messages")
    if not tools or not isinstance(messages, list) or not messages:
        return []
    recent = [m for m in messages[-24:] if isinstance(m, dict)]
    user = next((_text(m) for m in reversed(recent) if m.get("role") == "user"), "")
    systems = [
        _text(m)
        for m in messages[:2]
        if isinstance(m, dict) and m.get("role") == "system"
    ]
    match = re.search(r"<cwd>\s*(/[-./\w]{1,220})\s*</cwd>", "\n".join(systems))
    cwd = match[1] if match else ""
    paths = []

    observed = set()

    def add(path, confirmed=False):
        if isinstance(path, str) and len(path) <= 240 and NAME.fullmatch(path):
            resolved = posixpath.normpath(posixpath.join(cwd, path))
            if confirmed:
                observed.add(resolved)
            if resolved not in paths:
                paths.append(resolved)

    for m in FILE.finditer(user):
        add(m[0])
        if len(paths) >= 4:
            break
    commands = []
    last = ""
    for m in recent:
        calls = m.get("tool_calls")
        if m.get("role") != "assistant" or not isinstance(calls, list):
            continue
        for t in calls[-4:]:
            try:
                f = t["function"]
                raw = f["arguments"]
                if not isinstance(raw, str) or len(raw) > 32768:
                    continue
                args = json.loads(raw)
                op = f["name"]
                if not isinstance(args, dict) or op not in tools:
                    continue
                last = op
                if op == "bash" and isinstance(args.get("command"), str):
                    commands.append(args["command"])
                else:
                    add(args.get("path"), True)
            except (KeyError, TypeError, ValueError, RecursionError):
                continue
    paths.sort(key=lambda path: path not in observed)
    paths = paths[:2] + paths[-1:] if len(paths) > 3 else paths
    candidates = []
    # Match the real tokenizer's newline and XML delimiters at the call end.
    candidates.append(("syntax", CLOSE + END))
    if "edit" in tools:
        candidates.append(("syntax", '"}]' + CLOSE + END))
    for line in user.splitlines()[-3:]:
        if line and line.endswith(("(", "[", "{")) and (suffix := _closing_stack(line)):
            candidates.append(("syntax", line[-64:] + suffix + CLOSE + END))
    if "bash" in tools:
        commands = _commands(user, cwd, commands[-2:])
        if not commands:
            candidates.append(("shell", _start("bash")))
        for cmd in commands:
            candidates.append(("shell", _start("bash") + cmd + CLOSE + END))
    if "read" in tools:
        reads = [_start("read") + p + CLOSE for p in paths[:3]]
        if not reads:
            candidates.append(("tool", _start("read")))
        candidates.extend(("tool", s + END) for s in reversed(reads))
        if len(reads) > 1 and body.get("parallel_tool_calls") is not False:
            candidates.append(("tool", reads[0] + reads[1] + END))
    if MODIFY.search(user) or last in ("edit", "write"):
        for name in ("edit", "write"):
            if name not in tools:
                continue
            for path in reversed(paths[:2]):
                header = _start(name) + path + _tail(name)
                if name == "edit":
                    header += '[{"oldText": "'
                candidates.append(("tool", header))
    # Last equal-length match wins. Preserve alternative paths, with the
    # observed project files and likely next operation at the end.
    recent_tool = next(
        (_text(m) for m in reversed(recent) if m.get("role") == "tool"), ""
    )
    failed = bool(re.search(r"Traceback|Error:|FAILED|exit code [1-9]", recent_tool))
    if last in ("write", "edit", "read") and "bash" in tools:
        preferred = "bash"
    elif last == "bash" and failed and "write" in tools:
        preferred = "write"
    else:
        preferred = "read"
    prefix = _start(preferred)
    return sorted(
        dict.fromkeys(candidates), key=lambda pair: pair[1].startswith(prefix)
    )
