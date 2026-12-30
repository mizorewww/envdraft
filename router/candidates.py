"""Build the Python, tool and retrieval candidates used by the Pi workload."""

import asyncio
import re
from contextlib import asynccontextmanager, suppress

from router import edits, retrieval, tools
from router.bank import publish, texts, views

# These wire IDs are shared with the native router. Preserve the unused slots.
SOURCES = (
    "none",
    "state",
    "format",
    "compiler",
    "patch",
    "python",
    "tool",
    "shell",
    "syntax",
    "retrieval",
    "trace",
    "substitute",
    "read",
)
SLOT = {s: i for i, s in enumerate(SOURCES)}
LIMIT = 12288


def state(body, recent, instruction):
    full = r"\b(full|entire|all lines|complete|whole|every line|verbatim|entirety)\b|全文|完整|整份"
    calls = [
        t.get("function", {}).get("name")
        for m in recent
        if m.get("role") == "assistant"
        for t in m.get("tool_calls") or []
        if isinstance(t, dict)
    ]
    last = (
        {"bash": 1, "read": 2, "write": 3, "edit": 4}.get(calls[-1], 5) if calls else 0
    )
    return [
        last,
        min(len(calls), 8),
        int(bool(body.get("tools"))),
        int(bool(re.search(full, instruction))),
    ]


def local(body, tok):
    pairs = tools.proposals(body) + retrieval.proposals(body) + edits.proposals(body)
    banks = []
    seen = set()
    for name, text in reversed(pairs):
        if not text or text in seen or len(banks) >= 80:
            continue
        seen.add(text)
        if name == "tool" and text.startswith("<tool_call>\n<function=read>"):
            name = "read"
        ids = tok.encode(text[:16000], add_special_tokens=False).ids
        if len(ids) >= 4:
            banks.append((SLOT[name], ids))
    return list(reversed(banks))


def pack(features, base, others):
    # Reserve a fair share for each available family. Never split a file if
    # another, shorter candidate fits. Slot 1 is state, not a lookup source.
    left = LIMIT - 4
    banks = [(1, features)]
    queues = {}
    for kind, ids in base + others:
        queues.setdefault(kind, []).append(ids)
    ranked = []
    while queues and len(ranked) < 96 and left >= 4:
        for k in list(queues):
            ids = queues[k].pop()
            if not queues[k]:
                del queues[k]
            if len(ids) <= left and len(ranked) < 96:
                ranked.append((k, ids))
                left -= len(ids)
    if not ranked:
        return []
    banks.extend(reversed(ranked))
    return banks


def candidates(body, tok):
    recent = body["messages"][-32:]
    user = next(
        (s for m in reversed(recent) if m.get("role") == "user" for s in texts(m)), ""
    )
    instruction = user[:1200].lower()
    primary = []
    # On Python files the v131 format branch fires for a serialization request
    # with a multiline source. No TypeScript worker is needed for these jobs.
    if re.search(r"\b(json|escaped|jsonl|stringify)\b|转义", instruction) and any(
        len(s) >= 24 and "\n" in s
        for m in recent
        if m.get("role") in ("tool", "user")
        for s in texts(m)
    ):
        primary = [
            (kind, tok.encode(text, add_special_tokens=False).ids)
            for kind, text in views(recent)
            if kind == SLOT["format"]
        ]
    return pack(state(body, recent, instruction), primary, local(body, tok))


@asynccontextmanager
async def dispatch(path, mode, seq, body, tok):
    """Start generation immediately. Publish the CPU candidates when ready."""
    if mode == "stock":
        publish(path, mode, seq, [])
        yield
        return
    publish(path, mode, seq, [], pending=True)

    async def prepare():
        try:
            banks = await asyncio.to_thread(candidates, body, tok)
        except (
            ValueError,
            TypeError,
            KeyError,
            RecursionError,
            OverflowError,
            IndexError,
        ):
            # A tool schema we cannot use should leave plain model decoding intact.
            banks = []
        # Publish on the event loop so a cancelled worker cannot overwrite a new bank.
        publish(path, mode, seq, banks)

    task = asyncio.create_task(prepare())
    try:
        yield
    finally:
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError):
            await task
