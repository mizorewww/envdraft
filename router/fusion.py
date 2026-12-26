"""Dispatch cheap, bounded CPU sources, then let the verifier pick at every step."""

import asyncio
import json
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from router import editlab, retrievelab, toolslab
from router.bank import FUSION_MODES, publish
from router.swe import build, context, decide

MODES = FUSION_MODES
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


def snapshot(filename):
    """Only the process owner may enable a bounded, explicit project view."""
    if not filename:
        return None
    path = Path(filename)
    if not path.is_file():
        raise ValueError("expected a JSON snapshot")
    with path.open("rb") as f:
        data = f.read(524289)
    if len(data) > 524288:
        raise ValueError("snapshot too large")
    value = json.loads(data)
    if (
        not isinstance(value, dict)
        or len(value) > 48
        or any(not isinstance(v, str) or len(v) > 16384 for v in value.values())
        or sum(map(len, value.values())) > 98304
    ):
        raise ValueError("invalid project snapshot")
    return value


def state(body, ctx):
    recent = ctx.messages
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
        ctx.features["full"],
    ]


def local(body, tok, combo, project=None, with_ast=False):
    pairs = []
    if combo in ("all", "tools"):
        pairs.extend(toolslab.proposals(body))
    if combo in ("all", "retrieve"):
        pairs.extend(retrievelab.proposals(body, project=project))
    if combo in ("all", "edits"):
        pairs.extend(editlab.proposals(body))
    if with_ast and combo in ("all", "edits"):
        from router import ast_candidates

        pairs.extend(ast_candidates.proposals(body))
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


async def candidates(
    body, tok, worker, policy, combo="all", project=None, with_ast=False
):
    ctx = context(body["messages"])
    arm, _ = decide(ctx, policy)
    primary = []
    if arm != "base" and combo in ("all", "swe"):
        primary = await build(ctx, arm, worker, tok)
        if arm == "substitute":
            primary = [(SLOT[arm], ids) for _, ids in primary]
    others = await asyncio.to_thread(local, body, tok, combo, project, with_ast)
    return pack(state(body, ctx), primary, others)


@asynccontextmanager
async def dispatch(
    path, mode, seq, body, tok, worker, policy, combo="all", project=None
):
    start = time.perf_counter()
    info = dict(arm=mode, bank_n=0, ready_ms=None, available=[], status="waiting")
    publish(path, mode, seq, [], pending=True)

    async def prepare():
        try:
            banks = await candidates(
                body, tok, worker, policy, combo, project, mode == "ast"
            )
            info["available"] = sorted({SOURCES[k] for k, _ in banks if k != 1})
            if mode == "shared":
                from router.shared_bank import publish_shared

                count = publish_shared(path, mode, seq, banks)
            else:
                count = publish(path, mode, seq, banks)
            info.update(status="ready", bank_n=count)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RecursionError,
            OverflowError,
            IndexError,
        ) as error:
            # Do not send project text or worker details to the client.
            info.update(status=type(error).__name__)
            publish(path, mode, seq, [])
        info["ready_ms"] = round((time.perf_counter() - start) * 1000, 3)

    task = asyncio.create_task(prepare())
    try:
        yield info
    finally:
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError):
            await task
