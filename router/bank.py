"""Build views *only* from messages already delivered to this request."""

import json
import os
import re
import struct
from pathlib import Path

MODES = dict(
    stock=0,
    ar=1,
    longer=2,
    learned=3,
    neural=4,
    width=5,
    length32=6,
    fast=8,
    guarded=9,
    hybrid=10,
    tree=11,
    heavy=12,
    light=13,
    tiers=14,
    widthheavy=15,
    direct=16,
    directwide=17,
    sustain=18,
    reuse=19,
    swe=20,
    fusion=21,
    pool=22,
    static=23,
    tail=24,
    shared=25,
    stack=26,
    turbo=27,
    fusionfast=28,
    toolwide=29,
    budget=30,
    segments=31,
    ast=32,
)
FUSION_MODES = frozenset(
    {
        "fusion",
        "pool",
        "static",
        "tail",
        "shared",
        "stack",
        "fusionfast",
        "toolwide",
        "budget",
        "segments",
        "ast",
    }
)
BANK_MODES = FUSION_MODES | {"swe"}


def texts(m):
    c = m.get("content")
    if isinstance(c, str):
        yield c
    if isinstance(c, list):
        for part in c:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                yield part["text"]
    for tool in m.get("tool_calls") or []:
        try:
            args = json.loads(tool["function"]["arguments"])
        except (KeyError, ValueError, TypeError):
            continue
        if isinstance(args, dict):
            for k in ("command", "content", "oldText", "newText", "text"):
                if isinstance(args.get(k), str):
                    yield args[k]


def views(messages):
    # Recent observations last. Literal content first, alternate representations second.
    v = {}
    budget = 55000
    for m in reversed(messages[-24:]):
        if m.get("role") not in ("assistant", "tool", "user"):
            continue
        for raw in texts(m):
            raw = raw[-budget:]
            if len(raw) < 24 or "\n" not in raw:
                continue
            budget -= len(raw)
            options = [(1, raw), (2, json.dumps(raw, ensure_ascii=False)[1:-1])]
            if "\n    " in raw:
                options.append((2, raw.replace("\n    ", "\n")))
            if "<<" in raw:
                for doc in re.finditer(
                    r"""<<\s*['"]?(\w+)['"]?[^\n]*\n(.*?)^\1[ \t]*$""", raw, re.M | re.S
                ):
                    options.append((1, doc[2]))
            for kind, s in options:
                if s and s not in v:
                    v[s] = kind
            if budget <= 0:
                break
        if budget <= 0:
            break
    return [(v[s], s) for s in reversed(v)]


def publish(path, mode, seq, banks, *, pending=False):
    if pending and (mode not in BANK_MODES or banks):
        raise ValueError("only a pending SWE request can defer its bank")
    total = 0
    chunks = []
    for kind, ids in reversed(banks):
        ids = ids[-(65536 - total) :]
        if len(ids) < 4:
            continue
        chunks.append(
            struct.pack("<II", kind, len(ids)) + struct.pack(f"<{len(ids)}I", *ids)
        )
        total += len(ids)
        if total >= 65536 or len(chunks) >= 128:
            break
    tmp = Path(path).with_suffix(".new")
    tmp.write_bytes(
        struct.pack(
            "<IIII",
            0x454E5631,
            seq,
            MODES[mode],
            0xFFFFFFFF if pending else len(chunks),
        )
        + b"".join(reversed(chunks))
    )
    os.replace(tmp, path)
    return total
