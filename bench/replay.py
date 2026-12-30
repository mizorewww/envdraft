"""Replay Pi's second extract request in both orders. Never run a returned tool."""

import argparse
import asyncio
import hashlib
import json
import math
import secrets
from pathlib import Path

from aiohttp import ClientSession

from bench.commit_jobs import jobs
from bench.engine import LOCAL, serve
from bench.smoke import warmup
from router.gateway import ENDPOINT, ENGINE

INPUT_SHA256 = "7460e2ac37d6df75e68bf147c745b9af06d2b149a651df16158abc5eca98a0df"


def request():
    pi = json.loads(Path(__file__).with_name("replay").joinpath("pi.json").read_text())
    files, prompt, _ = dict(jobs())["extract"]
    call_id = "call_" + "0" * 32 + "_0"
    read = {
        "id": call_id,
        "type": "function",
        "function": {"name": "read", "arguments": '{"path":"/tmp/project/rollout.py"}'},
    }
    body = {
        "model": "qwen4",
        "messages": [
            {"role": "system", "content": pi["system"]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
            {"role": "assistant", "content": None, "tool_calls": [read]},
            {"role": "tool", "content": files["rollout.py"], "tool_call_id": call_id},
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
        "store": False,
        "max_completion_tokens": 4096,
        "tools": pi["tools"],
        "temperature": 0,
    }
    encoded = json.dumps(body, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != INPUT_SHA256:
        raise ValueError("The public extract-2 request changed")
    return body


async def read_stream(lines):
    metadata = {}
    text = reasoning = arguments = ""
    names = []
    finish = None
    async for raw in lines:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise ValueError("Splash reported a streaming error")
        for key in ("usage", "metrics", "timings"):
            if event.get(key):
                metadata[key] = event[key]
        for part in event.get("choices", []):
            finish = part.get("finish_reason") or finish
            delta = part.get("delta") or {}
            text += delta.get("content") or ""
            reasoning += delta.get("reasoning_content") or ""
            for call in delta.get("tool_calls") or []:
                if call.get("index", 0) != 0:
                    raise ValueError("Expected just one edit call")
                fn = call.get("function") or {}
                if fn.get("name"):
                    names.append(fn["name"])
                arguments += fn.get("arguments") or ""
    else:
        raise ValueError("Truncated stream")
    if (
        finish != "tool_calls"
        or names != ["edit"]
        or not json.loads(arguments).get("edits")
    ):
        raise ValueError("Expected a completed edit call")
    t, usage = metadata["timings"], metadata["usage"]
    if t["cache_n"] or t["prompt_n"] != 3827 or usage["prompt_tokens"] != 3827:
        raise ValueError("Expected 3,827 cold input tokens")
    net = metadata["metrics"]["decode"]["tokens"]
    if not (
        0 < net == t["predicted_n"] - 1 == usage["completion_tokens"] - 1
        and t["predicted_ms"] > 0
        and math.isclose(
            1000 * net / t["predicted_ms"], t["predicted_per_second"], rel_tol=0.001
        )
    ):
        raise ValueError("Inconsistent decode count or time")
    return t, (reasoning, text, arguments)


async def replay(body, label, tag):
    stock = label == "stock"
    engine = LOCAL / ("splash-stock" if stock else "splash")
    base = ENGINE if stock else ENDPOINT.removesuffix("/v1") + f"/toolwide/{tag}"
    async with serve(engine, measure=True, stock=stock) as (_, turns):
        await warmup(stock=stock)
        async with (
            ClientSession() as client,
            client.post(
                base + "/v1/chat/completions", json={**body, "cache_salt": tag}
            ) as response,
        ):
            response.raise_for_status()
            timing, output = await read_stream(response.content)
        if turns:
            [record] = await turns(tag)
            if record["timings"] != timing:
                raise ValueError("Gateway and Splash timings disagree")
    n, ms = timing["predicted_n"] - 1, timing["predicted_ms"]
    print(
        f"{label}  {timing['prompt_n']} input  {n} decoded  {ms:.3f} ms  {1000 * n / ms:.2f} tok/s",
        flush=True,
    )
    return label, n, ms, output


def compare(rows):
    _, count, _, first = rows[0]
    for label, n, _, output in rows[1:]:
        if n != count:
            raise ValueError(f"{label} decoded {n} tokens vs {count} in the first run")
        for key, a, b in zip(
            ("reasoning", "text", "edit arguments"), first, output, strict=True
        ):
            if a != b:
                offset = next(
                    (i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                    min(len(a), len(b)),
                )
                raise ValueError(
                    f"{label} differs from the first run in {key} at character {offset}"
                )
    rates = []
    for arm in ("stock", "v131"):
        times = [ms for label, _, ms, _ in rows if label == arm]
        rates.append(1000 * count * len(times) / sum(times))
    return rates


async def main():
    body, rows = request(), []
    for order in (("stock", "v131"), ("v131", "stock")):
        tag = secrets.token_hex(16)
        for label in order:
            rows.append(await replay(body, label, tag))
    stock, patched = compare(rows)
    print(
        f"Four matching outputs. Pooled stock {stock:.2f} tok/s, v131 {patched:.2f} tok/s, {patched / stock:.2f}x."
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        asyncio.run(main())
    except (ValueError, KeyError) as error:
        raise SystemExit(f"Comparison failed. {error}") from None
