"""Cheap dispatch before building any candidate. No ML dependencies at inference."""

import asyncio
import json
import re
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from router.bank import publish, texts, views
from router.compiler import Change, snapshot, variants

DEFAULT = Path(__file__).with_name("swe_policy.json")
ARMS = ("compiler", "substitute", "format")


@dataclass
class Context:
    messages: list
    change: Change | None
    features: dict
    available: list


def context(messages):
    recent = messages[-32:]
    user = next(
        (s for m in reversed(recent) if m.get("role") == "user" for s in texts(m)), ""
    )
    change = snapshot(recent, intent=user)
    instruction = user[:1200].lower()
    source = max(
        (
            s[-40000:]
            for m in recent
            if m.get("role") in ("tool", "user")
            for s in texts(m)
            if "\n" in s
        ),
        key=len,
        default="",
    )
    refs = receivers = 0
    available = []
    if change:
        other = "\n".join(s for p, s in change.files.items() if p != change.anchor)
        refs = len(change.pattern().findall(other))
        receivers = len(
            set(
                re.findall(
                    r"([\w$]+)\s*\.\s*" + re.escape(change.old) + r"(?![\w$])", other
                )
            )
        )
        if refs:
            available.extend(("compiler", "substitute"))
    if len(source) >= 24:
        available.append("format")
    flags = dict(
        full=r"\b(full|entire|all lines|complete|whole|every line|verbatim|entirety)\b|全文|完整|整份",
        explain=r"\b(briefly|explain|only the name|count|how many|summary|summarize|one (line|sentence|word)|which|why)\b|解释|简述|几处",
        serialize=r"\b(json|escaped|jsonl|stringify)\b|转义",
        write=r"\b(write|output|emit|return|print|rewrite|save|produce)\b|写入|输出",
        patch=r"\b(diff|patch|hunk|only the changed|edit tool)\b|补丁",
    )
    x = {k: int(bool(re.search(v, instruction))) for k, v in flags.items()}
    x.update(
        predicted=int(bool(change and change.predicted)),
        refs=refs,
        receivers=receivers,
        lines=source.count("\n"),
        chars=len(source),
        quotes=source.count('"'),
        has_change=int(bool(change)),
        after_tool=int(bool(recent) and recent[-1].get("role") == "tool"),
    )
    return Context(recent, change, x, available)


def estimate(tree, features):
    while isinstance(tree, list):
        name, cut, left, right = tree
        tree = left if features[name] <= cut else right
    return float(tree)


def decide(ctx, policy):
    scores = {"base": 0.0}
    for arm in ctx.available:
        if trees := policy.get("trees", {}).get(arm):
            scores[arm] = round(
                sum(estimate(t, ctx.features) for t in trees) / len(trees), 3
            )
    # The compiler tree predicts its additional benefit over plain substitution.
    margin = policy.get("margin_ms", 0)
    candidates = list(scores)
    if "compiler" in scores:
        if scores["compiler"] <= margin:
            candidates.remove("compiler")
        scores["compiler"] = round(scores["compiler"] + scores["substitute"], 3)
    best = max(candidates, key=scores.get)
    return (best if scores[best] > margin else "base"), scores


async def build(ctx, arm, worker, tok):
    change = ctx.change
    if arm == "compiler":
        result = await worker.run(change)

    def encode():
        if arm == "compiler":
            proposals = variants(change, result, 3)
        elif arm == "substitute":
            pattern = change.pattern()
            result2 = {p: pattern.sub(change.new, s) for p, s in change.files.items()}
            proposals = variants(change, result2, 2)
        else:
            proposals = [(k, s) for k, s in views(ctx.messages) if k == 2]
        return [
            (kind, tok.encode(s, add_special_tokens=False).ids) for kind, s in proposals
        ]

    return await asyncio.to_thread(encode)


@asynccontextmanager
async def dispatch(path, seq, body, tok, worker, policy, options):
    start = time.perf_counter()
    ctx = context(body["messages"])
    arm, scores = decide(ctx, policy)
    if control := options.get("force"):
        arm = control if control in ctx.available else "base"
    if "arm" in options:
        arm = options["arm"]
    if arm != "base" and arm not in ctx.available:
        raise ValueError("ineligible arm")
    sync, shadow = options.get("sync", False), options.get("shadow", False)
    info = dict(
        arm=arm,
        available=ctx.available,
        scores=scores,
        predicted=bool(ctx.change and ctx.change.predicted),
        shadow=shadow,
        sync=sync,
        bank_n=0,
        ready_ms=None,
    )
    if options.get("features"):
        info["features"] = ctx.features

    async def prepare():
        banks = await build(ctx, arm, worker, tok)
        if not shadow:
            info["bank_n"] = publish(path, "swe", seq, banks)
        info["ready_ms"] = round((time.perf_counter() - start) * 1000, 3)

    task = None
    if arm == "base":
        publish(path, "swe", seq, [])
    elif sync:
        await prepare()
    else:
        publish(path, "swe", seq, [], pending=not shadow)
        task = asyncio.create_task(prepare())
    try:
        yield info
    finally:
        if task:
            if not task.done():
                task.cancel()
            with suppress(asyncio.CancelledError):
                await task


def read_policy():
    if not DEFAULT.exists():
        return {}
    return json.loads(DEFAULT.read_text())
