"""Measure a single draft pass with a shorter, selected key/value ring."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.prose import targets
from tuning.block_kv import sequences
from tuning.block_rank import disjoint
from tuning.data import normalize
from tuning.export import digest
from tuning.joint import warm_start
from tuning.network import Network
from tuning.prefix import replay_hidden
from tuning.rotary_view import packed, relocate
from tuning.view_mix import summarize


def compress(valid, scores, end, width, count, *, archive=False):
    """Use whole 4-token blocks followed by an unmodified recent suffix."""
    if len(valid) != end or len(scores) != end // 4 or not valid[-2047:].all():
        raise ValueError("invalid input ring")
    tail = width - 1 - count * 4
    if not 8 <= width <= 2048 or tail <= 0 or count <= 0:
        raise ValueError("invalid compressed window")
    first = 0 if archive else (end - 2047 + 3) // 4
    stop = (end - tail) // 4
    blocks = np.arange(first, stop)
    candidates = blocks[valid[4 * first : 4 * stop].reshape(-1, 4).all(1)]
    if len(candidates) < count:
        raise ValueError("insufficient complete blocks")
    order = np.argsort(-scores[candidates], kind="stable")[:count]
    ids = (4 * np.sort(candidates[order])[:, None] + np.arange(4)).ravel()
    return np.r_[ids, np.arange(end - tail, end)]


def views(valid, scores, end, random):
    res = {"full": packed(valid, scores, end)}
    for w in (512, 1024):
        res[f"recent{w}"] = np.arange(end - w + 1, end)
        for s, numbers, is_old in [
            ("ring", [w // 8, w * 3 // 16], False),
            ("archive", [w * 3 // 16], True),
        ]:
            for count in numbers:
                res[f"{s}{w}_{count}"] = compress(
                    valid, scores, end, w, count, archive=is_old
                )
        res[f"random{w}"] = compress(valid, random, end, w, w * 3 // 16)
    return res


def allocations(valid, scores, end, random):
    """Keep 2,047 KV positions, varying only the retrieved/recent split."""
    return {
        f"blocks{count}": packed(valid, scores, end, count)
        for count in (383, 127, 255, 319, 447, 479, 503)
    }


def evaluate(folder, split, deny, model, w, *, select=views, include_prefix=False):
    result = defaultdict(list)
    for cache, rows in sequences(
        folder,
        split,
        deny,
        np.random.default_rng(318),
        views=select,
        include_prefix=include_prefix,
    ):
        tape = mx.array(cache).view(mx.bfloat16)
        for start in range(0, len(rows), 32):
            steps, blocks, ends, choices = zip(*rows[start : start + 32], strict=True)
            x = mx.array(np.stack(blocks)).view(mx.bfloat16)
            pos = mx.array(ends)[:, None] + mx.arange(8)
            anchors = mx.array([int(s.tokens[0]) for s in steps])
            gold = targets(steps)
            for name in choices[0]:
                indices = np.stack([v[name] for v in choices]).astype("i")
                width = 1 + indices.shape[1]
                delta = (
                    np.asarray(ends)[:, None]
                    + np.arange(1 - width, 0)[None, :]
                    - indices
                )
                if np.any(delta < 0) or not (np.diff(indices, axis=-1) > 0).all():
                    raise ValueError("non-causal indices")
                kv = tape[mx.array(indices)]
                if np.any(delta):
                    kv = relocate(kv, mx.array(delta.astype("i")))
                z = normalize(
                    model.forward((x, kv, pos), w, window=width)[:, 1:],
                    w["norm.weight"],
                )
                result[name].extend(replay_hidden(z, anchors, gold, model))
        print(split, len(result["recent"]), flush=True)
    original = np.asarray(result["recent"])
    totals = {k: summarize(original, np.asarray(v)) for k, v in result.items()}
    print(split, {k: v["kept"] for k, v in totals.items()}, flush=True)
    return {"n": len(original), "totals": totals}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--allocation", action="store_true")
    for key in ["train", "held", "source", "adapter", "out"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    deny = disjoint([a.train], a.held, a.source)
    model = Network(64, 318)
    w = model.weights(warm_start(a.adapter, model, {"rank": 64}))
    mx.eval(w)
    select = allocations if a.allocation else views
    prefix = "blocks" if a.allocation else "ring"
    tr = evaluate(a.train, "train", set(), model, w, select=select)
    best = max(
        (k for k in tr["totals"] if k.startswith(prefix)),
        key=lambda k: tr["totals"][k]["kept"],
    )
    held = evaluate(a.held, "dev", deny, model, w, select=select)
    with a.out.open("x") as f:
        print(
            json.dumps(
                {
                    "adapter": digest(a.adapter),
                    "training": tr,
                    "allocation" if a.allocation else "ring": best,
                    "held": held,
                },
                indent=2,
            ),
            file=f,
        )
