"""Retrieve committed labels by cosine similarity to earlier draft states."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from tuning.prefix import keep
from tuning.session_head import data, samples, visited


def normalize(z):
    z = z.astype(np.float32)
    return (z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-6)).astype(
        np.float16
    )


def contexts(prompt, anchor):
    # Only the four words up to the current anchor. Never inspect the true
    # parents of a query mask, including those of d>1.
    stream = np.r_[np.full(3, -1), prompt, anchor].astype("<i4")
    return (
        np.lib.stride_tricks.sliding_window_view(stream, 4)[-len(anchor) :]
        .copy()
        .view("V16")
        .reshape(-1)
    )


def interpolate(p, ids, candidates, cosine):
    # Keep unavailable neighbor mass on the frozen distribution.
    peak = cosine.max(-1, keepdims=True)
    mass = 0.25 * np.clip((peak - 0.75) / 0.20, 0, 1)
    weights = np.exp((cosine - peak) / 0.05)
    weights *= mass / weights.sum(-1, keepdims=True)
    votes = ((candidates[..., None] == ids[..., None, :]) * weights[..., None]).sum(-2)
    return p * (1 - votes.sum(-1, keepdims=True)[..., None]) + votes[
        ..., None, :
    ], mass[..., 0]


def search(z, context, memory, ids, prob, labels, exclude=False):
    if not memory:
        return keep(ids, prob, labels), 0, 0
    ref, y, keys = (
        np.concatenate(columns)[-4096:] for columns in zip(*memory, strict=True)
    )
    bank = mx.array(ref)
    pieces = []
    active = 0
    total = 0
    k = min(32, len(y))
    for start in range(0, len(z), 128):
        ix = slice(start, start + 128)
        cosine = (mx.array(z[ix]) @ bank.T).astype(mx.float32)
        if exclude:
            match = mx.array(context[ix, None] == keys[None, :])
            cosine = mx.where(match[:, None, :], -2.0, cosine)
        top = mx.argpartition(-cosine, k - 1, axis=-1)[..., :k]
        scores = mx.take_along_axis(cosine, top, axis=-1)
        mx.eval(top, scores)
        adjusted, mass = interpolate(
            prob[ix], ids[ix], y[np.asarray(top)], np.asarray(scores)
        )
        active += int((mass > 0).sum())
        total += mass.size
        pieces.append(keep(ids[ix], adjusted, labels[ix]))
    return np.concatenate(pieces), active, total


def save(z, label, anchor, length, key):
    x, y = samples(z, label, anchor, length)
    i = visited(length)[1][:, 0]
    return x, y, key[i]


def evaluate(archive, external, source, reference):
    meta = json.loads((reference / "reference.json").read_text())
    if json.loads((source / "metrics.json").read_text())["parent"] != meta["parent"]:
        raise ValueError("incompatible models")
    turns = data(archive, external, source)
    tasks = sorted({k for t in turns.values() for k in t})
    if len(tasks) != 2:
        raise ValueError("expected two projects")
    arms = ["own", "other", "shuffle", "exclude4"]
    history = defaultdict(list)
    info = []
    rng = np.random.default_rng(318)
    for turn, projects in sorted(turns.items()):
        pending = {}
        for task, (f, raw) in projects.items():
            other = tasks[1 - tasks.index(task)]
            with np.load(reference / f.name) as b, np.load(f) as a:
                z, labels, anchor = a["z"], a["labels"], a["anchor"]
                pool, prob, base = b["pool"][:, :, :16], b["prob"], b["counts"]
                if not (
                    np.array_equal(anchor, b["anchor"])
                    and np.array_equal(
                        anchor, np.fromfile(raw, dtype="<u4", count=len(z))
                    )
                    and np.array_equal(pool, a["pool"][:, :, :16])
                    and np.array_equal(keep(pool, prob, labels), base)
                ):
                    raise ValueError("unaligned trajectory")
                key = contexts(b["prompt"], anchor)
            z = normalize(z)
            record = {
                "turn": turn,
                "project": tasks.index(task),
                "tokens": len(z),
                "cycles": {"frozen": len(visited(base)[0])},
                "active": {},
            }
            for arm in arms:
                memory = history[other, "own"] if arm == "other" else history[task, arm]
                counts, active, total = search(
                    z, key, memory, pool, prob, labels, arm == "exclude4"
                )
                record["cycles"][arm] = len(visited(counts)[0])
                record["active"][arm] = [active, total]
                if arm != "other":
                    x, y, keys = save(z, labels, anchor, counts, key)
                    pending[task, arm] = (
                        x,
                        rng.permutation(y) if arm == "shuffle" else y,
                        keys,
                    )
            info.append(record)
            print(task, turn, record["cycles"], flush=True)
        for k, v in pending.items():
            if len(v[0]):
                history[k].append(v)
    cycles = {k: sum(t["cycles"][k] for t in info) for k in ["frozen", *arms]}
    if (
        cycles["frozen"] != meta["total"]["parent"]["cycles"]
        or sum(t["tokens"] for t in info) != meta["tokens"]
    ):
        raise ValueError("baseline mismatch")
    return {
        "parent": meta["parent"],
        "tokens": meta["tokens"],
        "omitted": meta["omitted"],
        "cycles": cycles,
        "turns": info,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("archive", "external", "source", "reference", "out"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    result = evaluate(a.archive, a.external, a.source, a.reference)
    print(result["cycles"])
    a.out.write_text(json.dumps(result, indent=2) + "\n")
