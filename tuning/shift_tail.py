"""Continue a predicted 7-token spine beyond the trained mask positions.

Only evaluate suffix logits for correct spines, since no continuation of an
incorrect spine can match. Launch decisions and cost still cover all spines.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import EOS, records
from tuning.data import normalize
from tuning.export import digest
from tuning.network import Network
from tuning.prefix import distribution, keep
from tuning.refine import embeddings
from tuning.renew import charge
from tuning.shifts import committed
from tuning.walk import trajectories

PRICE = 29.36


def propose(pool, prob):
    i = np.arange(len(pool))
    parent = np.zeros(len(pool), dtype=int)
    score = np.ones(len(pool), dtype=float)
    spine = []
    for d in range(7):
        p = prob[i, d, parent]
        parent = p.argmax(-1)
        token = pool[i, d, parent]
        spine.append(token)
        score *= np.where(np.isin(token, list(EOS)), 0, p[i, parent])
    return np.stack(spine, axis=1), score


def tail(net, w, embed, kv, pos, prefix, labels, kind):
    anchor = prefix[:, -1]
    gap = {"last": 7, "three": 5, "placebo": 5, "closed": 5, "all": 0}[kind]
    rows = 16 if gap == 0 else 8
    start = 8 - gap
    visible = embed[prefix[:, gap:]]
    mask = embed[248077]
    if kind == "placebo":
        visible = mx.broadcast_to(mask, visible.shape)
    shift = 0 if kind == "closed" else gap
    x = mx.concatenate(
        [visible, mx.broadcast_to(mask, (len(prefix), rows - start, 2048))], axis=1
    )
    positions = pos[:, :1] + shift + mx.arange(rows)[None, :]
    h = net.forward((x, kv, positions), w, gap=shift)
    z = normalize(h[:, start : start + 7], w["norm.weight"])
    pool, prob = distribution(z, anchor, net)
    if pool.shape[1] < 7:
        extra = 7 - pool.shape[1]
        pool = np.pad(pool, ((0, 0), (0, extra), (0, 0)), constant_values=min(EOS))
        prob = np.pad(prob, ((0, 0), (0, extra), (0, 0), (0, 0)))
    return keep(pool, prob, labels) - 1


def measure(net, w, embed, ids, first, tape, f, batch):
    if not np.array_equal(f["anchor"], ids):
        raise ValueError("trajectory mismatch")
    pool = f["pool"][:, :, :16]
    prob = f["prob"]
    base = f["counts"].astype(int)
    spine, conf = propose(pool, prob)
    full = keep(pool, prob, spine) == 8
    future = np.lib.stride_tricks.sliding_window_view(
        np.pad(ids.astype(int), (0, 14), constant_values=-1), 15
    )
    if not np.array_equal(keep(pool, prob, future[:, 1:8]), base):
        raise ValueError("first tree mismatch")
    matched = np.cumprod(spine == future[:, 1:8], axis=1).sum(1)
    good = np.flatnonzero(matched == 7)
    tape = mx.array(tape).view(mx.bfloat16)
    policies = {"original": np.zeros(len(base), bool), "full": full & (conf > 0)}
    for p in [0.25, 0.5, 0.75, 0.9]:
        policies[f"p{p}"] = conf >= p
    scores = {}
    prefix = np.column_stack([ids, spine]).astype(np.int32)
    variants = {
        k: matched + 1 for k in ("last", "three", "closed", "placebo", "all", "true_kv")
    }
    variants["true_kv"][good] = 7 + base[good + 7]
    for start in range(0, len(good), batch):
        rows = good[start : start + batch]
        at = mx.array(rows.astype(np.int32))
        kv, pos = committed(tape, min(first, 2047) + at, first + at)
        for kind, lengths in variants.items():
            if kind != "true_kv":
                gain = tail(
                    net,
                    w,
                    embed,
                    kv,
                    pos,
                    mx.array(prefix[rows]),
                    future[rows, 8:15],
                    kind,
                )
                lengths[rows] += gain
    for name, mask in policies.items():
        for kind, exp in variants.items():
            if name == "original" and kind != "last":
                continue
            if np.any(exp + np.arange(len(base)) > len(base)):
                raise ValueError("cross-trajectory extension")
            step = charge(base, exp, mask, PRICE)
            scores[name + "_" + kind] = np.r_[
                step, mask.sum(), base[mask].sum(), exp[mask].sum()
            ]
    return scores, {k: int((v[good] - 8).sum()) for k, v in variants.items()}, len(good)


def evaluate(archive, external, source, checkpoint, batch):
    ref = json.loads((source / "reference.json").read_text())
    if ref["parent"] != digest(checkpoint):
        raise ValueError("wrong adapter")
    seen = {m["digest"] for m, _ in records(archive)}
    net = Network(64, 318)
    w = net.weights(mx.load(str(checkpoint)))
    embed = embeddings()
    paths = {}
    gains = Counter()
    good = tokens = omitted = 0
    files = sorted(source.glob("eval-*.npz"))
    for data, file in zip(trajectories(external, seen), files, strict=True):
        ids, first, tape, _, missing = data
        with np.load(file) as f:
            scores, added, hits = measure(net, w, embed, ids, first, tape, f, batch)
        good += hits
        tokens += len(ids)
        omitted += missing
        gains.update(added)
        for k, v in scores.items():
            paths[k] = paths.get(k, 0) + v
        print(file.name, tokens, good, flush=True)
    if (
        tokens != ref["tokens"]
        or omitted != ref["omitted"]
        or paths["original_last"][0] != ref["total"]["parent"]["cycles"]
    ):
        raise ValueError("reference mismatch")
    results = {
        k: {
            "cycles": int(a),
            "launched": int(b),
            "est_tps": tokens * 1000 / c,
            "selected": int(d),
            "before": int(e),
            "after": int(f),
        }
        for k, (a, b, c, d, e, f) in paths.items()
    }
    return {
        "parent": ref["parent"],
        "tokens": tokens,
        "omitted": omitted,
        "price_ms": PRICE,
        "matched": good,
        "extra": gains,
        "paths": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("archive", "external", "source", "checkpoint", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--batch", type=int, default=48)
    a = cli.parse_args()
    result = evaluate(a.archive, a.external, a.source, a.checkpoint, a.batch)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
