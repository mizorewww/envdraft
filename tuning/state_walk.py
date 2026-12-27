"""Recompute the verification start positions after each last-state input change."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import records
from tuning.contexts import frames
from tuning.data import normalize
from tuning.export import digest
from tuning.final_state import align, read
from tuning.joint import warm_start
from tuning.network import Network
from tuning.prefix import distribution, keep
from tuning.state_fusion import inject
from tuning.walk import frontiers, walk, window_batches


def rows(data, top, tokens):
    h = np.zeros((len(tokens), 2048), dtype="<u2")
    conf = np.zeros((len(tokens), 2), dtype="f")
    # First position uses the parent as no prior decode has been run.
    h[1:], conf[1:] = align(data, top, np.arange(1, len(tokens)), tokens[1:])
    return mx.array(h).view(mx.bfloat16), mx.array(conf)


def replay(source, archive, external, parent, causal, blind, out, batch):
    deny = {m["digest"] for m, _ in records(archive)}
    held = {m["task"] for m, _ in records(external)}
    if any(m["task"] in held for m, _ in records(archive)):
        raise ValueError("overlapping project")
    model = Network(64, 318)
    w = model.weights(warm_start(parent, model, {"rank": 64}))
    mx.eval(w)
    variants = {"parent": (None, True)}
    for name, file in [("fusion", causal), ("blind", blind)]:
        p, meta = mx.load(str(file / "best.safetensors"), return_metadata=True)
        cfg = json.loads(meta["config"])
        if (
            cfg["draft"] != digest(parent)
            or cfg["blind"] != (name == "blind")
            or cfg["smoke"]
        ):
            raise ValueError("wrong checkpoint")
        variants[name] = (p, cfg["blind"])
    variants["ablated"] = (variants["fusion"][0], True)
    log = []
    for m, stream in records(source):
        if m["task"] not in held or m["digest"] in deny:
            continue
        steps = list(stream)
        data, top = read(source, m, steps)
        captures = list(frames(source, m, steps))
        n = captures[-1][0].offset + 1
        first = m["prompt"] + m["cached"]
        ids = np.fromfile(source / f"{m['serial']}.ids", "<u4")[:n]
        tape = np.concatenate([a[2] for a in captures])
        if len(tape) != min(2047, first) + n - 1 or any(s.forced for s in steps):
            raise ValueError("incomplete coverage")
        last, confidence = rows(data, top, ids)
        counts = {k: [] for k in variants}
        offset = 0
        for sample, anchor, gold in window_batches(ids, first, tape, captures, batch):
            x, kv, pos = sample
            g = slice(offset, offset + len(x))
            for name, (params, masked) in variants.items():
                q = x
                if params is not None:
                    q, _ = inject(params, x, last[g], confidence[g], masked)
                    if offset == 0:
                        q = mx.concatenate([x[:1], q[1:]], axis=0)
                hidden = model.forward((q, kv, pos), w)
                z = normalize(hidden[:, 1:], w["norm.weight"])
                pool, prob = distribution(z, anchor, model)
                kept = keep(pool, prob, gold)
                edges = frontiers(pool, prob, np.asarray(anchor), gold)
                counts[name].append(
                    np.stack([kept, edges["spine"], edges["top16"]], axis=1)
                )
            offset += len(anchor)
        parent_anchors = walk(np.concatenate(counts["parent"])[:, 0])[0]
        row = {"covered": n, "omitted": m["n"] - n}
        for name, blocks in counts.items():
            tree, spine, oracle = np.concatenate(blocks).T
            row[name] = {
                "cycles": len(walk(tree)[0]),
                "spine": len(walk(spine)[0]),
                "best16": len(walk(oracle)[0]),
                "dense": int(tree.sum()),
                "fixed": int(tree[parent_anchors].sum()),
            }
        log.append(row)
        print(len(log), n, [row[k]["cycles"] for k in variants], flush=True)
    summary = {
        k: {j: sum(row[k][j] for row in log) for j in log[0][k]} for k in variants
    }
    stats = {
        "n": len(log),
        "covered": sum(r["covered"] for r in log),
        "omitted": sum(r["omitted"] for r in log),
        "total": summary,
    }
    print(stats, flush=True)
    with out.open("x") as f:
        print(json.dumps(stats | {"intervals": log}, indent=2), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "archive", "external", "parent", "causal", "blind", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--batch", type=int, default=32)
    replay(**vars(p.parse_args()))
