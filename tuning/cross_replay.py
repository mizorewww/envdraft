"""Rescore every direct parent of the first three frozen DFlash2 distributions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench.lattice import records
from tuning.cross_draft import adjust, keys, predict
from tuning.cross_memory import LAYERS, batches, gather, offsets
from tuning.data import Model
from tuning.export import digest
from tuning.prefix import keep
from tuning.walk import walk


def parents(pool, anchor):
    n = len(pool)
    if pool.shape != (n, 7, 16) or anchor.shape != (n,):
        raise ValueError("expected 16 candidates at each depth")
    return np.concatenate((anchor[:, None], pool[:, :2].reshape(n, 32)), axis=1)


def changes(p, embedding, z, pool, anchor, prob, pos, end, bank, width):
    # Reference has logits for all 16 direct parents. Emit these in a
    # single attention pass without inspecting which branch survived.
    slot = mx.array([0] + [1] * 16 + [2] * 16)
    parent = mx.array(parents(pool, anchor))
    x = mx.array(z)[:, slot]
    k = keys(p, embedding[mx.array(pool[:, :3])])
    base = mx.log(mx.maximum(mx.array(prob[:, :3]), 1e-25))
    memory, mask = gather(bank, mx.array(end), mx.array(pos), width)
    result = {}
    for mode in ("full", "no_memory", "no_parent"):
        if mode == "no_memory" and "compact_queries" in p:
            # Disabling this scorer removes its only path to the output.
            # Preserve FP32 probabilities, including exact ties and zeros.
            result[mode] = prob[:, :3]
            continue
        e = embedding[parent]
        if mode == "no_parent":
            e = mx.zeros_like(e)
        out = predict(
            p, x, e, slot, mx.array(pos), memory, mask, zero=mode == "no_memory"
        )
        expanded = mx.concatenate(
            [mx.broadcast_to(out[:, :1], (len(out), 16, out.shape[-1])), out[:, 1:]],
            axis=1,
        ).reshape(len(out), 3, 16, -1)
        delta = adjust(expanded, k[:, :, None], base)
        for scale in (1.0, 0.5) if mode == "full" else (1.0,):
            corrected = mx.softmax(base + scale * delta, axis=-1)
            result[mode if scale == 1.0 else "half"] = np.asarray(corrected)
    return result


def oracle(pool, prob, gold, depth):
    """Non-deployable, sees the labels. The remainder stays unmodified."""
    if depth not in (1, 2, 3):
        raise ValueError("invalid oracle depth")
    out = prob.copy()
    hit = pool[:, :depth] == gold[:, :depth, None]
    out[:, :depth] = np.where(
        hit.any(-1)[:, :, None, None], hit[:, :, None, :], out[:, :depth]
    )
    return out


def evaluate(archive, external, bridge, hidden, reference, checkpoint, batch=32):
    ref = json.loads((reference / "reference.json").read_text())
    p, meta = mx.load(str(checkpoint), return_metadata=True)
    cfg = json.loads(meta["config"])
    if (
        cfg["parent"] != ref["parent"]
        or cfg["limit"]
        or cfg["layers"] != list(LAYERS)
        or json.loads((bridge / "metrics.json").read_text())["parent"] != ref["parent"]
    ):
        raise ValueError("incompatible weights, KV, or reference")
    seen = {m["digest"] for m, _ in records(archive)}
    model = Model()
    n = 0
    names = [
        "original",
        "full",
        "half",
        "no_memory",
        "no_parent",
        "oracle1",
        "oracle2",
        "oracle3",
    ]
    totals = {k: Counter() for k in names}
    for j, (ids, first, kv, _) in enumerate(batches(external, bridge, "eval", seen)):
        with (
            np.load(hidden / f"eval-{j:03d}.npz") as a,
            np.load(reference / f"eval-{j:03d}.npz") as b,
        ):
            z, gold, anchor = a["z"], a["labels"], b["anchor"]
            pool, prob, count = b["pool"][:, :, :16], b["prob"], b["counts"]
            if (
                not np.array_equal(ids, anchor)
                or not np.array_equal(anchor, a["anchor"])
                or not np.array_equal(pool, a["pool"][:, :, :16])
            ):
                raise ValueError("mismatched anchors or candidates")
        pos, end = offsets(first, len(ids), 0)
        bank = mx.array(kv).view(mx.bfloat16)
        data = {k: [] for k in names}
        for i in range(0, len(ids), batch):
            s = slice(i, i + batch)
            delta = changes(
                p,
                model.head,
                z[s],
                pool[s],
                anchor[s],
                prob[s],
                pos[s],
                end[s],
                bank,
                cfg["width"],
            )
            for name in names:
                q = prob[s].copy()
                if name.startswith("oracle"):
                    q = oracle(pool[s], q, gold[s], int(name[-1]))
                elif name != "original":
                    q[:, :3] = delta[name]
                data[name].append(keep(pool[s], q, gold[s]))
        if not np.array_equal(np.concatenate(data["original"]), count):
            raise ValueError("frozen tree mismatch")
        original = len(walk(count)[0])
        for name, values in data.items():
            r = np.concatenate(values)
            steps = len(walk(r)[0])
            totals[name].update(
                steps=steps,
                dense=int(r.sum()),
                wins=int((r > count).sum()),
                losses=int((r < count).sum()),
                faster_intervals=int(steps < original),
                slower_intervals=int(steps > original),
            )
        n += len(ids)
        print(j, n, totals["original"]["steps"], totals["full"]["steps"], flush=True)
    if (
        n != ref["tokens"]
        or totals["original"]["steps"] != ref["total"]["parent"]["cycles"]
    ):
        raise ValueError("incomplete cohort")
    for row in totals.values():
        row["break_even_us"] = round(
            19400 * (totals["original"]["steps"] / row["steps"] - 1), 3
        )
    return {
        "parent": cfg["parent"],
        "checkpoint": digest(checkpoint),
        "epoch": int(meta["epoch"]),
        "tokens": n,
        "totals": totals,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in (
        "archive",
        "external",
        "bridge",
        "hidden",
        "reference",
        "checkpoint",
        "out",
    ):
        cli.add_argument(key, type=Path)
    cli.add_argument("--batch", type=int, default=32)
    args = vars(cli.parse_args())
    out = args.pop("out")
    result = evaluate(**args)
    with out.open("x") as f:
        print(json.dumps(result, indent=2), file=f)
